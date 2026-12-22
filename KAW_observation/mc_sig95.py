#!/usr/bin/env python3
import os
import sys
from dataclasses import dataclass
from inspect import signature
from pathlib import Path

import numpy as np
import pywt
import xarray as xr
from joblib import Parallel, delayed
from scipy.ndimage import uniform_filter1d
from tqdm.auto import tqdm

WAVELET = "cmor1.5-1.0"

# uniform bins in [0,1]
BINS = np.linspace(0.0, 1.0, 1001, dtype=np.float32)


def set_thread_env(n: int = 1) -> None:
    os.environ["OMP_NUM_THREADS"] = str(n)
    os.environ["MKL_NUM_THREADS"] = str(n)
    os.environ["OPENBLAS_NUM_THREADS"] = str(n)
    os.environ["NUMEXPR_NUM_THREADS"] = str(n)


def generate_red_noise(N: int, g: float = 0.72, seed: int | None = None) -> np.ndarray:
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal(N).astype(np.float32)
    red = np.zeros(N, dtype=np.float32)
    for i in range(1, N):
        red[i] = g * red[i - 1] + noise[i]
    return red


@dataclass(frozen=True)
class _MCPlan:
    # Shared read-only across all trials for one segment.
    filters: list[tuple[int, float, np.ndarray]]
    scales: np.ndarray
    kernel: np.ndarray


def _prepare_mc(tw, dt, n_points, s0, dj, J):
    """Precompute only input-independent terms of cwt_1d and MC smoothing."""
    t = (np.arange(n_points, dtype=np.float32) * dt).astype(np.float32, copy=False)
    indices = np.arange(n_points, dtype=np.float64)
    _, grid, _, dt0, _ = tw._regularize_time(t, indices, dt)
    precision_arg = signature(pywt.cwt).parameters.get("precision")
    if not np.array_equal(grid, indices) or precision_arg is None:
        # Keep the original path if regridding is needed or PyWavelets
        # does not expose the precision used by cwt.
        return None

    precision = precision_arg.default
    wavelet = pywt.ContinuousWavelet(WAVELET)
    integral, x = pywt.integrate_wavelet(wavelet, precision=precision)
    integral = integral.conj()
    step, width = x[1] - x[0], x[-1] - x[0]
    scales = s0 * 2 ** (np.arange(J + 1) * dj)
    filters = []
    for s in scales:
        # Match pywt.cwt(method="fft") sampling, zero padding and crop.
        j = (np.arange(s * width + 1) / (s * step)).astype(int)
        wave = integral[j[j < integral.size]][::-1]
        padded = 1 << int(n_points + wave.size - 2).bit_length()
        start = (wave.size - 2) // 2
        filters.append((start, -np.sqrt(s), np.fft.fft(wave, padded)))

    # cwt_1d uses the measured spacing of the float32 simulation grid.
    # Keep the original round trip through float32 frequencies, including
    # the MC convention sigma = scale / sqrt(2) without a factor of dt.
    freqs = (pywt.scale2frequency(wavelet, scales, precision=precision) / dt0).astype(np.float32)
    mc_scales = (1.0 / (freqs * dt)).astype(np.float32)
    omega = (2.0 * np.pi * np.fft.fftfreq(n_points, d=dt)).astype(np.float32)
    sigmas = (mc_scales / np.sqrt(2.0)).astype(np.float32)
    kernel = -0.5 * (omega[None, :] ** 2) * (sigmas[:, None] ** 2)
    np.exp(kernel, out=kernel)
    return _MCPlan(filters, mc_scales, kernel)


def _mc_coefficients(data, filters):
    """Return (frequency, time) coefficients without unused PSD or COI."""
    data = data.astype(np.float64, copy=False)
    out = np.empty((len(filters), data.size), dtype=np.complex64)
    data_fft = None
    for row, (start, factor, wave_fft) in zip(out, filters):
        if data_fft is None or data_fft.size != wave_fft.size:
            data_fft = np.fft.fft(data, wave_fft.size)
        conv = np.fft.ifft(wave_fft * data_fft)
        row[:] = factor * np.diff(conv[start:start + data.size + 1])
    return out


def _smooth_time(values, kernel, middle):
    # Filter the whole time axis before cutting the outer quarters.
    spectrum = np.fft.fft(values, axis=1)
    spectrum *= kernel
    filtered = np.fft.ifft(spectrum, axis=1)
    return filtered[:, middle].astype(np.complex64, copy=True)


def _mc_histogram(electric, magnetic, plan, dj, block_f):
    """Same MC bins and scale windows as wco_hist_streaming_from_cwtcoef."""
    n_freq, n_time = electric.shape
    n_bins = len(BINS) - 1
    hist = np.zeros((n_freq, n_bins), dtype=np.int64)
    cut = n_time // 4
    middle = slice(cut, n_time - cut)
    window = int(0.6 / dj) | 1
    halo = window // 2
    overlap = None
    previous_end = 0
    for start in range(0, n_freq, block_f):
        end = min(start + block_f, n_freq)
        left = max(0, start - halo)
        right = min(n_freq, end + halo)

        # Keep the previous time-smoothed rows in [left, previous_end).
        # Only new frequencies need FFTs, even for blocks narrower than halo.
        if previous_end < right:
            band = slice(previous_end, right)
            e, b = electric[band], magnetic[band]
            scale = plan.scales[band, None]
            kernel = plan.kernel[band]
            values = (
                _smooth_time(e * np.conj(b) / scale, kernel, middle),
                _smooth_time(np.abs(e) ** 2 / scale, kernel, middle),
                _smooth_time(np.abs(b) ** 2 / scale, kernel, middle),
            )
            if overlap is not None:
                values = tuple(np.concatenate((old, new)) for old, new in zip(overlap, values))
        else:
            values = overlap
        previous_end = right
        keep = max(0, end - halo) - left
        overlap = tuple(v[keep:].copy() for v in values)

        core = slice(start - left, end - left)
        cross, auto_e, auto_b = (
            uniform_filter1d(v, size=window, axis=0)[core] for v in values
        )
        with np.errstate(divide="ignore", invalid="ignore"):
            wco = (np.abs(cross) ** 2 / (auto_e * auto_b + 1e-100)).real
        valid = np.isfinite(wco)
        wco[~valid] = 0
        bins = (np.clip(wco, 0.0, 1.0) * n_bins).astype(np.int32)
        np.minimum(bins, n_bins - 1, out=bins)
        bins += n_bins * np.arange(end - start, dtype=np.int32)[:, None]
        counts = np.bincount(bins[valid], minlength=(end - start) * n_bins)
        hist[start:end] = counts.reshape(end - start, n_bins)
    return hist


def _mc_worker_to_hist(idx, tw, fs, n_points, g, dt, s0, dj, J, block_f, plan=None):
    d1 = generate_red_noise(n_points, g=g, seed=idx)
    d2 = generate_red_noise(n_points, g=g, seed=idx + 10_000_000)

    if plan is not None and np.isfinite(d1).all() and np.isfinite(d2).all():
        electric = _mc_coefficients(d1, plan.filters)
        magnetic = _mc_coefficients(d2, plan.filters)
        return _mc_histogram(electric, magnetic, plan, dj, block_f)

    t = (np.arange(n_points, dtype=np.float32) * dt).astype(np.float32)

    # coef: (Time, Freq)
    _, freqs, coef_e, _, _ = tw.cwt_1d(t, d1, dt=dt, s0=s0, dj=dj, J=J, method="fft")
    _, _,     coef_b, _, _ = tw.cwt_1d(t, d2, dt=dt, s0=s0, dj=dj, J=J, method="fft")

    return tw.wco_hist_streaming_from_cwtcoef(
        coef_e, coef_b, dt, dj, freqs, n_points, BINS, block_f=block_f
    )


def run_wco_monte_carlo(tw, fs, n_iterations, n_points, g, n_jobs, J, block_f, batch_size):
    dt, s0, dj = 1.0 / fs, 2.0, 1.0 / 32.0

    if J is None:
        J = int(np.ceil(np.log2((n_points * dt / 3.0) / s0) / dj))

    # Retain the original 256-point frequency axis in the output file.
    t_dummy = np.arange(256, dtype=np.float32) * dt
    _, freqs, _, _, _ = tw.cwt_1d(
        t_dummy, np.zeros_like(t_dummy), dt=dt, s0=s0, dj=dj, J=J, method="fft"
    )
    n_freqs = len(freqs)

    total_hists = np.zeros((n_freqs, len(BINS) - 1), dtype=np.int64)

    print(
        f"MC(full freq): fs={fs}Hz, N={n_points}, J={J}, F={n_freqs}, "
        f"iters={n_iterations}, jobs={n_jobs}, block_f={block_f}, batch={batch_size}"
    )

    plan = _prepare_mc(tw, dt, n_points, s0, dj, J)
    with (
        Parallel(n_jobs=n_jobs, require="sharedmem") as parallel,
        tqdm(total=n_iterations, desc="Monte Carlo Simulation") as pbar,
    ):
        for i0 in range(0, n_iterations, batch_size):
            current = min(batch_size, n_iterations - i0)

            results = parallel(
                delayed(_mc_worker_to_hist)(
                    i0 + j, tw, fs, n_points, g, dt, s0, dj, J, block_f, plan
                )
                for j in range(current)
            )

            for h in results:
                total_hists += h

            pbar.update(current)

    sig95 = np.full(n_freqs, np.nan, dtype=np.float32)
    for f_idx in range(n_freqs):
        s = total_hists[f_idx].sum()
        if s == 0:
            continue
        cdf = np.cumsum(total_hists[f_idx]) / s
        idx95 = np.searchsorted(cdf, 0.95)
        idx95 = min(idx95, len(BINS) - 2)
        sig95[f_idx] = BINS[idx95]

    return freqs.astype(np.float32), sig95.astype(np.float32)


def main(
    *,
    root: str | Path,
    cache_dir: str | Path,
    fs: float,
    n_points: int,
    J: int | None = None,
    n_iterations: int = 1000,
    g: float = 0.72,
    n_jobs: int = 4,
    block_f: int = 32,
    batch_size: int = 8,
    threads: int = 1,
    tag: str = "",
    overwrite: bool = False,
    result_cache: dict | None = None,
):
    """
    main(fs=..., ...) 形式で呼べるエントリポイント。
    - root: observation_workspace (module_handmade が見える場所)
    - cache_dir: sig95 を保存するフォルダ
    - tag: ファイル名の識別子（例: seg3）
    - result_cache: 同一ループ内で新規計算した同条件の結果を共有する辞書
    """

    set_thread_env(threads)

    root = Path(root)
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

    import importlib
    import module_handmade.tdwavelet_themis as tw
    importlib.reload(tw)

    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    jstr = f"J{J}" if J is not None else "Jauto"
    tag_str = f"_{tag}" if tag else ""
    out = cache_dir / f"sig95_fs{fs:.4f}{tag_str}_{jstr}.nc"

    if out.exists() and not overwrite:
        print(f"Cache exists (skip): {out}")
        return out

    # Seeds depend only on trial index. Existing files lack full settings,
    # so only results computed in this run can populate the shared cache.
    key = (fs, n_points, J, n_iterations, g, block_f)
    if result_cache is not None and not overwrite and key in result_cache:
        freqs, sig95 = result_cache[key]
        print(f"Reuse MC: fs={fs}Hz, N={n_points}, J={J}, tag={tag}")
    else:
        freqs, sig95 = run_wco_monte_carlo(
            tw=tw,
            fs=fs,
            n_iterations=n_iterations,
            n_points=n_points,
            g=g,
            n_jobs=n_jobs,
            J=J,
            block_f=block_f,
            batch_size=batch_size,
        )
        if result_cache is not None:
            result_cache[key] = freqs, sig95

    ds = xr.Dataset({"sig95": ("freq", sig95)}, coords={"freq": freqs})
    ds.to_netcdf(out)
    print(f"Saved: {out}")
    return out


if __name__ == "__main__":
    out = main(
        root="/home/satanka/Documents/observation_workspace",
        cache_dir="/mnt/j/observation_data/THEMIS_A_analysis_save_data_EFI_cleaning/mc_cache",
        fs=128.0,
        n_points=43379,
        J=443,
        n_iterations=1000,
        n_jobs=4,
        block_f=32,
        batch_size=8,
        threads=1,
        tag="seg0",
    )
