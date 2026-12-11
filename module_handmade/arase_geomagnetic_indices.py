"""Optional geomagnetic context for the Arase case study."""

import numpy as np
import pandas as pd
import requests
import xarray as xr


OMNI_MINUTE = {
    "AE": "AE_INDEX",
    "AU": "AU_INDEX",
    "AL": "AL_INDEX",
    "AO": "AO_INDEX",
    "SYM_H": "SYM_H",
}
KYOTO_DATASETS = {
    "min_ae": {"AE": "aeValue", "AU": "auValue", "AL": "alValue", "AO": "aoValue"},
    "min_asysym": {"SYM_H": "symHValue"},
    "hour_dst": {"Dst": "dstValue"},
}
KYOTO_HAPI = "https://wdc.kugi.kyoto-u.ac.jp/hapi/data"
ALIGNMENT_TOLERANCE = {"Dst": pd.Timedelta(minutes=31), "minute": pd.Timedelta(seconds=90)}


def _index_series(label, time, values, start, end, source, **metadata):
    times = pd.to_datetime(time, utc=True).tz_localize(None)
    values = np.asarray(values, dtype=float).reshape(-1)
    valid = np.isfinite(values) & (values != 99999)
    if label == "Dst":
        valid &= values != 9999
    series = xr.DataArray(
        np.where(valid, values, np.nan), dims="time", coords={"time": times},
        name=f"geomag_{label}_nT",
        attrs={"units": "nT", "source": source, "native_index": label, **metadata},
    ).sortby("time").drop_duplicates("time").sel(time=slice(start, end))
    return series if np.isfinite(series.values).any() else None


def _load_omni(psp, start, end, datatype, variables, *, allow_download=False):
    if datatype == "hourly":
        # PySPEDAS yearlynames expects day-only strings.
        trange = [start.strftime("%Y-%m-%d"), (end.normalize() + pd.Timedelta(days=1)).strftime("%Y-%m-%d")]
    else:
        trange = [time.strftime("%Y-%m-%d/%H:%M:%S") for time in (start, end)]
    try:
        loaded = psp.projects.omni.data(
            trange=trange, datatype=datatype, varnames=list(variables.values()),
            no_update=not allow_download, notplot=True,
        ) or {}
        result = {}
        for label, name in variables.items():
            if name in loaded:
                sample = loaded[name]
                da = _index_series(
                    label, pd.to_datetime(sample["x"], unit="s", utc=True), sample["y"],
                    start, end, f"OMNI {datatype} ({'NASA lookup' if allow_download else 'local CDF'})",
                )
                if da is not None:
                    result[label] = da
        return result
    except (OSError, RuntimeError, ValueError, KeyError) as exc:
        print(f"OMNI {datatype} load failed: {exc}")
        return {}


def _load_kyoto_dst_local(psp, start, end):
    suffix = "_arase_geomag_local"
    name = "kyoto_dst" + suffix
    trange = [time.strftime("%Y-%m-%d/%H:%M:%S") for time in (start, end)]
    try:
        loaded = psp.projects.kyoto.dst(
            trange=trange, suffix=suffix, no_download=True,
        )
        if name in (loaded or []):
            da = psp.get_data(name, xarray=True)
            # PySPEDAS labels the selected data type on the tplot variable.
            options = da.attrs.get("plot_options", {}).get("yaxis_opt", {})
            version = str(options.get("axis_label", "")).lower()
            if version not in {"dst (final)", "dst (provisional)"}:
                print(f"WDC Kyoto local Dst skipped: {version or 'unknown version'}")
                return None
            return _index_series("Dst", da.time.values, da.where(da != 9999).values, start, end,
                                 f"WDC Kyoto {version} (local cache)")
    except (OSError, RuntimeError, ValueError, KeyError) as exc:
        print(f"WDC Kyoto local Dst load failed: {exc}")
    finally:
        if psp.data_exists(name):
            psp.del_data(name)
    return None


def _load_kyoto_hapi(dataset, variables, start, end):
    response = requests.get(
        KYOTO_HAPI,
        params={
            "dataset": dataset, "start": start.isoformat() + "Z",
            "stop": (end + pd.Timedelta(seconds=1)).isoformat() + "Z",
            "parameters": ",".join([*variables.values(), "versionCode"]),
            "format": "json",
        },
        timeout=(5, 10),
    )
    response.raise_for_status()
    payload = response.json()
    status = payload["status"]
    if status["code"] == 1201:
        return {}
    if status["code"] != 1200:
        raise ValueError(f"HAPI status {status['code']}: {status.get('message', '')}")

    # Select by the returned metadata so parameter ordering does not affect mapping.
    rows = pd.DataFrame(payload["data"], columns=[item["name"] for item in payload["parameters"]])
    rows = rows.loc[pd.to_numeric(rows["versionCode"]) >= 10]
    result = {}
    for label, name in variables.items():
        values = pd.to_numeric(rows[name])
        codes = sorted(rows.loc[values.notna() & values.ne(99999), "versionCode"].astype(int).unique())
        da = _index_series(
            label, rows["Time"].to_numpy(), values, start, end,
            f"WDC Kyoto HAPI {dataset}", kyoto_version_codes=",".join(map(str, codes)),
        )
        if da is not None:
            result[label] = da
    return result


def load_arase_geomagnetic_indices(analysis_start, analysis_end, *, allow_kyoto_download=True):
    """Load available native-cadence indices, including a three-hour margin."""
    import pyspedas as psp

    event_start, event_end = pd.to_datetime([analysis_start, analysis_end], utc=True).tz_localize(None)
    start = event_start - pd.Timedelta(hours=3)
    end = event_end + pd.Timedelta(hours=3)

    def usable(series):
        if series is None:
            return False
        tolerance = ALIGNMENT_TOLERANCE.get(series.attrs["native_index"], ALIGNMENT_TOLERANCE["minute"])
        nearby = series.sel(time=slice(event_start - tolerance, event_end + tolerance))
        return np.isfinite(nearby.values).any()

    raw = _load_omni(psp, start, end, "1min", OMNI_MINUTE)
    raw.update(_load_omni(psp, start, end, "hourly", {"Dst": "DST"}))
    raw = {label: series for label, series in raw.items() if usable(series)}
    if "Dst" not in raw:
        dst = _load_kyoto_dst_local(psp, start, end)
        if usable(dst):
            raw["Dst"] = dst
    if allow_kyoto_download:
        for dataset, variables in KYOTO_DATASETS.items():
            missing = {label: name for label, name in variables.items() if label not in raw}
            if missing:
                try:
                    recovered = _load_kyoto_hapi(dataset, missing, start, end)
                    raw.update({label: series for label, series in recovered.items() if usable(series)})
                except (requests.RequestException, ValueError, KeyError) as exc:
                    print(f"WDC Kyoto HAPI {dataset} unavailable: {exc}")

    for label in [*OMNI_MINUTE, "Dst"]:
        if label in raw:
            print(f"{label}: {raw[label].attrs['source']}")
        else:
            print(f"{label}: no usable geomagnetic index")
    return xr.Dataset({da.name: da for da in raw.values()})
