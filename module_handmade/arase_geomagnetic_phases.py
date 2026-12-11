"""Kakioka / SOPHIE phase context, independent of DAW detection.

UTC timestamps; intervals are half-open. No interpolation of categorical phases.
The attached Kakioka catalogue has decimal-hour onsets and continuation records.
Unresolved endings and overlapping storms are deliberately classified Unknown.
"""
from pathlib import Path
from hashlib import sha256
from functools import lru_cache
from tempfile import NamedTemporaryFile
from warnings import warn
import numpy as np
import pandas as pd
import xarray as xr

STORM_LABELS = ("no_storm", "main", "recovery", "unknown")
SUBSTORM_LABELS = ("growth", "expansion", "recovery", "unknown")
KAK_COVERAGE = ("2017-04-01", "2023-01-01")  # explicit study coverage, not inferred
POLICY = "KAK_only_half_open_hourly_Dst_complete_first_min_v1"
KAK_DOI = "10.48682/386bd.007b0"


def utc(value):
    return pd.Timestamp(value).tz_localize(None) if pd.Timestamp(value).tzinfo is None else pd.Timestamp(value).tz_convert("UTC").tz_localize(None)


def _hash(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def _begin(date, field):
    values = field.split()
    if len(values) == 1:  # decimal hours, present in the supplied catalogue
        hour = float(values[0])
        if not 0 <= hour < 24:
            raise ValueError(f"Invalid decimal onset hour: {field!r}")
        return date + pd.Timedelta(seconds=round(hour * 3600))
    if len(values) == 2:
        h, m = map(int, values)
        if not (0 <= h <= 24 and 0 <= m < 60 and (h != 24 or m == 0)):
            raise ValueError(f"Invalid onset: {field!r}")
        return date + pd.Timedelta(hours=h, minutes=m)
    raise ValueError(f"Invalid onset: {field!r}")


def _ending(date, start, field):
    v = field.split()
    if len(v) != 2:
        return pd.NaT
    day, hour = map(int, v)
    if not 1 <= day <= 31 or not 0 <= hour <= 24:
        raise ValueError(f"Invalid ending: {field!r}")
    month = date.replace(day=1)
    for offset in (0, 1):
        base = month + pd.DateOffset(months=offset)
        if day > base.days_in_month:
            continue
        end = base.replace(day=day) + pd.Timedelta(hours=hour)
        if end > start:
            return end
    raise ValueError(f"Ending not after onset: {field!r}")


def load_kakioka_catalog(path):
    """Read KAK records only; retain unmodified source records and continuation lines."""
    records = []
    for number, line in enumerate(Path(path).read_text(encoding="utf-8", errors="replace").splitlines(), 1):
        if line.startswith("KAK "):
            date = pd.Timestamp(year=int(line[4:8]), month=int(line[9:11]), day=int(line[12:14]))
            start = _begin(date, line[15:20])
            end = _ending(date, start, line[38:44])
            records.append(dict(storm_id=f"KAK_{start:%Y%m%dT%H%M%S}", start=start,
                                end=end, end_raw=line[38:44].strip(),
                                catalog_main_raw=line[21:29].strip(),
                                catalog_last_raw=line[30:38].strip(),
                                source_line=number, source_record=line, continuation_record=""))
        elif line.startswith(("MMB ", "KNY ")):
            # Do not associate non-KAK continuation lines with a KAK record.
            continue
        elif records and line[:4].isspace() and line.strip() and number == records[-1]["source_line"] + 1:
            records[-1]["continuation_record"] = line
    if not records:
        raise ValueError("No KAK records found")
    table = pd.DataFrame(records).sort_values("start").reset_index(drop=True)
    if table.start.duplicated().any():
        raise ValueError("Duplicate KAK storm starts; inspect source catalogue")
    return table


@lru_cache(maxsize=4)
def _read_sophie(path, digest):
    data = pd.read_csv(path, dtype={"SML_change": str, "SML_min": str}, low_memory=False)
    required = {"Date", "Phase", "Flag", "MLT", "MLAT", "SML_change", "SML_min"}
    if not required.issubset(data):
        raise ValueError(f"SOPHIE columns missing: {required - set(data)}")
    data["start"] = pd.to_datetime(data.Date, format="%Y/%m/%d-%H:%M:%S", errors="raise")
    data = data.drop_duplicates().sort_values("start", kind="stable").reset_index(drop=True)
    # Conflicting same-time records are not assigned an arbitrary phase.
    conflict = data.start.duplicated(keep=False)
    data["conflict"] = conflict
    data = data.drop_duplicates("start", keep="first").copy()
    data["end"] = data.start.shift(-1)
    good = (data.Phase.isin([1, 2, 3]) & data.Flag.isin([0, 1])
            & pd.to_numeric(data.SML_min, errors="coerce").notna()
            & pd.to_numeric(data.SML_change, errors="coerce").notna()
            & ~data.conflict)
    data["phase"] = data.Phase.map({1: "growth", 2: "expansion", 3: "recovery"}).where(good, "unknown")
    data["flag"] = data.Flag.where(good, -1).astype(int)
    data["last_expansion"] = data.start.where(data.phase.eq("expansion")).ffill()
    return data


def load_sophie_catalog(path):
    path = Path(path)
    return _read_sophie(str(path.resolve()), _hash(path)).copy()


def _expected_hours(start, end):
    return pd.date_range(start.ceil("h"), end, freq="h", inclusive="left")


def _full_storm_dst(start, end, allow_download):
    """Require every expected hourly UTC sample; try sources in priority order."""
    import pyspedas as psp
    import requests
    from .arase_geomagnetic_indices import _load_omni, _load_kyoto_dst_local, _load_kyoto_hapi, KYOTO_DATASETS
    hours = _expected_hours(start, end)
    if not len(hours):
        return pd.NaT, np.nan, "", "no_hourly_sample"
    # Local first, then local Kyoto, then network sources if permitted.
    loaders = [
        lambda: _load_omni(psp, start, end, "hourly", {"Dst": "DST"}).get("Dst"),
        lambda: _load_kyoto_dst_local(psp, start, end),
    ]
    if allow_download:
        loaders.extend([
            lambda: _load_omni(psp, start, end, "hourly", {"Dst": "DST"}, allow_download=True).get("Dst"),
            lambda: _load_kyoto_hapi("hour_dst", KYOTO_DATASETS["hour_dst"], start, end).get("Dst"),
        ])
    for load in loaders:
        try:
            da = load()
            if da is None:
                continue
            v = da.to_series().sort_index().reindex(hours).astype(float)
            v = v.where(np.isfinite(v) & ~v.isin([9999, 99999]))
            if v.notna().all():
                # First occurrence of tied minimum.
                return v.idxmin(), float(v.min()), str(da.attrs.get("source", "")), "complete"
        except (OSError, RuntimeError, ValueError, KeyError, requests.RequestException) as exc:
            warn(f"Dst for {start} -- {end}: {exc}", stacklevel=2)
    return pd.NaT, np.nan, "", "incomplete_Dst"


def _write_csv_atomic(table, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".csv", delete=False) as f:
        tmp = Path(f.name)
    try:
        table.to_csv(tmp, index=False)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def prepare_storm_table(path, start, end, *, coverage=KAK_COVERAGE, allow_download=True,
                        cache_path=None, refresh=False, precompute=False, dst_loader=None):
    """Resolve full-interval Dst minima for intersecting storms, or precompute all.

    Cache only complete results; keys include catalogue hash, dates and policy.
    Set refresh=True to ignore cached minima after Dst updates.
    """
    path = Path(path)
    table = load_kakioka_catalog(path)
    digest = _hash(path)
    coverage_start, coverage_end = map(utc, coverage)
    lo, hi = map(utc, (start, end))
    # An unresolved end is not silently replaced by a known ending. Its
    # uncertainty is restricted to before the next catalogue onset, or coverage end.
    next_start = table.start.shift(-1)
    table["effective_end"] = table.end.fillna(next_start).fillna(coverage_end)
    table["dst_min_time"] = pd.NaT
    table["dst_min_nT"] = np.nan
    table["dst_source"] = ""
    table["status"] = np.where(table.end.isna(), "unknown_end", "not_evaluated")
    table["catalog_sha256"] = digest
    table["policy"] = POLICY
    intersects = (table.start < hi) & (table.effective_end > lo)
    in_coverage = (table.start < coverage_end) & (table.effective_end > coverage_start)
    wanted = (in_coverage if precompute else (intersects & in_coverage)) & table.end.notna()
    cached = {}
    if cache_path is not None and Path(cache_path).is_file() and not refresh:
        try:
            c = pd.read_csv(cache_path, dtype={"catalog_sha256": str, "policy": str})
            for row in c.to_dict("records"):
                if row.get("catalog_sha256") == digest and row.get("policy") == POLICY and row.get("status") == "complete":
                    cached[row["storm_id"]] = row
        except (OSError, ValueError, KeyError) as exc:
            warn(f"Storm cache ignored: {exc}", stacklevel=2)
    loader = dst_loader or _full_storm_dst
    for i in table.index[wanted]:
        row = table.loc[i]
        old = cached.get(row.storm_id)
        if old is not None:
            try:
                tmin, value = utc(old["dst_min_time"]), float(old["dst_min_nT"])
                if row.start <= tmin < row.end and np.isfinite(value) and utc(old["start"]) == row.start and utc(old["end"]) == row.end:
                    table.loc[i, ["dst_min_time", "dst_min_nT", "dst_source", "status"]] = [tmin, value, old["dst_source"], "complete"]
                    continue
            except (TypeError, ValueError, KeyError):
                pass
        tmin, value, source, status = loader(row.start, row.end, allow_download)
        if status == "complete" and not (pd.notna(tmin) and row.start <= tmin < row.end and np.isfinite(value)):
            tmin, value, source, status = pd.NaT, np.nan, "", "invalid_Dst_minimum"
        table.loc[i, ["dst_min_time", "dst_min_nT", "dst_source", "status"]] = [tmin, value, source, status]
        if status == "complete":
            cached[row.storm_id] = table.loc[i].to_dict()
    if cache_path is not None and cached:
        try:
            _write_csv_atomic(pd.DataFrame(cached.values()).sort_values("start", key=lambda col: pd.to_datetime(col)), cache_path)
        except OSError as exc:
            warn(f"Could not save storm cache: {exc}", stacklevel=2)
    return table


def _intervals(start, end, boundaries, classify):
    cuts = sorted({start, end, *(t for t in boundaries if pd.notna(t) and start < t < end)})
    return [dict(start=a, end=b, **classify(a)) for a, b in zip(cuts[:-1], cuts[1:])]


def _storm_intervals(table, start, end, coverage):
    c0, c1 = map(utc, coverage)
    table = table[(table.start < end) & (table.effective_end > start)]
    bounds = [c0, c1, *table.start, *table.effective_end, *table.dst_min_time]
    def classify(t):
        hit = table[(table.start <= t) & (t < table.effective_end)]
        base = dict(phase="unknown", storm_id="", dst_min_nT=np.nan, dst_min_time=pd.NaT, status="outside_coverage")
        if not c0 <= t < c1:
            return base
        if len(hit) == 0:
            return dict(base, phase="no_storm", status="outside_catalog_storm")
        if len(hit) > 1:
            return dict(base, status="overlapping_storms")
        r = hit.iloc[0]
        base.update(storm_id=r.storm_id, status=r.status, dst_min_nT=r.dst_min_nT, dst_min_time=r.dst_min_time)
        if r.status == "complete":
            base["phase"] = "main" if t < r.dst_min_time else "recovery"
        return base
    return _intervals(start, end, bounds, classify)


def _substorm_intervals(table, start, end):
    # Include the preceding record; last record lacks a known end and is unknown.
    near = table[(table.start < end) & (table.end > start)]
    near = near.sort_values("start")
    def classify(t):
        base = dict(phase="unknown", flag=-1, source_phase=-1, last_expansion=pd.NaT)
        j = near.start.searchsorted(t, side="right") - 1
        if j < 0:
            return base
        r = near.iloc[j]
        if t >= r.end:
            return base
        return dict(phase=r.phase, flag=int(r.flag), source_phase=int(r.Phase) if pd.notna(r.Phase) else -1,
                    last_expansion=r.last_expansion if r.phase != "unknown" else pd.NaT)
    return _intervals(start, end, [*near.start, *near.end], classify)


def _to_dataset(storm, substorm, attrs):
    result = xr.Dataset(attrs=attrs)
    for label, intervals in (("storm", storm), ("substorm", substorm)):
        dim = f"{label}_interval"
        result = result.assign_coords({dim: np.arange(len(intervals))})
        for key in intervals[0]:
            vals = [r[key] for r in intervals]
            if key in {"start", "end", "dst_min_time", "last_expansion"}:
                vals = pd.to_datetime(vals).to_numpy(dtype="datetime64[ns]")
            elif key in {"phase", "storm_id", "status"}:
                vals = np.asarray(vals, dtype=str)
            else:
                vals = np.asarray(vals)
            name = key if key == "storm_id" else f"{label}_{key}"
            result[name] = (dim, vals)
    return result


def load_geomagnetic_phases(analysis_start, analysis_end, *, kakioka_path, sophie_path,
                             coverage=KAK_COVERAGE, margin_hours=3, allow_download=True,
                             storm_cache_path=None, refresh_storm_cache=False,
                             precompute_storms=False, sophie_ept=None, dst_loader=None):
    """Build complete interval partitions for plot and window-level context."""
    start, end = map(utc, (analysis_start, analysis_end))
    if end <= start:
        raise ValueError("Invalid analysis interval")
    lo, hi = start-pd.Timedelta(hours=margin_hours), end+pd.Timedelta(hours=margin_hours)
    attrs = dict(storm_catalog="Kakioka Geomagnetic Storm Catalog", storm_doi=KAK_DOI,
                 storm_station="KAK", storm_policy=POLICY, storm_coverage_start=str(coverage[0]),
                 storm_coverage_end_exclusive=str(coverage[1]), sophie_ept="unverified" if sophie_ept is None else str(sophie_ept),
                 phase_interval_convention="[start,end) UTC", analysis_start_utc=str(start), analysis_end_utc=str(end),
                 plot_start_utc=str(lo), plot_end_utc=str(hi), storm_catalog_path=str(kakioka_path),
                 sophie_catalog_path=str(sophie_path))
    try:
        table = prepare_storm_table(kakioka_path, lo, hi, coverage=coverage, allow_download=allow_download,
                                    cache_path=storm_cache_path, refresh=refresh_storm_cache,
                                    precompute=precompute_storms, dst_loader=dst_loader)
        storm = _storm_intervals(table, lo, hi, coverage)
        attrs["storm_catalog_sha256"] = _hash(kakioka_path)
    except (OSError, ValueError, KeyError) as exc:
        warn(f"Kakioka classification unavailable: {exc}", stacklevel=2)
        table = pd.DataFrame()
        storm = [dict(start=lo, end=hi, phase="unknown", storm_id="", dst_min_nT=np.nan,
                      dst_min_time=pd.NaT, status="catalog_unavailable")]
    try:
        sophie = load_sophie_catalog(sophie_path)
        substorm = _substorm_intervals(sophie, lo, hi)
        attrs["sophie_catalog_sha256"] = _hash(sophie_path)
        attrs["sophie_first_record"] = str(sophie.start.min())
        attrs["sophie_last_record_exclusive"] = str(sophie.start.max())
    except (OSError, ValueError, KeyError) as exc:
        warn(f"SOPHIE classification unavailable: {exc}", stacklevel=2)
        substorm = [dict(start=lo, end=hi, phase="unknown", flag=-1, source_phase=-1, last_expansion=pd.NaT)]
    return _to_dataset(storm, substorm, attrs), table


def _window_family(phases, prefix, labels, start, end, center):
    left = phases[f"{prefix}_start"].values.astype("datetime64[ns]")
    right = phases[f"{prefix}_end"].values.astype("datetime64[ns]")
    names = phases[f"{prefix}_phase"].values
    duration = float((end-start)/np.timedelta64(1, "s"))
    if duration <= 0:
        raise ValueError("Non-positive nominal DAW window")
    seconds = np.maximum(0., (np.minimum(right, end)-np.maximum(left, start))/np.timedelta64(1, "s"))
    fractions = {label: float(seconds[names == label].sum()/duration) for label in labels}
    # Windows outside available context are unknown, not no-storm.
    fractions["unknown"] = max(0., 1.-sum(fractions[label] for label in labels if label != "unknown"))
    hit = np.flatnonzero((left <= center) & (center < right))
    i = int(hit[0]) if len(hit) == 1 else None
    return ("unknown" if i is None else str(names[i])), fractions, i


def attach_window_phases(daw, phases):
    """Attach nominal-window overlap fractions and midpoint labels, including non-detections."""
    result = daw.copy()
    rows = []
    for start, end, center in zip(daw.window_start.values, daw.window_end.values, daw.window_center.values):
        start, end, center = [np.datetime64(t, "ns") for t in (start, end, center)]
        storm, sf, i = _window_family(phases, "storm", STORM_LABELS, start, end, center)
        sub, uf, j = _window_family(phases, "substorm", SUBSTORM_LABELS, start, end, center)
        onset = phases.substorm_last_expansion.values[j] if j is not None else np.datetime64("NaT")
        age = float((center-onset)/np.timedelta64(1,"s")) if not np.isnat(onset) else np.nan
        row = dict(storm_phase=storm, substorm_phase=sub,
                   storm_id=str(phases.storm_id.values[i]) if i is not None else "",
                   storm_dst_min_nT=float(phases.storm_dst_min_nT.values[i]) if i is not None else np.nan,
                   storm_dst_min_time=phases.storm_dst_min_time.values[i] if i is not None else np.datetime64("NaT"),
                   storm_classification_status=str(phases.storm_status.values[i]) if i is not None else "outside_context",
                   substorm_enhanced_convection_flag=int(phases.substorm_flag.values[j]) if j is not None else -1,
                   substorm_source_phase=int(phases.substorm_source_phase.values[j]) if j is not None else -1,
                   time_from_expansion_onset_sec=age,
                   substorm_ept=pd.to_numeric(phases.attrs.get("sophie_ept"), errors="coerce"))
        row.update({f"storm_{k}_fraction": v for k,v in sf.items()})
        row.update({f"substorm_{k}_fraction": v for k,v in uf.items()})
        rows.append(row)
    if rows:
        for key in rows[0]:
            vals = [r[key] for r in rows]
            if key == "storm_dst_min_time":
                vals = pd.to_datetime(vals).to_numpy(dtype="datetime64[ns]")
            result[key] = ("window_center", vals)
    result.attrs.update({f"geomagnetic_{k}": v for k,v in phases.attrs.items()})
    result.attrs["geomagnetic_window_policy"] = "Center labels; exact interval overlap / nominal window duration, half-open UTC; not a DAW detection criterion"
    if "substorm_enhanced_convection_flag" in result:
        result.substorm_enhanced_convection_flag.attrs["definition"] = "SOPHIE Flag at center; -1 unavailable"
        result.time_from_expansion_onset_sec.attrs.update(units="s", definition="Since most recent valid listed SOPHIE expansion onset, not necessarily a continuous expansion")
    return result


def save_geomagnetic_context(geomag, phases, start, end, directory, *, dpi=None):
    """Five native-cadence index panels and two exact phase interval bands."""
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates
    from matplotlib.patches import Patch
    from .kaw_wavelet_plots import _save
    start, end = map(utc, (start, end))
    lo, hi = map(utc, (phases.attrs["plot_start_utc"], phases.attrs["plot_end_utc"]))
    sc = {"no_storm":"#bdbdbd", "main":"#d95f52", "recovery":"#4478b2", "unknown":"#e5e5e5"}
    uc = {"growth":"#3b906b", "expansion":"#e28d37", "recovery":"#8264b3", "unknown":"#e5e5e5"}
    with plt.rc_context({"font.size":15, "axes.labelsize":15, "xtick.labelsize":15,
                         "ytick.labelsize":15, "legend.fontsize":12}):
        fig, axes = plt.subplots(7, 1, figsize=(13, 13), sharex=True,
                                 gridspec_kw={"height_ratios":[2]*5+[.65,.65]}, layout="constrained")
        for ax, name in zip(axes[:5], ["Dst","SYM_H","AE","AU","AL"]):
            key = f"geomag_{name}_nT"
            if key in geomag:
                da = geomag[key].dropna("time").sel(time=slice(lo, hi))
                times, values = da.time.values, da.values
                if len(times):
                    step = 3600 if name == "Dst" else 60
                    breaks = np.flatnonzero(np.diff(times)/np.timedelta64(1,"s") > 1.5*step)+1
                    for inds in np.split(np.arange(len(times)), breaks):
                        if name == "Dst":
                            ax.plot(times[inds], values[inds], "o-", color="black", ms=3, lw=1)
                        else:
                            ax.plot(times[inds], values[inds], color="black", lw=1, marker="." if len(inds)==1 else None)
                else:
                    ax.text(.5,.5,"No valid data", transform=ax.transAxes, ha="center")
            else:
                ax.text(.5,.5,"Unavailable", transform=ax.transAxes, ha="center")
            ax.set_ylabel(f"{name.replace('_','-')}\n[nT]")
            ax.grid(True, alpha=.35)
        for ax, prefix, colors, label in ((axes[5],"storm",sc,"Storm"),(axes[6],"substorm",uc,"Substorm")):
            for a,b,phase in zip(phases[f"{prefix}_start"].values, phases[f"{prefix}_end"].values, phases[f"{prefix}_phase"].values):
                ax.axvspan(a,b, facecolor=colors[str(phase)], alpha=.9,
                           hatch="///" if phase=="unknown" else None, edgecolor="0.6" if phase=="unknown" else "none")
            ax.set_yticks([])
            ax.set_ylabel(label)
            ax.legend(handles=[Patch(facecolor=c, label=k.replace("_"," ").title(),
                                     hatch="///" if k=="unknown" else None) for k,c in colors.items()],
                      loc="upper left", bbox_to_anchor=(1.005,1.), borderaxespad=0., ncol=1)
        for ax in axes:
            if ax in axes[:5]:
                ax.axvspan(start,end,color="#f4d35e",alpha=.23,zorder=0)
            ax.axvline(start,color="#9c6b00",ls="--",lw=.9)
            ax.axvline(end,color="#9c6b00",ls="--",lw=.9)
            ax.set_xlim(lo,hi)
        locator=mdates.AutoDateLocator(minticks=4, maxticks=9, tz="UTC")
        axes[-1].xaxis.set_major_locator(locator)
        axes[-1].xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator,tz="UTC"))
        axes[-1].set_xlabel("Time [UTC]")
        fig.suptitle(f"Geomagnetic indices and activity phases\n{start} – {end} UTC (analysis interval)")
        return _save(fig, Path(directory), "Arase_geomagnetic_indices.png", dpi=dpi)
