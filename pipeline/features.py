"""Feature extraction and compact light-curve packing for ZTF alerts.

All photometric features use ALeRCE's reference-corrected apparent magnitude (`magpsf_corr`),
not the difference-image magnitude (`magpsf`), which only measures the flux change against the
reference image and says nothing about how bright the star actually is.
"""

import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

MAX_LC_POINTS = 64
BANDS = (1, 2)  # ZTF g, r (fid=3 i-band is too sparse for a baseline)
MIN_BASELINE_POINTS = 10
RECENT_DAYS = 30.0
# ALeRCE writes sigmapsf_corr = 100 when the reference correction is invalid (e.g. moving star)
BAD_CORR_ERR = 1.0
QUIET_TOL_MAG = 0.15  # a point within this of its reference counts as quiet state
MIN_QUIET_POINTS = 4
SCATTER_FLOOR_MAG = 0.05  # never trust a scatter below ZTF's systematic floor

FEATURE_NAMES = [
    "dip_mag",
    "dip_sigma",
    "amp_mag",
    "rise_slope",
    "fade_slope",
    "g_minus_r",
    "color_drift",
    "lc_entropy",
    "neg_frac",
    "timespan_days",
    "rb_median",
]


def normalized_entropy(probs: List[float]) -> float:
    """Shannon entropy normalized by log(number of classes), so 1.0 = uniform over all classes."""
    n_classes = len(probs)
    arr = np.asarray([p for p in probs if p > 0], dtype=np.float64)
    if n_classes <= 1 or arr.size == 0:
        return 0.0
    arr = arr / arr.sum()
    h = -float(np.sum(arr * np.log(arr)))
    return float(np.clip(h / np.log(n_classes), 0.0, 1.0))


def _version_key(version: Any) -> Tuple[int, ...]:
    return tuple(int(n) for n in re.findall(r"\d+", str(version)))


def latest_version_rows(rows: pd.DataFrame) -> pd.DataFrame:
    """Keep only the newest classifier_version (ALeRCE returns several versions side by side)."""
    if rows.empty or "classifier_version" not in rows.columns:
        return rows
    latest = max(rows["classifier_version"].unique(), key=_version_key)
    return rows[rows["classifier_version"] == latest]


def parse_classifier_summary(prob_df: Optional[pd.DataFrame]) -> Dict[str, Any]:
    """Extract top class, top probability and light-curve classifier entropy (latest versions only)."""
    out = {
        "stamp_top_class": "UNKNOWN",
        "stamp_top_prob": 0.0,
        "lc_top_class": "UNKNOWN",
        "lc_top_prob": 0.0,
        "lc_entropy": 0.0,
    }
    if prob_df is None or prob_df.empty:
        return out

    stamp_rows = latest_version_rows(prob_df[prob_df["classifier_name"] == "stamp_classifier"])
    if not stamp_rows.empty:
        best = stamp_rows.sort_values("probability", ascending=False).iloc[0]
        out["stamp_top_class"] = str(best["class_name"])
        out["stamp_top_prob"] = float(best["probability"])

    lc_rows = latest_version_rows(prob_df[prob_df["classifier_name"] == "lc_classifier"])
    if not lc_rows.empty:
        lc_sorted = lc_rows.sort_values("probability", ascending=False)
        best = lc_sorted.iloc[0]
        out["lc_top_class"] = str(best["class_name"])
        out["lc_top_prob"] = float(best["probability"])
        out["lc_entropy"] = normalized_entropy(lc_sorted["probability"].astype(float).tolist())

    return out


def compute_color_series(df: pd.DataFrame, max_pair_dt_days: float = 2.0) -> Tuple[float, float]:
    """Median (g - r) color and its drift (late minus early) from paired g/r points of column `mag`."""
    g_df = df[df["fid"] == 1][["mjd", "mag"]].sort_values("mjd")
    r_df = df[df["fid"] == 2][["mjd", "mag"]].sort_values("mjd")
    if g_df.empty or r_df.empty:
        return 0.0, 0.0

    r_mjd = r_df["mjd"].to_numpy(dtype=np.float64)
    r_mag = r_df["mag"].to_numpy(dtype=np.float64)

    pairs: List[Tuple[float, float]] = []
    for t, m in zip(g_df["mjd"].to_numpy(dtype=np.float64), g_df["mag"].to_numpy(dtype=np.float64)):
        idx = int(np.argmin(np.abs(r_mjd - t)))
        if abs(r_mjd[idx] - t) <= max_pair_dt_days:
            pairs.append((t, m - float(r_mag[idx])))

    if not pairs:
        return float(g_df["mag"].median() - r_df["mag"].median()), 0.0

    colors = np.array([c for _, c in pairs], dtype=np.float64)
    med_color = float(np.median(colors))
    if len(pairs) >= 3:
        half = len(colors) // 2
        drift = float(np.median(colors[half:]) - np.median(colors[:half]))
    else:
        drift = 0.0
    return med_color, drift


def reference_mag(mag_corr: np.ndarray, mag_diff: np.ndarray, sign: np.ndarray) -> np.ndarray:
    """Star's magnitude in the reference image, recovered per detection: F_ref = F_corr - sign * F_diff.

    The reference is a coadd of many nights, so unlike the median of alert detections it is not biased
    toward epochs that happened to differ from it (alerts only exist when the star moved away from it).
    """
    f_ref = 10 ** (-0.4 * mag_corr) - sign * 10 ** (-0.4 * mag_diff)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(f_ref > 0, -2.5 * np.log10(f_ref), np.nan)


def band_dip(
    mjd: np.ndarray, mag: np.ndarray, err: np.ndarray, ref_mag: np.ndarray, t_end: float
) -> Tuple[float, float]:
    """Drop of the recent faint state below the band's reference-image brightness.

    Returns (dip_mag, dip_sigma): median of the 2 faintest points in the last RECENT_DAYS minus the
    median reference magnitude, and that drop divided by the band's quiet-state scatter (robust MAD of
    points at/above the reference, all points if fewer than MIN_QUIET_POINTS) and point error.
    """
    if mag.size < MIN_BASELINE_POINTS or not np.isfinite(ref_mag).any():
        return 0.0, 0.0
    recent = mjd >= t_end - RECENT_DAYS
    if np.count_nonzero(recent) < 2:
        return 0.0, 0.0

    baseline = float(np.nanmedian(ref_mag))
    # Scatter from the quiet (at/above reference) side only: dips must not inflate their own noise
    quiet = mag[mag <= ref_mag + QUIET_TOL_MAG]
    pool = quiet if quiet.size >= MIN_QUIET_POINTS else mag
    scatter = 1.4826 * float(np.median(np.abs(pool - np.median(pool))))
    scatter = max(scatter, float(np.median(err)), SCATTER_FLOOR_MAG)
    r_mag, r_err = mag[recent], err[recent]
    faintest = np.argsort(r_mag)[::-1][:2]
    dip = float(np.median(r_mag[faintest])) - baseline
    noise = float(np.hypot(scatter, np.median(r_err[faintest])))
    return dip, (dip / noise if noise > 0 else 0.0)


def _norm_sign(v: Any) -> int:
    # ALeRCE returns 1 / -1 (or 't' / 'f' in some schemas)
    if isinstance(v, str):
        return -1 if v.strip().lower() in ("-1", "f", "false", "0") else 1
    try:
        return -1 if int(v) <= 0 else 1
    except Exception:
        return 1


def extract_features_and_pack(
    det_df: pd.DataFrame,
    prob_df: Optional[pd.DataFrame],
) -> Optional[Dict[str, Any]]:
    """Compute physical/AI features on apparent magnitudes and pack the light curve.

    Returns None when the object has fewer than MIN_BASELINE_POINTS valid corrected g/r points.
    """
    needed = {"mjd", "fid", "magpsf", "magpsf_corr", "sigmapsf_corr"}
    if det_df is None or det_df.empty or not needed.issubset(det_df.columns):
        return None

    df = det_df[det_df["fid"].isin(BANDS)].dropna(subset=["mjd"]).sort_values("mjd").reset_index(drop=True)
    if df.empty:
        return None

    corr_err = df["sigmapsf_corr"].astype(float)
    no_flag = pd.Series(False, index=df.index)
    corrected = df["corrected"].fillna(False).astype(bool) if "corrected" in df else ~no_flag
    dubious = df["dubious"].fillna(False).astype(bool) if "dubious" in df else no_flag
    valid = (
        np.isfinite(df["magpsf_corr"].astype(float))
        & np.isfinite(corr_err)
        & (corr_err < BAD_CORR_ERR)
        & corrected
        & ~dubious
    )
    bad_corr_frac = float(1.0 - valid.mean())

    df = df[valid].reset_index(drop=True)
    if len(df) < MIN_BASELINE_POINTS:
        return None

    mjd = df["mjd"].to_numpy(dtype=np.float64)
    mag = df["magpsf_corr"].to_numpy(dtype=np.float64)
    err_ext = df["sigmapsf_corr_ext"] if "sigmapsf_corr_ext" in df else df["sigmapsf_corr"]
    err = err_ext.fillna(df["sigmapsf_corr"]).to_numpy(dtype=np.float64)
    fid = df["fid"].to_numpy(dtype=np.int8)
    signs = (df["isdiffpos"] if "isdiffpos" in df else pd.Series(1, index=df.index)).map(_norm_sign)
    signs = signs.to_numpy(dtype=np.int8)
    ref_mag = reference_mag(mag, df["magpsf"].to_numpy(dtype=np.float64), signs.astype(np.float64))
    rb = (df["rb"] if "rb" in df else pd.Series(0.75, index=df.index)).fillna(0.75).to_numpy(dtype=np.float64)

    dips, amps = [], []
    for band_id in BANDS:
        m = fid == band_id
        if np.count_nonzero(m) >= 2:
            b_mag = mag[m]
            # 5th-95th percentile when enough points exist to ignore single-epoch glitches
            amps.append(float(np.percentile(b_mag, 95) - np.percentile(b_mag, 5)) if b_mag.size >= 8
                        else float(np.ptp(b_mag)))
            dips.append(band_dip(mjd[m], b_mag, err[m], ref_mag[m], t_end=float(mjd[-1])))
    dip_mag, dip_sigma = max(dips, key=lambda d: d[1]) if dips else (0.0, 0.0)
    amp_mag = max(amps) if amps else 0.0

    # Rise and fade slopes around the brightest point of the best-sampled band
    main_band = max(BANDS, key=lambda b: int(np.count_nonzero(fid == b)))
    bm = fid == main_band
    b_mjd, b_mag = mjd[bm], mag[bm]
    i_bright = int(np.argmin(b_mag))
    dt_rise = float(b_mjd[i_bright] - b_mjd[0])
    dt_fade = float(b_mjd[-1] - b_mjd[i_bright])
    rise_slope = float((b_mag[i_bright] - b_mag[0]) / dt_rise) if dt_rise > 0.05 else 0.0
    fade_slope = float((b_mag[-1] - b_mag[i_bright]) / dt_fade) if dt_fade > 0.05 else 0.0
    rise_slope = float(np.clip(rise_slope, -5.0, 5.0))
    fade_slope = float(np.clip(fade_slope, -5.0, 5.0))

    g_minus_r, color_drift = compute_color_series(pd.DataFrame({"mjd": mjd, "fid": fid, "mag": mag}))
    cls_info = parse_classifier_summary(prob_df)

    features = np.array(
        [
            dip_mag,
            dip_sigma,
            amp_mag,
            rise_slope,
            fade_slope,
            g_minus_r,
            color_drift,
            cls_info["lc_entropy"],
            float(np.mean(signs == -1)),
            float(mjd[-1] - mjd[0]),
            float(np.median(rb)),
        ],
        dtype=np.float32,
    )

    # Pack last MAX_LC_POINTS valid detections into fixed-length NaN-padded arrays
    n = len(df)
    sub_n = min(n, MAX_LC_POINTS)
    tail = slice(n - sub_n, n)
    t0 = float(mjd[n - sub_n])

    lc_dt = np.full(MAX_LC_POINTS, np.nan, dtype=np.float32)
    lc_mag = np.full(MAX_LC_POINTS, np.nan, dtype=np.float32)
    lc_err = np.full(MAX_LC_POINTS, np.nan, dtype=np.float32)
    lc_fid = np.zeros(MAX_LC_POINTS, dtype=np.int8)
    lc_sign = np.zeros(MAX_LC_POINTS, dtype=np.int8)

    lc_dt[:sub_n] = mjd[tail] - t0
    lc_mag[:sub_n] = mag[tail]
    lc_err[:sub_n] = err[tail]
    lc_fid[:sub_n] = fid[tail]
    lc_sign[:sub_n] = signs[tail]

    return {
        "features": features,
        "lc_dt": lc_dt,
        "lc_mag": lc_mag,
        "lc_err": lc_err,
        "lc_fid": lc_fid,
        "lc_sign": lc_sign,
        "ndet": int(n),
        "bad_corr_frac": bad_corr_frac,
        "t0_mjd": t0,
        "brightest_mag": float(np.min(mag)),
        **cls_info,
    }


if __name__ == "__main__":
    # Self-check: a flat star with a fresh 0.8 mag dip must be flagged; a flat star must not.
    t = np.arange(60.0)
    flat = np.full(60, 16.0) + np.random.default_rng(0).normal(0, 0.02, 60)
    dipped = flat.copy()
    dipped[-4:] += 0.8
    e = np.full(60, 0.02)
    ref = np.full(60, 16.0)
    d_flat = band_dip(t, flat, e, ref, t_end=59.0)
    d_dip = band_dip(t, dipped, e, ref, t_end=59.0)
    # Active dimmer: 40% of history in 1.5-3 mag dips must not mask the fresh dip (V0963 Mon case)
    active = dipped.copy()
    active[5:29] += np.linspace(1.5, 3.0, 24)
    d_active = band_dip(t, active, e, ref, t_end=59.0)
    assert d_active[1] > 3.0, d_active
    # F_corr = F_ref + F_diff for a positive detection: 15.0 total with 16.0 diff -> ref ~15.55
    assert abs(reference_mag(np.array([15.0]), np.array([16.0]), np.array([1.0]))[0] - 15.546) < 0.01
    assert d_flat[0] < 0.1 and d_flat[1] < 3.0, d_flat
    assert d_dip[0] > 0.7 and d_dip[1] > 3.0, d_dip
    assert abs(normalized_entropy([1 / 15] * 15) - 1.0) < 1e-9
    assert normalized_entropy([1.0] + [0.0] * 14) == 0.0
    print("features self-check OK", d_flat, d_dip)
