"""Deep vetting of one Sunday pick, offline from the nightly worker: merged light curve, catalog scope check,
identity vs blending, an IR-excess flag (a flag, not a class) and a VSX submission draft.

Usage:
    python scripts/deep_vet.py <ZTF_OID>
    python scripts/deep_vet.py --self-check

Output: journal/vetting/<OID>/<OID>_lc.png and VSX_DRAFT_<OID>.md
"""

import math
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import requests  # noqa: E402
from alerce.core import Alerce  # noqa: E402
from astropy import units as u  # noqa: E402
from astropy.coordinates import EarthLocation, SkyCoord  # noqa: E402
from astropy.time import Time  # noqa: E402
from scipy.optimize import minimize_scalar  # noqa: E402
from scipy.stats import binom  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pipeline.catalog import _query_simbad, _query_tns, _query_vsx, vizier_rows  # noqa: E402

SNAD_URL = "https://db.ztf.snad.space/api/v3/data/dr24/circle/full/json"
PALOMAR = EarthLocation.from_geodetic(lon=-116.8597 * u.deg, lat=33.3563 * u.deg, height=1712 * u.m)
BANDS = {"zg": ("g", "#2a9d8f"), "zr": ("r", "#c0392b")}
ALERT_FID = {1: "zg", 2: "zr"}
PAIR_TOL_DAYS = 0.005  # an alert and a DR point closer than this come from the same exposure
ID_RADIUS, NEIGHBOR_RADIUS, BLEND_RADIUS, BLEND_DG = 2.0, 10.0, 5.0, 3.0
# Quarantine, not veto: RUWE > 1.25 marks a likely unresolved binary (Penoyre+2022, Castro-Ginard+2024), which
# invalidates single-star CMD/SED use; real ringed/circumbinary dippers can sit at 1.25-1.4.
RUWE_QUARANTINE = 1.25
C_STAR_NSIGMA = 3.0
IPD_GOFHA_MAX, IPD_FMP_MAX = 0.1, 2
W1_SAT, W3_SAT = 8.0, 3.8
DIP_WINDOW_DAYS, DIP_DEPTH_MAG, MIN_DIP_EPOCHS = 30.0, 0.5, 3
G_CENSOR_MAG = 20.0  # ZTF g 5-sigma limit ~20.8: faint g points are censored, faking blueing in dips
CODY_DIPPER, CODY_FRAC, CODY_MIN_N = 0.25, 0.10, 20
COLOR_MIN_PAIRS, COLOR_MIN_DEPTH, COLOR_NSIGMA = 5, 0.10, 3.0
COLOR_MIN_BASE = 10  # quiet points per band and field needed for a zero level
G_DROPOUT_P = 0.01  # chance probability below which missing in-dip g detections count as censoring
G_DROPOUT_MAG = 19.0  # brighter g points do not get lost: moonlit nights still reach ~19.5
STEEPEST_DUST = 1.5  # dg/dr of small-grain dust, for the faintest g a dip of a given r depth can reach

# Fixed scope table: (G_min, G_max, Dec_min, Dec_max); None = no limit. First version by design: transparent,
# fast, no extra queries. It ignores crowding and sky-coverage holes.
SCOPE = {
    "VSX": (None, None, None, None),
    "SIMBAD": (None, None, None, None),
    "TNS": (None, None, None, None),
    "Gaia DR3 vari": (None, 20.5, None, None),
    "ASAS-SN vari": (10.0, 17.0, None, None),
}


# ---------- pure logic (self-checked) ----------

def scope_state(name: str, gmag: float, dec: float) -> Optional[str]:
    """None if in scope, else the 'OUT_OF_SCOPE (...)' reason."""
    g_lo, g_hi, d_lo, d_hi = SCOPE[name]
    if g_hi is not None and not (gmag <= g_hi):
        return f"OUT_OF_SCOPE (G={gmag:.2f} > {g_hi})"
    if g_lo is not None and gmag < g_lo:
        return f"OUT_OF_SCOPE (G={gmag:.2f} < {g_lo}, saturated)"
    if (d_lo is not None and dec < d_lo) or (d_hi is not None and dec > d_hi):
        return f"OUT_OF_SCOPE (Dec={dec:+.1f})"
    return None


def ir_excess_flag(wise: Optional[Dict[str, str]]) -> Tuple[str, str]:
    """IR_EXCESS YES/NO/UNCERTAIN from AllWISE colors; W2-W3 only used if W3 is a clean real detection."""
    if wise is None:
        return "UNCERTAIN", "no AllWISE source within 2\""
    qph, ccf, ex = wise["qph"], wise["ccf"], wise["ex"]
    if qph[:2].strip("AB"):
        return "UNCERTAIN", f"W1/W2 quality {qph[:2]} (need A/B)"
    if float(wise["W1mag"]) < W1_SAT:
        return "UNCERTAIN", f"W1={wise['W1mag']} < {W1_SAT}: saturated"
    w12 = float(wise["W1mag"]) - float(wise["W2mag"])
    w23 = None
    if qph[2] == "U":
        w3 = "W3-unconstrained (ph_qual=U is a 95% upper limit, not proof of disklessness)"
    elif qph[2] not in "AB" or ccf != "0000" or ex != "0":
        w3 = f"W2-W3 unused (qph={qph}, ccf={ccf}, ex={ex})"
    elif float(wise["W3mag"]) < W3_SAT:
        w3 = f"W3={wise['W3mag']} < {W3_SAT}: saturated"
    elif not koenig_w3_ok(float(wise["snr3"] or 0), float(wise["chi2W3"] or "inf")):
        w3 = f"W3 rejected by Koenig+2014 PAH/PSF rchi2 cut (snr3={wise['snr3']}, chi2W3={wise['chi2W3']})"
    else:
        w23 = float(wise["W2mag"]) - float(wise["W3mag"])
        w3 = f"W2-W3={w23:+.2f}"
    txt = f"W1-W2={w12:+.2f}, {w3}"
    # Photospheres sit near 0 in both colors; Koenig & Leisawitz 2014 class II disks reach W1-W2>0.25, W2-W3>1
    if w12 >= 0.25 or (w23 is not None and w23 >= 1.0):
        return "YES", txt
    if w23 is not None and w12 < 0.15 and w23 < 0.5:
        return "NO", txt
    return "UNCERTAIN", txt + " (no clean W3: a W1-W2-only null does not rule out a disk)"


def koenig_w3_ok(snr: float, rchi2: float) -> bool:
    """Koenig & Leisawitz 2014: a real W3 point source, not an 11.3 um PAH nebular knot. Needs snr > 8 in practice."""
    return snr >= 5.0 and rchi2 < (snr - 8.0) / 8.0


def c_star_sigma(gmag: float, bprp: float, c_raw: float) -> Tuple[float, float, bool]:
    """Riello+2021 Eq. 18 corrected BP/RP flux excess C*, its 1-sigma spread at this G, and whether |C*| > 3 sigma."""
    x = bprp
    if x < 0.5:
        f = 1.154360 + 0.033772 * x + 0.032277 * x ** 2
    elif x < 4.0:
        f = 1.162004 + 0.011464 * x + 0.049255 * x ** 2 - 0.005879 * x ** 3
    else:
        f = 1.057572 + 0.140537 * x
    c_star = c_raw - f
    sigma = 0.0059898 + 8.817481e-12 * gmag ** 7.618399
    return c_star, sigma, abs(c_star) > C_STAR_NSIGMA * sigma


def cody_asymmetry(mag: np.ndarray) -> float:
    """Cody+2014 M = (mean of top+bottom 10% - median) / std, in magnitudes: M > 0.25 dipper, < -0.25 burster."""
    mag = np.sort(mag[np.isfinite(mag)])
    if mag.size < CODY_MIN_N:
        return float("nan")
    k = max(1, int(round(CODY_FRAC * mag.size)))
    return float((np.mean(np.r_[mag[:k], mag[-k:]]) - np.median(mag)) / np.std(mag))


def cody_label(m: float) -> str:
    return "n<20" if not np.isfinite(m) else "dipper" if m > CODY_DIPPER else "burster" if m < -CODY_DIPPER else "symmetric"


def ipd_blend(fmp: str, gofha: str, nss: str, ruwe: str) -> bool:
    """Gaia IPD sign of a close double. gof_harmonic_amplitude alone rises with faintness and scan geometry,
    so it only counts together with an elevated RUWE (Fabricius+2021)."""
    return bool((nss and nss != "0") or (fmp and int(fmp) > IPD_FMP_MAX)
                or (gofha and ruwe and float(gofha) > IPD_GOFHA_MAX and float(ruwe) > RUWE_QUARANTINE))


def dip_epochs(bjd: np.ndarray, mag: np.ndarray, center: float, median: float) -> int:
    """Distinct nights within +/-DIP_WINDOW_DAYS of center that sit >= DIP_DEPTH_MAG below the band median."""
    m = (np.abs(bjd - center) <= DIP_WINDOW_DAYS) & (mag >= median + DIP_DEPTH_MAG)
    return int(np.unique(np.floor(bjd[m])).size)


def ir_label(flag: str, reason: str) -> str:
    """Wording for reports: AllWISE can show an excess, but its absence never proves a star has no disk."""
    if "failed" in reason:
        return "IR sorgusu başarısız"
    return "IR fazlası var" if flag == "YES" else "IR fazlası saptanmadı"


def nightly_means(df: pd.DataFrame) -> pd.DataFrame:
    """Inverse-variance mean per band, field and UT night (one Palomar night never crosses a UT day)."""
    w = 1.0 / df["err"] ** 2
    x = df.assign(night=np.floor(df["bjd"] - 0.5).astype(int), w=w, wm=w * df["mag"])
    x = x.groupby(["band", "field", "night"], as_index=False)[["w", "wm"]].sum()
    return x.assign(mag=x["wm"] / x["w"], err=x["w"] ** -0.5)[["band", "field", "night", "mag", "err"]]


def color_slope(dr: pd.DataFrame, center: float, half_window: float = DIP_WINDOW_DAYS) -> Dict[str, object]:
    """Slope of the g fading against the r fading (1 = grey, > 1 = reddening) in center +/- half_window days.

    Each band and field is measured from its own quiet median, so the line goes through the origin, and both axes carry
    errors. d(g-r)/dr is not used: r noise enters both of its axes and fakes blueing. Pairs share a night and a field.
    dr needs the columns band, field, bjd, mag, err."""
    out: Dict[str, object] = {"verdict": "INSUFFICIENT_COLOR_PAIRS", "slope": None, "slope_err": None, "n_pairs": 0,
                              "g_in_dip": None}
    inside = (dr["bjd"] - center).abs() <= half_window
    base = {}
    for key, q in dr[~inside].groupby(["band", "field"])["mag"]:
        if len(q) >= COLOR_MIN_BASE:
            med = q.median()
            base[key] = (med, 1.2533 * 1.4826 * float((q - med).abs().median()) / math.sqrt(len(q)))
    g_mag = dr.loc[inside & (dr["band"] == "zg"), "mag"]
    nights = nightly_means(dr)
    nights = nights[[(b, f) in base for b, f in zip(nights["band"], nights["field"])]]
    nights["d"] = [m - base[b, f][0] for b, f, m in zip(nights["band"], nights["field"], nights["mag"])]
    r = nights[nights["band"] == "zr"].merge(nights[nights["band"] == "zg"], on=["field", "night"], how="left",
                                           suffixes=("_r", "_g"))
    in_night = (r["night"] + 0.5 - center).abs() <= half_window + 0.5
    dip, quiet = r[in_night], r[~in_night]
    dip = dip.assign(g_base=[base.get(("zg", f), (float("nan"), 0.0))[0] for f in dip["field"]])

    def faintest(slope: float) -> float:  # g level the r depth implies, also where g itself is missing
        return float(np.nanmax([*(dip["g_base"] + slope * dip["d_r"]), *g_mag, float("-inf")]))

    lossy = dip[(dip["d_r"] >= COLOR_MIN_DEPTH) & (dip["g_base"] + STEEPEST_DUST * dip["d_r"] > G_DROPOUT_MAG)]
    usual = float(quiet["d_g"].notna().mean()) if len(quiet) else 0.0
    dropout = len(lossy) > 0 and binom.cdf(int(lossy["d_g"].notna().sum()), len(lossy), usual) < G_DROPOUT_P
    pairs = dip.dropna(subset=["d_g"])
    out["n_pairs"] = int((((pairs["d_r"] + pairs["d_g"]) / 2) >= COLOR_MIN_DEPTH).sum())  # both bands, so noise in one does not select
    enough = out["n_pairs"] >= COLOR_MIN_PAIRS
    level = faintest(1.0 if enough else STEEPEST_DUST)
    out["g_in_dip"] = level if math.isfinite(level) else None  # None: no g data at all
    if level > G_CENSOR_MAG or dropout:
        out["verdict"] = "CENSORED / UNCONSTRAINED"
        return out
    if not enough:
        return out
    x, y, ex, ey = (pairs[c].to_numpy(float) for c in ("d_r", "d_g", "err_r", "err_g"))

    def chi2(theta: float) -> float:  # effective-variance fit in the angle, so no slope is preferred by the parametrisation
        c, s = math.cos(theta), math.sin(theta)
        return float(np.sum((y * c - x * s) ** 2 / ((ey * c) ** 2 + (ex * s) ** 2)))

    best = minimize_scalar(chi2, bounds=(0.0, math.pi / 2), method="bounded", options={"xatol": 1e-7})
    step = 1e-3
    curv = (chi2(best.x + step) - 2 * chi2(best.x) + chi2(best.x - step)) / step ** 2
    slope, jac = math.tan(best.x), 1.0 / math.cos(best.x) ** 2
    scale = max(1.0, chi2(best.x) / (len(x) - 1))  # scatter beyond the listed errors widens the uncertainty
    var = jac ** 2 * 2.0 / curv * scale if curv > 0 else float("inf")
    # The zero level drifts by more than its formal error (ZTF calibration, slow stellar changes): measure it as the
    # scatter of the same residual in the other windows of this light curve.
    blocks = (quiet["d_g"] - slope * quiet["d_r"]).groupby(np.floor((quiet["night"] - center) / (2 * half_window)))
    blocks = blocks.median()[blocks.count() >= COLOR_MIN_PAIRS]
    zero = max([math.hypot(base["zg", f][1], slope * base["zr", f][1]) for f in pairs["field"]])
    zero = max(zero, float(blocks.std())) if len(blocks) > 2 else zero
    var += (zero * np.abs(x).sum() / float(np.sum(x ** 2))) ** 2
    err = math.sqrt(var)
    out["g_in_dip"] = max(out["g_in_dip"], faintest(slope))
    if out["g_in_dip"] > G_CENSOR_MAG:  # the fitted reddening puts the minimum below the limit after all
        out["verdict"] = "CENSORED / UNCONSTRAINED"
        return out
    sig = (slope - 1.0) / err
    out.update(slope=slope, slope_err=err,
               verdict="REDDENING" if sig > COLOR_NSIGMA else "BLUEING" if sig < -COLOR_NSIGMA else "GREY_CONSISTENT")
    return out


def overlap_offset(t_a: np.ndarray, m_a: np.ndarray, t_b: np.ndarray, m_b: np.ndarray) -> Tuple[float, int]:
    """Median of m_a - m_b in the shared time window (NaN if fewer than 5 points each)."""
    lo, hi = max(t_a.min(), t_b.min()), min(t_a.max(), t_b.max())
    a, b = m_a[(t_a >= lo) & (t_a <= hi)], m_b[(t_b >= lo) & (t_b <= hi)]
    if a.size < 5 or b.size < 5:
        return float("nan"), 0
    return float(np.median(a) - np.median(b)), int(min(a.size, b.size))


def paired_offset(t_a: np.ndarray, m_a: np.ndarray, t_b: np.ndarray, m_b: np.ndarray) -> Tuple[float, int]:
    """Median of m_a - m_b over same-exposure pairs. Alerts exist mostly in dips, so window medians would be biased."""
    if t_a.size == 0 or t_b.size == 0:
        return float("nan"), 0
    order = np.argsort(t_b)
    tb, mb = t_b[order], m_b[order]
    idx = np.clip(np.searchsorted(tb, t_a), 1, tb.size - 1) if tb.size > 1 else np.zeros(t_a.size, int)
    left = np.maximum(idx - 1, 0)
    near = np.where(np.abs(tb[left] - t_a) < np.abs(tb[idx] - t_a), left, idx)
    ok = np.abs(tb[near] - t_a) < PAIR_TOL_DAYS
    return (float(np.median(m_a[ok] - mb[near[ok]])), int(ok.sum())) if ok.any() else (float("nan"), 0)


def self_check() -> None:
    assert scope_state("ASAS-SN vari", 18.46, 7.0) == "OUT_OF_SCOPE (G=18.46 > 17.0)"
    assert scope_state("ASAS-SN vari", 16.8, 7.0) is None
    assert scope_state("VSX", 21.0, -80.0) is None
    clean = {"W1mag": "12.408", "W2mag": "12.031", "W3mag": "11.105", "qph": "AABU", "ccf": "0000", "ex": "0",
             "snr3": "6.4", "chi2W3": "0.878"}
    flag, txt = ir_excess_flag(clean)
    assert flag == "YES" and "Koenig+2014" in txt, txt  # W1-W2 carries it; snr3=6.4 W3 fails the PAH cut
    photo = dict(clean, W2mag="12.40", W3mag="12.30", snr3="20", chi2W3="1.0")
    assert ir_excess_flag(photo)[0] == "NO"
    assert ir_excess_flag(dict(photo, snr3="6.4"))[0] == "UNCERTAIN"  # PAH-suspect W3 cannot prove absence
    assert ir_excess_flag(dict(photo, ccf="00D0"))[0] == "UNCERTAIN"
    assert "W3-unconstrained" in ir_excess_flag(dict(photo, qph="AAUU"))[1]
    assert ir_excess_flag(dict(photo, W1mag="7.5"))[0] == "UNCERTAIN"
    assert ir_excess_flag(dict(clean, qph="CAAU"))[0] == "UNCERTAIN"
    assert ir_excess_flag(None)[0] == "UNCERTAIN"
    assert koenig_w3_ok(20.0, 1.0) and not koenig_w3_ok(20.0, 2.0) and not koenig_w3_ok(7.9, 0.0)
    c, s, bad = c_star_sigma(16.833633, 2.695517, 1.438)  # ZTF18abxiswj, hand-computed f(x)=1.43564
    assert abs(c - 0.00236) < 1e-4 and abs(s - 0.0253) < 1e-3 and not bad, (c, s)
    assert c_star_sigma(16.8, 0.3, 1.154360 + 0.033772 * 0.3 + 0.032277 * 0.09 + 0.2)[2]
    assert abs(c_star_sigma(18.0, 5.0, 1.057572 + 0.140537 * 5.0)[0]) < 1e-12
    rng = np.random.default_rng(1)
    base = rng.normal(17.0, 0.02, 200)
    assert cody_label(cody_asymmetry(base)) == "symmetric"
    assert cody_label(cody_asymmetry(np.r_[base, np.full(15, 18.5)])) == "dipper"
    assert cody_label(cody_asymmetry(np.r_[base, np.full(15, 15.5)])) == "burster"
    assert cody_label(cody_asymmetry(base[:10])) == "n<20"
    nights = np.array([0.1, 0.2, 1.1, 2.1, 40.0])
    assert not ipd_blend("1", "0.113", "0", "0.970")  # ZTF18abxiswj: faint-star gofha, single-star RUWE
    assert not ipd_blend("0", "0.219", "0", "0.948")  # ZTF18aaakxrr
    assert ipd_blend("0", "0.15", "0", "1.30") and ipd_blend("3", "", "0", "") and ipd_blend("0", "0.0", "2", "1.0")
    assert not ipd_blend("2", "", "", "")
    assert ir_label("NO", "") == ir_label("UNCERTAIN", "no clean W3") == "IR fazlası saptanmadı"
    assert ir_label("UNCERTAIN", "AllWISE query failed") == "IR sorgusu başarısız"
    assert dip_epochs(nights, np.full(5, 18.0), 1.0, 17.0) == 3  # two points on night 0 count once, day 40 is outside
    t = np.arange(20.0)
    assert abs(paired_offset(t + 0.001, t * 0 + 17.02, t, t * 0 + 17.0)[0] - 0.02) < 1e-9
    assert paired_offset(t + 0.5, t * 0, t, t * 0)[1] == 0
    assert abs(overlap_offset(t, t * 0 + 1.0, t + 5, t * 0)[0] - 1.0) < 1e-9
    print("deep_vet self-check OK")


# ---------- data ----------

def bjd_tdb(mjd: np.ndarray, coord: SkyCoord) -> np.ndarray:
    t = Time(mjd, format="mjd", scale="utc", location=PALOMAR)
    return (t.tdb + t.light_travel_time(coord, kind="barycentric")).jd


def fetch_dr(ra: float, dec: float) -> pd.DataFrame:
    resp = requests.get(SNAD_URL, params={"ra": ra, "dec": dec, "radius_arcsec": 1.5}, timeout=90)
    resp.raise_for_status()
    rows = []
    for dr_oid, obj in resp.json().items():
        band = obj["meta"]["filter"]
        if band not in BANDS:
            continue
        # SNAD returns only catflags == 0 points: len(lc) equals meta.ngoodobs
        assert len(obj["lc"]) == obj["meta"]["ngoodobs"], dr_oid
        rows += [(dr_oid, band, obj["meta"]["fieldid"], p["mjd"], p["mag"], p["magerr"]) for p in obj["lc"]]
    return pd.DataFrame(rows, columns=["dr_oid", "band", "field", "mjd", "mag", "err"])


def fetch_alerts(client: Alerce, oid: str) -> pd.DataFrame:
    det = client.query_detections(oid, format="pandas")
    det = det[det["fid"].isin(ALERT_FID) & det["corrected"].astype(bool) & (det["sigmapsf_corr"] < 1.0)]
    if "dubious" in det:
        det = det[~det["dubious"].astype(bool)]
    err = det["sigmapsf_corr_ext"] if "sigmapsf_corr_ext" in det else det["sigmapsf_corr"]
    return pd.DataFrame({"band": det["fid"].map(ALERT_FID), "mjd": det["mjd"], "mag": det["magpsf_corr"], "err": err}).dropna()


def to_dicts(rows: List[List[str]], cols: str) -> List[Dict[str, str]]:
    names = cols.split(",")
    return [dict(zip(names, r + [""] * (len(names) - len(r)))) for r in rows]


def query(cols: str, source: str, ra: float, dec: float, radius: float, max_rows: int = 50):
    """(rows, error_string)."""
    try:
        return to_dicts(vizier_rows(source, ra, dec, radius, cols, max_rows), cols), None
    except Exception as exc:
        return [], str(exc)[:120]


# ---------- report sections ----------

def offsets_report(dr: pd.DataFrame, alerts: pd.DataFrame) -> List[str]:
    lines = []
    for band in BANDS:
        b = dr[dr["band"] == band]
        oids = b["dr_oid"].value_counts().index.tolist()
        if not oids:
            continue
        ref = b[b["dr_oid"] == oids[0]]
        lines.append(f"- `{band}` reference DR oid `{oids[0]}` ({len(ref)} pts, median {ref['mag'].median():.3f})")
        for o in oids[1:]:
            x = b[b["dr_oid"] == o]
            off, n = overlap_offset(x["mjd"].values, x["mag"].values, ref["mjd"].values, ref["mag"].values)
            lines.append(f"  - DR `{o}` ({len(x)} pts, median {x['mag'].median():.3f}): overlap offset "
                         + (f"{off:+.3f} mag (n={n})" if n else "n/a (no overlap)"))
        a = alerts[alerts["band"] == band]
        off, n = paired_offset(a["mjd"].values, a["mag"].values, b["mjd"].values, b["mag"].values)
        post = int((a["mjd"] > b["mjd"].max()).sum())
        lines.append(f"  - Alert `magpsf_corr` - DR, same-exposure pairs: "
                     + (f"{off:+.3f} mag (n={n})" if n else "n/a") + f"; post-DR alerts: {post}")
    lines.append("- Offsets are reported, not applied: the plot shows each series as measured.")
    return lines


def catalog_report(ra: float, dec: float, gmag: float) -> Tuple[List[str], Dict[str, str]]:
    """(lines, {catalog: status}) with MATCH / NO_MATCH_IN_SCOPE / OUT_OF_SCOPE / FAILED per catalog."""
    def gaia_vari():
        rows, err = query("Source", "I/358/varisum", ra, dec, ID_RADIUS, 1)
        if err:
            raise RuntimeError(err)
        if not rows:
            return None
        cls, err = query("Class,ClassSc", "I/358/vclassre", ra, dec, ID_RADIUS, 1)
        return f"varisum {rows[0]['Source']}" + (f", vclassre {cls[0]['Class']} ({cls[0]['ClassSc']})" if cls else "")

    def asassn():
        rows, err = query("ASASSN-V,Type,Vmag,Per", "II/366/catv2021", ra, dec, 5.0, 1)
        if err:
            raise RuntimeError(err)
        return f"ASASSN-V {rows[0]['ASASSN-V']} {rows[0]['Type']} V={rows[0]['Vmag']}" if rows else None

    checks = [
        ("VSX", lambda: _query_vsx(ra, dec)),
        ("SIMBAD", lambda: _query_simbad(ra, dec)),
        ("TNS", lambda: _query_tns(ra, dec)),
        ("Gaia DR3 vari", gaia_vari),
        ("ASAS-SN vari", asassn),
    ]
    lines, states = [], {}
    for name, fn in checks:
        scope = scope_state(name, gmag, dec)
        try:
            hit = fn()
            state = f"MATCH: {hit}" if hit else (scope or "NO_MATCH_IN_SCOPE")
        except Exception as exc:
            state = f"FAILED ({str(exc)[:80]})"
        lines.append(f"- **{name}:** `{state}`")
        states[name] = state
    return lines, states


def identity_report(ra: float, dec: float) -> Tuple[List[str], Dict[str, object]]:
    info: Dict[str, object] = {"flags": []}
    lines = []
    gcols = "Source,RAJ2000,DEJ2000,RA_ICRS,DE_ICRS,Gmag,BP-RP,Plx,e_Plx,RUWE,VarFlag,E(BP/RP),IPDfmp,IPDgofha,NSS"
    gaia, err = query(gcols, "I/355/gaiadr3", ra, dec, NEIGHBOR_RADIUS)
    me = SkyCoord(ra * u.deg, dec * u.deg)
    for g in gaia:
        g["sep"] = me.separation(SkyCoord(float(g["RA_ICRS"]) * u.deg, float(g["DE_ICRS"]) * u.deg)).arcsec
    target = gaia[0] if gaia and gaia[0]["sep"] <= ID_RADIUS else None
    info["gaia"] = target
    if err:
        lines.append(f"- **Gaia DR3:** `FAILED ({err})`")
    elif target is None:
        lines.append(f"- **Gaia DR3:** no source within {ID_RADIUS}\"")
        info["flags"].append("NO_GAIA_ID")
    else:
        lines.append(f"- **Gaia DR3 {target['Source']}** at {target['sep']:.2f}\": G={target['Gmag']}, BP-RP={target['BP-RP']}, "
                     f"Plx={target['Plx']}+/-{target['e_Plx']} mas, RUWE={target['RUWE']}, VarFlag={target['VarFlag']}")
        if target["RUWE"] and float(target["RUWE"]) > RUWE_QUARANTINE:
            info["flags"].append(f"RUWE_QUARANTINE ({target['RUWE']} > {RUWE_QUARANTINE})")
            lines.append(f"  - RUWE_QUARANTINE: likely unresolved binary, so no single-star CMD/SED reading; "
                         "not a veto (ringed/circumbinary dippers can have RUWE 1.25-1.4)")
        g0 = float(target["Gmag"])
        if target["BP-RP"] and target["E(BP/RP)"]:
            c, s, bad = c_star_sigma(g0, float(target["BP-RP"]), float(target["E(BP/RP)"]))
            lines.append(f"  - Riello+2021 C*={c:+.4f} vs 3 sigma={C_STAR_NSIGMA * s:.4f} (E(BP/RP)={target['E(BP/RP)']})"
                         + (" **[GAIA_CSTAR_BLEND]**" if bad else ": BP/RP not contaminated"))
            if bad:
                info["flags"].append("GAIA_CSTAR_BLEND")
        fmp, gofha, nss = target["IPDfmp"], target["IPDgofha"], target["NSS"]
        ipd_bad = ipd_blend(fmp, gofha, nss, target["RUWE"])
        lines.append(f"  - IPD: frac_multi_peak={fmp}%, gof_harmonic_amplitude={gofha}, NSS={nss}"
                     + (" **[GAIA_IPD_BLEND]**" if ipd_bad else ""))
        if ipd_bad:
            info["flags"].append("GAIA_IPD_BLEND")
        for n in gaia[1:]:
            dg = float(n["Gmag"]) - g0 if n["Gmag"] else float("nan")
            risky = n["sep"] <= BLEND_RADIUS and dg < BLEND_DG
            lines.append(f"  - neighbor {n['Source']} at {n['sep']:.1f}\": G={n['Gmag'] or '?'} (dG={dg:+.2f})"
                         + (" **[BLENDING_RISK]**" if risky else ""))
            if risky:
                info["flags"].append("BLENDING_RISK")
        if len(gaia) == 1:
            lines.append(f"  - no other Gaia source within {NEIGHBOR_RADIUS:.0f}\"")

    tm, err = query("2MASS,Jmag,Hmag,Kmag,Qflg", "II/246/out", ra, dec, ID_RADIUS, 1)
    info["2mass"] = tm[0] if tm else None
    lines.append(f"- **2MASS:** " + (f"`FAILED ({err})`" if err else
                 f"J{tm[0]['2MASS']} J={tm[0]['Jmag']} H={tm[0]['Hmag']} Ks={tm[0]['Kmag']} Qflg={tm[0]['Qflg']}" if tm else "no source within 2\""))

    wcols = "AllWISE,W1mag,e_W1mag,W2mag,e_W2mag,W3mag,e_W3mag,W4mag,qph,ccf,ex,nb,snr3,chi2W3"
    wise, err = query(wcols, "II/328/allwise", ra, dec, ID_RADIUS, 1)
    info["wise"] = wise[0] if wise else None
    if err:
        lines.append(f"- **AllWISE:** `FAILED ({err})`")
        info["ir"] = ("UNCERTAIN", "AllWISE query failed")
    else:
        w = info["wise"]
        if w:
            lines.append(f"- **AllWISE {w['AllWISE']}:** W1={w['W1mag']} W2={w['W2mag']} W3={w['W3mag']} W4={w['W4mag']} "
                         f"qph={w['qph']} ccf={w['ccf']} ex={w['ex']} nb={w['nb']} snr3={w['snr3']} chi2W3={w['chi2W3']}")
        info["ir"] = ir_excess_flag(w)
    lines.append(f"- **IR_EXCESS: {info['ir'][0]}** ({info['ir'][1]}). AllWISE epoch ~2010, ZTF 2018+; "
                 "interstellar reddening shifts W1-W2 only slightly. This is a flag, not a class.")
    lines.append(f"  - {ir_label(*info['ir'])}")
    return lines, info


def lc_metrics(dr: pd.DataFrame, deep_bjd: float) -> Tuple[List[str], List[str]]:
    """(lines, flags): Cody M on the primary DR oid per band, in-dip sampling, dip colour, g-band censoring."""
    lines, flags, epochs = [], [], []
    for band in BANDS:
        b = dr[dr["band"] == band]
        if b.empty:
            continue
        primary = b["dr_oid"].value_counts().index[0]  # one field only, so field offsets cannot bias M
        m = cody_asymmetry(b.loc[b["dr_oid"] == primary, "mag"].to_numpy())
        n_dip = dip_epochs(b["bjd"].to_numpy(), b["mag"].to_numpy(), deep_bjd, float(b["mag"].median()))
        epochs.append(n_dip)
        lines.append(f"- `{band}` Cody+2014 M={m:+.2f} ({cody_label(m)}, DR oid `{primary}`); "
                     f"nights >= {DIP_DEPTH_MAG} mag below median within +/-{DIP_WINDOW_DAYS:.0f} d of deepest point: {n_dip}")
    if max(epochs, default=0) < MIN_DIP_EPOCHS:
        flags.append("LOW_DIP_SAMPLING")
        lines.append(f"- **[LOW_DIP_SAMPLING]** fewer than {MIN_DIP_EPOCHS} independent nights in the deepest dip")
    c = color_slope(dr, deep_bjd)
    fit = "" if c["slope"] is None else f": dg/dr={c['slope']:.2f}+/-{c['slope_err']:.2f} (1 = grey, >1 = reddening)"
    lines.append(f"- Dip colour {c['verdict']}{fit}; {c['n_pairs']} same-night same-field pairs in the dip")
    g = dr.loc[dr["band"] == "zg", "mag"]
    if not g.empty and g.max() >= G_CENSOR_MAG:
        flags.append("G_CENSORING_WARNING")
        lines.append(f"- **[G_CENSORING_WARNING]** faintest zg = {g.max():.2f} >= {G_CENSOR_MAG}: near the ZTF g 5-sigma limit "
                     "(~20.8) the faintest g points are missing, which fakes blueing in dips by up to -1 mag. Do not claim "
                     "UXor scattered-light blueing without ZFPS linear-flux forced photometry.")
    return lines, flags


# ---------- plot ----------

def plot(dr: pd.DataFrame, alerts: pd.DataFrame, oid: str, out: Path) -> Dict[str, float]:
    fig, (top, bot) = plt.subplots(2, 1, figsize=(10, 7.5), dpi=130)
    stats: Dict[str, float] = {}
    best = (-np.inf, None)
    for band, (label, color) in BANDS.items():
        d, a = dr[dr["band"] == band].sort_values("bjd"), alerts[alerts["band"] == band].sort_values("bjd")
        if d.empty:
            continue
        depth = d["mag"] - d["mag"].median()
        i = int(np.argmax(depth.values))
        if depth.values[i] > best[0]:
            best = (depth.values[i], d["bjd"].values[i])
        stats[f"{band}_max"], stats[f"{band}_min"] = float(d["mag"].min()), float(d["mag"].max())
        for q in (1, 5, 95, 99):
            stats[f"{band}_p{q:02d}"] = float(d["mag"].quantile(q / 100))
        for ax in (top, bot):
            ax.errorbar(d["bjd"] - 2400000, d["mag"], d["err"], fmt="o", ms=2.5, lw=0.5, color=color, alpha=0.75,
                        label=f"ZTF DR {label} (catflags=0, n={len(d)})")
            if not a.empty:
                ax.errorbar(a["bjd"] - 2400000, a["mag"], a["err"], fmt="^", ms=3, lw=0.5, mfc="none", color=color,
                            alpha=0.9, label=f"alert {label} magpsf_corr (n={len(a)})")
    stats["deep_bjd"] = float(best[1])
    for ax in (top, bot):
        ax.invert_yaxis()
        ax.set_ylabel("Apparent magnitude")
        ax.grid(alpha=0.25)
    bot.set_xlim(best[1] - 2400000 - 60, best[1] - 2400000 + 60)
    win = pd.concat([dr, alerts])
    win = win[(win["bjd"] > best[1] - 60) & (win["bjd"] < best[1] + 60)]
    bot.set_ylim(win["mag"].max() + 0.2, win["mag"].min() - 0.2)
    bot.set_xlabel("BJD_TDB - 2400000")
    top.set_title(f"{oid}: full ZTF light curve")
    bot.set_title(f"Deepest dimming, +/-60 d around BJD_TDB {best[1]:.4f}")
    top.legend(fontsize=7, loc="best")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return stats


# ---------- main ----------

def main(oid: str) -> Optional[Dict[str, object]]:
    """Vet one object; returns {oid, ra, dec, states, flags, png, draft}, or None without ZTF DR data."""
    client = Alerce()
    obj = client.query_object(oid, format="json")
    ra, dec = float(obj["meanra"]), float(obj["meandec"])
    coord = SkyCoord(ra * u.deg, dec * u.deg)
    out_dir = Path("journal") / "vetting" / oid
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[INFO] {oid} RA={ra:.6f} Dec={dec:+.6f}")

    dr, alerts = fetch_dr(ra, dec), fetch_alerts(client, oid)
    if dr.empty:
        print("[ERR] no ZTF DR data within 1.5\"")
        return None
    dr["bjd"], alerts["bjd"] = bjd_tdb(dr["mjd"].values, coord), bjd_tdb(alerts["mjd"].values, coord)
    print(f"[INFO] DR: {dr['dr_oid'].nunique()} oids, {len(dr)} catflags=0 pts | alerts: {len(alerts)}")

    id_lines, info = identity_report(ra, dec)
    gaia = info["gaia"]
    gmag = float(gaia["Gmag"]) if gaia else float("nan")
    cat_lines, states = catalog_report(ra, dec, gmag)
    off_lines = offsets_report(dr, alerts)

    png = out_dir / f"{oid}_lc.png"
    stats = plot(dr, alerts, oid, png)
    band = "zr" if "zr_max" in stats else "zg"
    lc_lines, lc_flags = lc_metrics(dr, stats["deep_bjd"])

    def range_line(b: str, head: str) -> str:
        return (f"- **Range ({b}{head}):** {stats[f'{b}_max']:.2f} - {stats[f'{b}_min']:.2f} "
                f"(5th-95th percentile {stats[f'{b}_p05']:.2f} - {stats[f'{b}_p95']:.2f}, OEJV 228; "
                f"1st-99th {stats[f'{b}_p01']:.2f} - {stats[f'{b}_p99']:.2f})")

    j2000 = (f"{float(gaia['RAJ2000']):.6f} {float(gaia['DEJ2000']):+.6f} (Gaia DR3, epoch J2000)" if gaia
             else f"{ra:.6f} {dec:+.6f} (ZTF mean, not Gaia)")
    ids = [f"ZTF alert {oid}"] + (["Gaia DR3 " + gaia["Source"]] if gaia else [])
    ids += [f"2MASS J{info['2mass']['2MASS']}"] if info["2mass"] else []
    ids += [f"WISE {info['wise']['AllWISE']}"] if info["wise"] else []
    flags = info["flags"] + lc_flags + [f"IR_EXCESS={info['ir'][0]}"]

    md = [
        f"# VSX draft - {oid}",
        "",
        "Copy into the VSX submission form; fields in <angle brackets> are yours to decide.",
        "",
        "## Submission fields",
        f"- **Name:** <designation>",
        f"- **Coordinates (J2000):** {j2000}",
        f"- **Cross-IDs:** {'; '.join(ids)}",
        f"- **Variability type:** <type> (aperiodic dimming; no period searched in this version)",
        range_line(band, ", observed extremes, ZTF DR catflags=0"),
    ]
    md += [range_line(b, "") for b in BANDS if b != band and f"{b}_max" in stats]
    md += [
        f"- **Epoch of deepest observed minimum:** BJD_TDB {stats['deep_bjd']:.5f}",
        "- **Period:** none (not searched)",
        f"- **Data:** ZTF DR via SNAD ({dr['dr_oid'].nunique()} DR oids, {len(dr)} catflags=0 points, "
        f"BJD_TDB {dr['bjd'].min():.1f} - {dr['bjd'].max():.1f}) + {len(alerts)} ALeRCE alerts (`magpsf_corr`)",
        f"- **Flags:** {', '.join(flags)}",
        "",
        "## Catalog check (MATCH / NO_MATCH_IN_SCOPE / OUT_OF_SCOPE / FAILED)",
        *cat_lines,
        "",
        "## Identity and blending",
        *id_lines,
        "",
        "## Light-curve metrics",
        *lc_lines,
        "",
        "## Photometric consistency",
        *off_lines,
        "",
        f"![light curve]({png.name})",
        "",
    ]
    draft = out_dir / f"VSX_DRAFT_{oid}.md"
    draft.write_text("\n".join(md), encoding="utf-8")

    for line in cat_lines + id_lines + lc_lines + off_lines:
        print(line.encode("ascii", "replace").decode())
    print(f"[OK] {draft} | {png} ({png.stat().st_size / 1e6:.2f} MB)")
    return {"oid": oid, "ra": ra, "dec": dec, "states": states, "flags": flags, "png": png, "draft": draft}


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    self_check() if sys.argv[1] == "--self-check" else main(sys.argv[1])
