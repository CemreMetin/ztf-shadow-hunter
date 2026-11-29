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

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pipeline.catalog import _query_simbad, _query_tns, _query_vsx, vizier_rows  # noqa: E402

SNAD_URL = "https://db.ztf.snad.space/api/v3/data/latest/circle/full/json"
PALOMAR = EarthLocation.from_geodetic(lon=-116.8597 * u.deg, lat=33.3563 * u.deg, height=1712 * u.m)
BANDS = {"zg": ("g", "#2a9d8f"), "zr": ("r", "#c0392b")}
ALERT_FID = {1: "zg", 2: "zr"}
PAIR_TOL_DAYS = 0.005  # an alert and a DR point closer than this come from the same exposure
ID_RADIUS, NEIGHBOR_RADIUS, BLEND_RADIUS, BLEND_DG = 2.0, 10.0, 5.0, 3.0
RUWE_MAX = 1.4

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
    w12 = float(wise["W1mag"]) - float(wise["W2mag"])
    w3_ok = qph[2] in "AB" and ccf == "0000" and ex == "0" and wise["W3mag"]
    w23 = float(wise["W2mag"]) - float(wise["W3mag"]) if w3_ok else None
    txt = f"W1-W2={w12:+.2f}" + (f", W2-W3={w23:+.2f}" if w23 is not None else f", W2-W3 unused (qph={qph}, ccf={ccf}, ex={ex})")
    # Photospheres sit near 0 in both colors; Koenig & Leisawitz 2014 class II disks reach W1-W2>0.25, W2-W3>1
    if w12 >= 0.25 or (w23 is not None and w23 >= 1.0):
        return "YES", txt
    if w23 is not None and w12 < 0.15 and w23 < 0.5:
        return "NO", txt
    return "UNCERTAIN", txt + " (no clean W3: a W1-W2-only null does not rule out a disk)"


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
    clean = {"W1mag": "12.408", "W2mag": "12.031", "W3mag": "11.105", "qph": "AABU", "ccf": "0000", "ex": "0"}
    assert ir_excess_flag(clean)[0] == "YES"
    photo = dict(clean, W2mag="12.40", W3mag="12.30")
    assert ir_excess_flag(photo)[0] == "NO"
    assert ir_excess_flag(dict(photo, ccf="00D0"))[0] == "UNCERTAIN"  # nebular/artefact W3 cannot prove absence
    assert ir_excess_flag(dict(clean, qph="CAAU"))[0] == "UNCERTAIN"
    assert ir_excess_flag(None)[0] == "UNCERTAIN"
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
        rows += [(dr_oid, band, p["mjd"], p["mag"], p["magerr"]) for p in obj["lc"]]
    return pd.DataFrame(rows, columns=["dr_oid", "band", "mjd", "mag", "err"])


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


def catalog_report(ra: float, dec: float, gmag: float) -> Tuple[List[str], List[str]]:
    """(lines, statuses) with MATCH / NO_MATCH_IN_SCOPE / OUT_OF_SCOPE / FAILED per catalog."""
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
    lines, states = [], []
    for name, fn in checks:
        scope = scope_state(name, gmag, dec)
        try:
            hit = fn()
            state = f"MATCH: {hit}" if hit else (scope or "NO_MATCH_IN_SCOPE")
        except Exception as exc:
            state = f"FAILED ({str(exc)[:80]})"
        lines.append(f"- **{name}:** `{state}`")
        states.append(state)
    return lines, states


def identity_report(ra: float, dec: float) -> Tuple[List[str], Dict[str, object]]:
    info: Dict[str, object] = {"flags": []}
    lines = []
    gcols = "Source,RAJ2000,DEJ2000,RA_ICRS,DE_ICRS,Gmag,BP-RP,Plx,e_Plx,RUWE,VarFlag"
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
        if target["RUWE"] and float(target["RUWE"]) > RUWE_MAX:
            info["flags"].append(f"RUWE>{RUWE_MAX} ({target['RUWE']})")
        g0 = float(target["Gmag"])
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

    wcols = "AllWISE,W1mag,e_W1mag,W2mag,e_W2mag,W3mag,e_W3mag,W4mag,qph,ccf,ex,nb"
    wise, err = query(wcols, "II/328/allwise", ra, dec, ID_RADIUS, 1)
    info["wise"] = wise[0] if wise else None
    if err:
        lines.append(f"- **AllWISE:** `FAILED ({err})`")
        info["ir"] = ("UNCERTAIN", "AllWISE query failed")
    else:
        w = info["wise"]
        if w:
            lines.append(f"- **AllWISE {w['AllWISE']}:** W1={w['W1mag']} W2={w['W2mag']} W3={w['W3mag']} W4={w['W4mag']} "
                         f"qph={w['qph']} ccf={w['ccf']} ex={w['ex']} nb={w['nb']}")
        info["ir"] = ir_excess_flag(w)
    lines.append(f"- **IR_EXCESS: {info['ir'][0]}** ({info['ir'][1]}). AllWISE epoch ~2010, ZTF 2018+; "
                 "interstellar reddening shifts W1-W2 only slightly. This is a flag, not a class.")
    return lines, info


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
        stats[f"{band}_p01"], stats[f"{band}_p99"] = float(d["mag"].quantile(0.01)), float(d["mag"].quantile(0.99))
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

def main(oid: str) -> None:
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
        return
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

    j2000 = (f"{float(gaia['RAJ2000']):.6f} {float(gaia['DEJ2000']):+.6f} (Gaia DR3, epoch J2000)" if gaia
             else f"{ra:.6f} {dec:+.6f} (ZTF mean, not Gaia)")
    ids = [f"ZTF alert {oid}"] + (["Gaia DR3 " + gaia["Source"]] if gaia else [])
    ids += [f"2MASS J{info['2mass']['2MASS']}"] if info["2mass"] else []
    ids += [f"WISE {info['wise']['AllWISE']}"] if info["wise"] else []
    flags = info["flags"] + [f"IR_EXCESS={info['ir'][0]}"]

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
        f"- **Range ({band}, observed extremes, ZTF DR catflags=0):** {stats[f'{band}_max']:.2f} - {stats[f'{band}_min']:.2f} "
        f"(1st-99th percentile {stats[f'{band}_p01']:.2f} - {stats[f'{band}_p99']:.2f})",
    ]
    for b in BANDS:
        if b != band and f"{b}_max" in stats:
            md.append(f"- **Range ({b}):** {stats[f'{b}_max']:.2f} - {stats[f'{b}_min']:.2f} "
                      f"(1st-99th percentile {stats[f'{b}_p01']:.2f} - {stats[f'{b}_p99']:.2f})")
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
        "## Photometric consistency",
        *off_lines,
        "",
        f"![light curve]({png.name})",
        "",
    ]
    draft = out_dir / f"VSX_DRAFT_{oid}.md"
    draft.write_text("\n".join(md), encoding="utf-8")

    for line in cat_lines + id_lines + off_lines:
        print(line.encode("ascii", "replace").decode())
    print(f"[OK] {draft} | {png} ({png.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    self_check() if sys.argv[1] == "--self-check" else main(sys.argv[1])
