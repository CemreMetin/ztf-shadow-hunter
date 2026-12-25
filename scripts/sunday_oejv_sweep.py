"""Reusable Sunday OEJV 16-Star Queue Sweeper.

Scans journal/oejv_queue/pending_candidates/batch_*.npz for unvetted candidates not yet in
journal/oejv_queue/QUEUE_STATUS.json, filters via Gaia DR3 (G <= 19.2,
RUWE < 1.25, IPD = 0, |C*| < 3 sigma, isolated), 9 variable catalogs
(VSX, Chen+2020, GaiaVar, GaiaEB, ATLAS, ASAS-SN, TESS T10K, SIMBAD, TNS within 10"),
and SNAD ZTF DR24 (catflags=0, n_r >= 150, amp >= 0.55 mag).

Usage:
    python scripts/sunday_oejv_sweep.py [--max-check 60]
    python scripts/sunday_oejv_sweep.py --self-check
"""

import argparse
import datetime
import glob
import json
import sys
import time
from pathlib import Path
import numpy as np
import requests
from astropy import units as u
from astropy.coordinates import EarthLocation, SkyCoord
from astropy.time import Time

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import pipeline.catalog  # noqa: E402
from pipeline.catalog import _query_simbad, _query_tns, vizier_rows  # noqa: E402

# IDIA takes over when CDS answers 404/5xx. Harvard is left out: it can return a valid but empty table,
# which would read as "unknown star".
pipeline.catalog.VIZIER_URLS = (
    "https://vizier.cds.unistra.fr/viz-bin/asu-tsv",
    "https://vizier.idia.ac.za/viz-bin/asu-tsv",
)
RR_LYR = (291.36630, 42.78436)  # positive control: VSX must know this star

QUEUE_DIR = ROOT / "journal" / "oejv_queue"
QUEUE_FILE = QUEUE_DIR / "QUEUE_STATUS.json"
PALOMAR = EarthLocation.from_geodetic(lon=-116.8597 * u.deg, lat=33.3563 * u.deg, height=1712 * u.m)

VIZIER_CATS = [
    ("VSX", "B/vsx/vsx"),
    ("Chen2020", "J/ApJS/249/18/table2"),
    ("GaiaVarClass", "I/358/vclassre"),
    ("GaiaVarSum", "I/358/varisum"),
    ("GaiaEB", "I/358/veb"),
    ("ATLAS", "J/AJ/156/241/table4"),
    ("ASAS-SN", "II/366/catv2021"),
    ("TESS_T10K", "J/ApJS/279/50/table2"),
]

DEFER_DAYS = 60  # about one ZTF data release


def deferred_oids(state, today):
    """Stars whose fading the data release did not show yet; they are screened again after DEFER_DAYS."""
    return {oid for oid, day in state.get("deferred_dr_oids", {}).items()
            if (today - datetime.date.fromisoformat(day)).days < DEFER_DAYS}


def defer(state, oid, today):
    state.setdefault("deferred_dr_oids", {})[oid] = today.isoformat()


def known_gaia_ids(state):
    """Gaia sources already published or queued: ZTF can list one star under two object names."""
    return {str(i) for i in state["paper1_gaia_ids"]} | {s["gaia_source_id"] for s in state["queued_stars"]}


def c_star_sigma(gmag, bprp, c_raw):
    if gmag is None or bprp is None or c_raw is None:
        return None, None, False
    x = float(bprp)
    if x < 0.5:
        f = 1.154360 + 0.033772 * x + 0.032277 * x ** 2
    elif x < 4.0:
        f = 1.162004 + 0.011464 * x + 0.049255 * x ** 2 - 0.005879 * x ** 3
    else:
        f = 1.057572 + 0.140537 * x
    c_star = float(c_raw) - f
    sigma = 0.0059898 + 8.817481e-12 * float(gmag) ** 7.618399
    return c_star, sigma, abs(c_star) > 3.0 * sigma


def check_gaia(ra, dec):
    q = f"""
    SELECT TOP 5 g.source_id, g.ra, g.dec, g.phot_g_mean_mag, g.bp_rp, g.ruwe,
           g.ipd_frac_multi_peak, g.phot_bp_rp_excess_factor, g.parallax, g.parallax_error,
           g.pmra, g.pmra_error, g.pmdec, g.pmdec_error,
           DISTANCE(POINT('ICRS', g.ra, g.dec), POINT('ICRS', {ra}, {dec}))*3600.0 AS sep
    FROM gaiadr3.gaia_source AS g
    WHERE 1=CONTAINS(POINT('ICRS', g.ra, g.dec), CIRCLE('ICRS', {ra}, {dec}, {10.0/3600.0}))
    ORDER BY sep ASC
    """
    for wait in (3, 8, 20, None):
        resp = requests.get(
            "https://gea.esac.esa.int/tap-server/tap/sync",
            params={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "json", "QUERY": q},
            timeout=25,
        )
        if wait is None or resp.status_code not in (429, 500, 502, 503, 504):
            break
        time.sleep(wait)
    resp.raise_for_status()
    rows = resp.json().get("data", [])
    if not rows:
        return None
    cols = [m["name"] for m in resp.json()["metadata"]]
    recs = [dict(zip(cols, r)) for r in rows]
    p = recs[0]
    if p["sep"] > 2.0:
        return None
    nbs = recs[1:]
    p["n_nb10"] = len(nbs)
    p["min_nb"] = nbs[0]["sep"] if nbs else 99.9
    p["min_nb_G"] = nbs[0]["phot_g_mean_mag"] if nbs else None
    cs, _, bad_c = c_star_sigma(p["phot_g_mean_mag"], p["bp_rp"], p["phot_bp_rp_excess_factor"])
    p["cstar"] = cs
    p["bad_c"] = bad_c
    return p


def check_catalogs(ra, dec, radius_arcsec=10.0):
    """Return (match_str_or_None, simbad_checked). Raises on VizieR/TNS failure; defers SIMBAD if globally down."""
    for name, cat in VIZIER_CATS:
        rows = vizier_rows(cat, ra, dec, radius_arcsec, "_r", max_rows=1)
        if rows:
            return f"{name}({rows[0][0]}\")", True
    tns = _query_tns(ra, dec)
    if tns:
        return f"TNS:{tns}", True
    try:
        sim = _query_simbad(ra, dec, radius_arcsec=radius_arcsec)
        if sim:
            return sim, True
        return None, True
    except RuntimeError:
        return None, False  # SIMBAD outage: allow SNAD DR24 pre-screening; auto_bundle_vet still requires SIMBAD for READY


def fetch_snad_dr(ra, dec):
    resp = requests.get(
        "https://db.ztf.snad.space/api/v3/data/dr24/circle/full/json",
        params={"ra": ra, "dec": dec, "radius_arcsec": 2.0},
        timeout=45,
    )
    resp.raise_for_status()
    js = resp.json()
    sc = SkyCoord(ra * u.deg, dec * u.deg)
    rows = []
    for _, obj in js.items():
        band = obj["meta"]["filter"]
        if band not in ("zg", "zr"):
            continue
        fid = int(obj["meta"].get("fieldid", 0))
        lc = obj["lc"]
        mjds = np.array([p["mjd"] for p in lc], dtype=float)
        t = Time(mjds, format="mjd", scale="utc", location=PALOMAR)
        bjds = (t.tdb + t.light_travel_time(sc, kind="barycentric")).jd
        for bjd, pt in zip(bjds, lc):
            rows.append((float(bjd), float(pt["mag"]), float(pt["magerr"]), band, fid))
    rows.sort(key=lambda x: x[0])
    return rows


def self_check():
    assert c_star_sigma(18.0, 1.0, 1.2)[2] is False and c_star_sigma(18.0, 1.0, 2.0)[2] is True
    assert c_star_sigma(None, 1.0, 1.2) == (None, None, False)
    state, day = {}, datetime.date(2026, 12, 16)
    defer(state, "X", day)
    assert deferred_oids(state, day) == {"X"} and not deferred_oids(state, day + datetime.timedelta(days=DEFER_DAYS))
    state = {"paper1_gaia_ids": ["11"], "queued_stars": [{"oid": "A", "gaia_source_id": "22"}]}
    assert known_gaia_ids(state) == {"11", "22"}
    try:
        known_gaia_ids({"queued_stars": []})
        raise AssertionError("a missing Paper I list must stop the sweep, not switch the check off")
    except KeyError:
        pass
    real_get, real_sleep = requests.get, time.sleep
    codes, waits = [], []

    def fake_get(*_a, **_k):
        resp = requests.Response()
        resp.status_code = codes.pop(0)
        resp._content = b'{"data": [], "metadata": []}'
        return resp

    requests.get, time.sleep = fake_get, waits.append
    try:
        codes[:] = [503, 429, 200]
        assert check_gaia(1.0, 2.0) is None and waits == [3, 8]
        codes[:] = [503] * 4
        try:
            check_gaia(1.0, 2.0)
            raise AssertionError("a lasting 503 must raise, never reject the star")
        except requests.HTTPError:
            pass
    finally:
        requests.get, time.sleep = real_get, real_sleep
    # check_catalogs: SIMBAD outage must defer (simbad_ok=False), never skip VizieR/TNS
    real_v, real_t, real_s = vizier_rows, _query_tns, _query_simbad
    globals()["vizier_rows"] = lambda *_a, **_k: []
    globals()["_query_tns"] = lambda *_a, **_k: None
    globals()["_query_simbad"] = lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError("SIMBAD down"))
    try:
        assert check_catalogs(1.0, 2.0) == (None, False)
    finally:
        globals()["vizier_rows"], globals()["_query_tns"], globals()["_query_simbad"] = real_v, real_t, real_s
    print("sunday_oejv_sweep self-check OK")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-check", type=int, default=60)
    ap.add_argument("--self-check", action="store_true")
    args = ap.parse_args()
    if args.self_check:
        return self_check()
    if not vizier_rows("B/vsx/vsx", *RR_LYR, 10.0, "_r", max_rows=1):
        sys.exit("VizieR positive control failed (RR Lyr not found); nothing screened.")

    QUEUE_DIR.mkdir(parents=True, exist_ok=True)
    state = json.loads(QUEUE_FILE.read_text(encoding="utf-8"))
    state.setdefault("year_goal", 365)
    state.setdefault("submitted_total", 16)  # V1-V16
    state.setdefault("bundle_alerted", False)
    today = datetime.datetime.now(datetime.timezone.utc).date()
    skip = (
        set(state.get("already_submitted_or_packaged", []))
        | set(state.get("checked_rejected_oids", []))
        | {s["oid"] for s in state.get("queued_stars", [])}
        | deferred_oids(state, today)
    )

    files = sorted(glob.glob(str(QUEUE_DIR / "pending_candidates" / "batch_*.npz")), reverse=True)
    cands = []
    seen_local = set(skip)
    for f in files:
        d = np.load(f, allow_pickle=True)
        if "oids" not in d or "ra" not in d or "dec" not in d:
            continue
        oids, ras, decs = d["oids"], d["ra"], d["dec"]
        cstats = d["catalog_status"] if "catalog_status" in d else [""] * len(oids)
        feats = d["features"] if "features" in d else None
        for i in range(len(oids)):
            oid = str(oids[i])
            if not oid or oid in seen_local:
                continue
            cstat = str(cstats[i])
            if "SIMBAD:" in cstat or "VSX:" in cstat or "TNS:" in cstat:
                continue
            seen_local.add(oid)
            dip = float(feats[i][0]) if feats is not None and len(feats[i]) > 0 else 0.0
            cands.append({"oid": oid, "ra": float(ras[i]), "dec": float(decs[i]), "src": Path(f).name, "dip": dip})

    cands.sort(key=lambda x: (x["src"], x["dip"]), reverse=True)
    print(f"Unvetted candidates to screen: {len(cands)} (checking up to {args.max_check})", flush=True)

    new_hits = []
    checked = 0
    for c in cands[: args.max_check]:
        checked += 1
        oid = c["oid"]
        print(f"[{checked}/{min(len(cands), args.max_check)}] {oid} ({c['src']}, dip={c['dip']:.2f})...", end=" ", flush=True)
        try:
            g = check_gaia(c["ra"], c["dec"])
        except Exception as exc:
            print(f"gaia_err({exc})", flush=True)
            continue
        if not g:
            print("no_gaia", flush=True)
            state["checked_rejected_oids"].append(oid)
            continue
        if str(g["source_id"]) in known_gaia_ids(state):
            print(f"duplicate(Gaia DR3 {g['source_id']})", flush=True)
            state["checked_rejected_oids"].append(oid)
            continue
        G = g.get("phot_g_mean_mag")
        ruwe = g.get("ruwe")
        ipd = g.get("ipd_frac_multi_peak")
        if G is None or G > 19.2:
            print(f"faint(G={G})", flush=True)
            state["checked_rejected_oids"].append(oid)
            continue
        if (ruwe is not None and ruwe >= 1.25) or (ipd is not None and ipd > 0) or g.get("bad_c"):
            print("gaia_quality_reject", flush=True)
            state["checked_rejected_oids"].append(oid)
            continue
        if g["min_nb"] < 3.0 or (g["min_nb"] < 5.0 and g["min_nb_G"] is not None and (g["min_nb_G"] - G) < 1.5):
            print(f"blend(nb={g['min_nb']:.1f}\")", flush=True)
            state["checked_rejected_oids"].append(oid)
            continue
        try:
            hit, simbad_ok = check_catalogs(g["ra"], g["dec"], 10.0)
        except Exception as exc:
            print(f"cat_err({exc})", flush=True)
            continue
        if hit:
            print(f"known({hit})", flush=True)
            state["checked_rejected_oids"].append(oid)
            continue
        try:
            rows = fetch_snad_dr(g["ra"], g["dec"])
        except Exception as exc:
            print(f"snad_err({exc})", flush=True)
            continue
        rmags = np.array([r[1] for r in rows if r[3] == "zr"])
        gmags = np.array([r[1] for r in rows if r[3] == "zg"])
        if len(rmags) < 150:
            print(f"few_r({len(rmags)})", flush=True)
            defer(state, oid, today)
            continue
        r_amp = float(rmags.max() - rmags.min())
        r_med = float(np.median(rmags))
        r_mad = float(np.median(np.abs(rmags - r_med)))
        deep_pts = int(np.sum(rmags > r_med + max(0.35, 5.0 * r_mad)))
        if r_amp < 0.55 or deep_pts < 5:
            print(f"low_var(amp={r_amp:.2f}, deep={deep_pts})", flush=True)
            defer(state, oid, today)
            continue

        sc = SkyCoord(g["ra"] * u.deg, g["dec"] * u.deg)
        const = sc.get_constellation(short_name=True)
        hms = sc.ra.to_string(unit=u.hourangle, sep="", precision=2, pad=True)
        dms = sc.dec.to_string(unit=u.deg, sep="", precision=1, pad=True, alwayssign=True)
        jname = f"ZTF J{hms}{dms}"

        # Save raw ASCII light curve into queue folder
        lc_dir = QUEUE_DIR / "data"
        lc_dir.mkdir(parents=True, exist_ok=True)
        lc_path = lc_dir / f"{oid}_ZTF_DR23.txt"
        with lc_path.open("w", encoding="utf-8") as f:
            f.write("# BJD_TDB mag magerr band fieldid\n")
            for bjd, mag, err, band, fid in rows:
                f.write(f"{bjd:.6f} {mag:.4f} {err:.4f} {band} {fid}\n")

        rec = {
            "oid": oid,
            "jname": jname,
            "const": const,
            "src_batch": c["src"],
            "discovered_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d"),
            "ra": g["ra"],
            "dec": g["dec"],
            "gaia_source_id": str(g["source_id"]),
            "G": round(float(G), 3),
            "bp_rp": round(float(g["bp_rp"]), 3) if g["bp_rp"] is not None else None,
            "ruwe": round(float(ruwe), 3) if ruwe is not None else None,
            "cstar": round(float(g["cstar"]), 4) if g["cstar"] is not None else None,
            "n_nb10": g["n_nb10"],
            "min_nb_arcsec": round(float(g["min_nb"]), 2),
            "n_r": int(len(rmags)),
            "n_g": int(len(gmags)),
            "r_med": round(r_med, 3),
            "r_amp": round(r_amp, 3),
            "deep_pts": deep_pts,
            "lc_file": str(lc_path.relative_to(ROOT)),
            "simbad_pending": not simbad_ok,
        }
        state["queued_stars"].append(rec)
        new_hits.append(rec)
        tag = " (SIMBAD_PENDING)" if not simbad_ok else ""
        print(f"NEW CLEAN STAR{tag}! ->", jname, f"({const}, G={rec['G']}, r_amp={r_amp:.2f}, deep={deep_pts})", flush=True)

    state["last_sweep_utc"] = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    QUEUE_FILE.write_text(json.dumps(state, indent=2), encoding="utf-8")
    qlen = len(state["queued_stars"])
    target = state.get("target_per_paper", 16)
    print(f"\n=== SUNDAY SWEEP SUMMARY ===", flush=True)
    print(f"Checked: {checked} | New clean stars: {len(new_hits)} | Queue progress: {qlen} / {target}", flush=True)
    if qlen >= target:
        print("READY_FOR_OEJV_SUBMISSION=YES", flush=True)


if __name__ == "__main__":
    main()
