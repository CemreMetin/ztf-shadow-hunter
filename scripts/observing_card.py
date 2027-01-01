"""One-page card with the coming eclipses of one star that can be observed from one site. Run by hand.

Usage:
    python scripts/observing_card.py <V-number or ZTF_OID> [--site TUG] [--start YYYY-MM-DD] [--days 60]
    python scripts/observing_card.py <star> --lat 36.8 --lon 30.3 --height 2500
    python scripts/observing_card.py --self-check

Ephemerides come from journal/ephemerides.json (published stars) and the private queue.
The card names unpublished stars, so it is only written to the git-ignored journal/observing/.
"""

import argparse
import datetime
import math
import sys

import numpy as np
from astropy import units as u
from astropy.coordinates import AltAz, EarthLocation, SkyCoord, get_sun
from astropy.time import Time

from auto_bundle_vet import QUEUE_DIR, ROOT, SAME_PERIOD, read_json

EPHEMERIDES = ROOT / "journal" / "ephemerides.json"
OUT_DIR = ROOT / "journal" / "observing"
SITES = {"TUG": (36.824, 30.335, 2500), "EGE": (38.398, 27.275, 795), "ANKARA": (39.844, 32.778, 1256)}
GEOCENTRE = EarthLocation.from_geocentric(0, 0, 0, unit=u.m)
TRT = datetime.timedelta(hours=3)
MIN_ALT, MAX_SUN_ALT = 30.0, -12.0
MAX_ROWS = 20
STATES = {"FULL": "TAM", "MID": "ORTA", "NONE": "-"}


def queue_star(oid):
    star = next((s for s in read_json(QUEUE_DIR / "QUEUE_STATUS.json")["queued_stars"] if s["oid"] == oid), None)
    rec = read_json(QUEUE_DIR / "BUNDLE2_ANALYSIS.json")["stars"].get(oid, {})
    if not star or not rec.get("P"):
        return None
    notes = [] if rec["status"] == "READY" else [f"Durumu {rec['status']}: periyot kesinleşmedi."]
    for period in (rec.get("auto", {}).get("dr4") or {}).get("P", []):
        if abs(rec["P"] - period) / rec["P"] > SAME_PERIOD:
            notes.append(f"Gaia DR4 periyodu {period:.5f} gün, bizimkinin {period / rec['P']:.2f} katı: "
                         "bazı tutulmalar olmayabilir ya da farklı derinlikte olabilir.")
    return {"label": oid, "oid": oid, "ra": star["ra"], "dec": star["dec"], "mag": rec["bands"]["zr"]["base"],
            "depth": rec["bands"]["zr"]["depth1"], "P": rec["P"], "P_err": rec.get("P_err_pub") or rec["P_err"],
            "T0": rec["T0"], "T0_err": rec.get("T0_err_pub") or rec["T0_err"], "D_pct": rec["D_pct"], "notes": notes}


def find_star(name):
    published = read_json(EPHEMERIDES) if EPHEMERIDES.exists() else []
    return next((s for s in published if name.upper() == s["label"] or name == s["oid"]), None) or queue_star(name)


def timing_sigma(t0_err, p_err, cycles):
    """Error of a predicted mid-eclipse in days, for a T0 and P with independent errors."""
    return np.hypot(t0_err, np.asarray(cycles) * p_err)


def eclipses(star, start, days):
    """Mid-eclipse times (BJD_TDB) in [start, start + days] and their errors in days."""
    first = math.ceil((start - star["T0"]) / star["P"])
    cycles = np.arange(first, math.floor((start + days - star["T0"]) / star["P"]) + 1)
    return star["T0"] + cycles * star["P"], timing_sigma(star["T0_err"], star["P_err"], cycles)


def bjd_to_utc(bjd, coord):
    bjd = Time(bjd, format="jd", scale="tdb")
    earth = bjd
    for _ in range(2):  # light travel time is defined at the observer's time, so one iteration is enough to < 1 ms
        earth = bjd - Time(earth, location=GEOCENTRE).light_travel_time(coord)
    return earth.utc


def visibility(mid, half_width, coord, site):
    """FULL: the whole interval is observable, MID: only mid-eclipse for certain, NONE: not even that."""
    when = mid + np.linspace(-half_width, half_width, 41) * u.day
    frame = AltAz(obstime=when, location=site)
    alt = coord.transform_to(frame).alt.deg
    good = (alt > MIN_ALT) & (get_sun(when).transform_to(frame).alt.deg < MAX_SUN_ALT)
    return ("FULL" if good.all() else "MID" if good[20] else "NONE"), alt[20]


def card(star, site_name, site, start, days):
    coord = SkyCoord(star["ra"], star["dec"], unit="deg")
    mids, sigmas = eclipses(star, start.tdb.jd, days)
    half = star["P"] * star["D_pct"] / 200 if star["D_pct"] else 0.0
    rows = []
    if len(mids):
        for bjd, sigma, utc in zip(mids, sigmas, bjd_to_utc(mids, coord)):
            state, alt = visibility(utc, half + sigma, coord, site)
            if state != "NONE":
                rows.append((bjd, sigma, utc, state if half else "MID", alt))

    lines = [f"# {star['label']} ({star['oid']}): gözlem kartı", "", "Özel: yayımlanmamış yıldız olabilir, paylaşma.", "",
             f"- Konum (J2000): {coord.to_string('hmsdms', sep=':', precision=2)}",
             f"- Parlaklık r = {star['mag']:.2f}, birincil derinlik {star['depth']:.2f} kadir",
             f"- P = {star['P']:.7f} ± {star['P_err']:.7f} gün, T0 = {star['T0']:.5f} ± {star['T0_err']:.5f} BJD_TDB",
             f"- Tutulma süresi: {48 * half:.1f} saat" if half else "- Tutulma süresi tanımsız (sürekli değişim); yalnız orta an verildi",
             f"- Yer: {site_name} ({site.lat.deg:.3f}, {site.lon.deg:.3f}, {site.height.to_value(u.m):.0f} m)",
             f"- Aralık: {start.strftime('%Y-%m-%d')} UTC'den {days} gün, {len(mids)} tutulma, {len(rows)} tanesi gözlenebilir",
             f"- Koşul: irtifa > {MIN_ALT:.0f}°, Güneş < {MAX_SUN_ALT:.0f}°. Ay ve hava hesaba katılmadı.", ""]
    lines += [f"**Uyarı:** {note}\n" for note in star["notes"]]
    if not rows:
        return "\n".join(lines + ["**Bu aralıkta gözlenebilir tutulma yok.**", ""])
    lines += ["TAM: giriş ve çıkış, hata payıyla birlikte görülür. ORTA: yalnız tutulma ortası görülür.", "",
              "| Gece (TRT) | Giriş | Orta | Çıkış | Orta (UTC) | Orta (BJD_TDB) | ± dk | İrtifa | Hava kütlesi | Görünen |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for bjd, sigma, utc, state, alt in rows[:MAX_ROWS]:
        mid = utc.to_datetime()
        wing = datetime.timedelta(days=half)
        begin, end = ((mid + TRT + x).strftime("%d.%m %H:%M") if half else "-" for x in (-wing, wing))
        lines.append(f"| {(mid + TRT - datetime.timedelta(hours=12)).strftime('%Y-%m-%d')} | {begin} | "
                     f"{(mid + TRT).strftime('%d.%m %H:%M')} | {end} | {mid.strftime('%Y-%m-%d %H:%M')} | {bjd:.4f} | "
                     f"{1440 * sigma:.0f} | {alt:.0f}° | {1 / math.sin(math.radians(alt)):.2f} | {STATES[state]} |")
    if len(rows) > MAX_ROWS:
        lines.append(f"\nİlk {MAX_ROWS} tanesi yazıldı; kalanı için --start ver.")
    return "\n".join(lines + [""])


def self_check():
    # JPL Horizons: Earth from the solar-system barycentre, km, ICRF, TDB epochs
    horizons = {2461440.5: (-1.035233235132875e8, 9.576300611272098e7, 4.152493106733700e7),
                2461500.25: (-1.449754133574817e8, -3.467913550330162e7, -1.502025414378725e7),
                2461600.75: (5.509238565786362e7, -1.306240904977127e8, -5.661252021307046e7)}
    for ra, dec in ((80.0, 20.0), (290.0, 42.0), (10.0, -15.0)):
        coord = SkyCoord(ra, dec, unit="deg")
        for tdb, earth in horizons.items():
            towards = (math.cos(math.radians(dec)) * math.cos(math.radians(ra)),
                       math.cos(math.radians(dec)) * math.sin(math.radians(ra)), math.sin(math.radians(dec)))
            light = sum(a * b for a, b in zip(earth, towards)) / 299792.458
            utc = bjd_to_utc(tdb + light / 86400, coord)
            # TDB - UTC = 32.184 s + 37 leap seconds, the periodic term stays below 2 ms
            expected = Time(tdb, format="jd", scale="utc") - 69.184 * u.s
            assert abs((utc - expected).to_value(u.s)) < 1, (ra, tdb, (utc - expected).to_value(u.s))

    star = {"label": "TEST", "oid": "TEST", "ra": 80.0, "dec": 20.0, "mag": 15.0, "depth": 0.5, "P": 2.0, "P_err": 1e-5,
            "T0": 2459000.4, "T0_err": 0.003, "D_pct": 5.0, "notes": ["periyot şüpheli"]}
    mids, sigmas = eclipses(star, 2459999.5, 10)
    assert np.allclose(mids, 2460000.4 + 2 * np.arange(5)), mids
    assert abs(sigmas[0] - math.hypot(0.003, 500 * 1e-5)) < 1e-12
    site = EarthLocation.from_geodetic(30.335, 36.824, 2500)
    january = Time("2027-01-04")
    text = card(star, "TUG", site, january, 60)
    assert "| TAM |" in text and "periyot şüpheli" in text
    assert "| TAM |" not in card(dict(star, D_pct=None), "TUG", site, january, 60)
    assert "gözlenebilir tutulma yok" in card(dict(star, dec=-70.0), "TUG", site, january, 60)
    assert "gözlenebilir tutulma yok" in card(star, "TUG", site, Time("2027-06-01"), 20)  # behind the Sun
    wide = visibility(Time("2027-01-10 20:30"), 0.05, SkyCoord(80, 20, unit="deg"), site)
    assert wide[0] == "FULL" and visibility(Time("2027-01-10 20:30"), 0.4, SkyCoord(80, 20, unit="deg"), site)[0] == "MID"
    print("observing_card self-check OK")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("star", nargs="?")
    ap.add_argument("--site", type=str.upper, choices=SITES, default="TUG")
    ap.add_argument("--lat", type=float)
    ap.add_argument("--lon", type=float)
    ap.add_argument("--height", type=float, default=0.0)
    ap.add_argument("--start", help="UTC date, default today")
    ap.add_argument("--days", type=int, default=60)
    ap.add_argument("--self-check", action="store_true")
    args = ap.parse_args()
    if args.self_check:
        return self_check()
    if not args.star or (args.lat is None) != (args.lon is None):
        ap.error("bir yıldız ver; --lat ve --lon birlikte yazılır")
    star = find_star(args.star)
    if star is None:
        sys.exit(f"{args.star}: periyodu olan bir kayıt yok, kart üretilmedi.")
    name, (lat, lon, height) = args.site, SITES[args.site]
    if args.lat is not None:
        name, lat, lon, height = "Özel konum", args.lat, args.lon, args.height
    start = Time(args.start) if args.start else Time(Time.now().strftime("%Y-%m-%d"))
    text = card(star, name, EarthLocation.from_geodetic(lon, lat, height), start, args.days)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / f"{star['label']}_{name.replace(' ', '_')}_{start.strftime('%Y%m%d')}.md"
    path.write_text(text, encoding="utf-8")
    print(text)
    print(path)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
