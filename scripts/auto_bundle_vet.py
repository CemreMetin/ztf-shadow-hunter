"""Vet every queued star that has no analysis yet and announce the new READY ones on Telegram.

The measurements and thresholds are those of journal/oejv_queue (a private repo in CI, so no star is named here).
What this script adds, and what makes these verdicts automatic rather than blind:
  period   : if the blind period shows no secondary (< 5 sigma) and the fit at 2P has two r depths
             differing by >= 5 sigma, the period is 2P.
  periodic : all four bundle2_report criteria and every novelty catalog empty -> READY;
             a clean fold on >= 5 eclipse nights that fails anything else -> HOLD;
             otherwise the star goes through the bundle2_aperiodic rule (READY / HOLD / REJECT).
  quiet    : that rule may not give READY or REJECT to a star whose primary-field r robust scatter is below
             0.06 mag: it is steady between fadings, so it is probably an eclipser seen on too few nights (HOLD).
             The threshold was chosen after seeing the data (clean eclipsers <= 0.053, the two aperiodic
             stars 0.085 and 0.107 mag); a thinned deep EA was rejected without it.
  class    : no confirmed secondary -> E; r-band a2 >= 0.02 mag at >= 5 sigma -> EB; else EA.
There is no TESS test here, so a P / 2P ambiguity stays HOLD.
A failed catalog query records nothing (the star is retried next run); a star that cannot be analysed
is recorded as PENDING with the reason and retried on later runs. Neither is ever a reject.

Usage:
    python scripts/auto_bundle_vet.py [--dry-run] [--max-stars 4]
    python scripts/auto_bundle_vet.py --star OID    (vet a star again that already has a verdict, e.g. an old HOLD)
    python scripts/auto_bundle_vet.py --self-check

--dry-run works on a temporary copy of the queue folder and prints the messages instead of sending them.
Env: TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID
"""

import argparse
import contextlib
import datetime
import html
import json
import os
import shutil
import sys
import tempfile
import time
import traceback
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
QUEUE_DIR = ROOT / "journal" / "oejv_queue"
NOVELTY = ("VSX", "SIMBAD", "TNS", "Gaia_vclass", "Gaia_veb", "vanRoestel2026", "RebassaMansergas2025")
REQUIRED = ("Gaia_cone20", "Gaia_qso", "AllWISE", *NOVELTY)
QUIET_MAG = 0.06
DR4_TAP = "https://gea.esac.esa.int/tap-server/tap/sync"
RR_LYR_DR3 = 2125982599343482624  # positive control: Gaia DR4 must list RR Lyr as variable
NSS_EB_DR3 = 39378978886362368  # positive control: Gaia DR4 must list an orbit (EclipsingBinary, P = 0.46448 d) for it
SAME_PERIOD = 0.01  # |P_ZTF - P_DR4| / P_ZTF up to this is the period DR4 already has
HEADLINE = {"NEW": "✨ Yeni yıldız bulundu!", "NO_EB_SOLUTION": "🔧 DR4'te EB çözümü yok!",
            "DR4_CORRECTION": "🔧 DR4 Düzeltmesi bulundu!"}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_state(qdir, state):
    (qdir / "QUEUE_STATUS.json").write_text(json.dumps(state, indent=2), encoding="utf-8")


def write_data(qdir, data):
    from bundle2_common import dump_json  # lives next to the data; load_modules() has put it on the path
    dump_json(qdir / "BUNDLE2_ANALYSIS.json", data)


def utc_now():
    return datetime.datetime.now(datetime.timezone.utc)


# ---------- pure logic ----------

def periodic_status(passed, catalog):
    """READY / HOLD for an eclipsing fold, None when the star belongs to the aperiodic rule."""
    if all(passed):
        return "READY" if all(catalog[k] == "NO_MATCH_IN_SCOPE" for k in NOVELTY) else "HOLD"
    return "HOLD" if passed[0] and passed[3] else None


def fallback_status(status, scatter):
    """A steady star with rare fadings is never decided by the aperiodic rule."""
    return "HOLD" if scatter < QUIET_MAG else status


def auto_class(rec):
    if rec["secondary_combined"]["sigma"] < 5 and rec.get("tess", {}).get("verdict") != "READY_P":
        return "E"
    r = rec["bands"]["zr"]
    return "EB" if r["a2"] >= 0.02 and r["a2"] >= 5 * r["a2_err"] else "EA"


def records(data):
    return {**data["stars"], **data.get("aperiodic", {})}


CLASS_TR = {"EA": "Örten çift", "EB": "Yakın çift", "E": "Örten sistem", "VAR": "Sönükleşen yıldız", "YSO": "Genç yıldız"}


def class_tr(rec):
    return CLASS_TR.get(rec.get("class") or rec.get("type"), "Değişen yıldız")


def tr_num(value, digits):
    return f"{value:.{digits}f}".replace(".", ",")


def period_tr(rec):
    return "düzensiz" if "fading_nights" in rec else f"{tr_num(rec['P'], 4)} gün"


def progress_bar(done, target):
    filled = min(10 * done // target, 10)  # rounds down: a full bar only when the package is full
    return "[" + "█" * filled + "░" * (10 - filled) + "]"


def package_number(state, data):
    return state.get("active_bundle_number", data.get("bundle"))


def package_progress(data):
    ready = data.get("ready_count", 0)
    return f"{ready} / {data['target']}  {progress_bar(ready, data['target'])}"


def year_progress(state, data):
    return f"{state.get('submitted_total', 16) + data.get('ready_count', 0)} / {state.get('year_goal', 365)}"


def dr4_verdict(rec, dr4, excluded):
    """Telegram gate on Gaia DR4. excluded(P) applies criterion 1 at another period; DR4_KNOWN is never announced."""
    if "fading_nights" in rec:  # no period to correct; an orbit does not explain aperiodic fading
        return "DR4_KNOWN" if dr4["variable"] else "NEW"
    nss = [orbit["P"] for orbit in dr4["nss"]]
    if nss and not dr4["P"]:  # DR4 has an orbit for this binary, only not from the eclipsing-binary pipeline
        return "DR4_KNOWN"
    if not dr4["variable"]:
        return "NEW"
    if not dr4["P"]:
        return "NO_EB_SOLUTION"
    if all(p and abs(rec["P"] - p) / rec["P"] > SAME_PERIOD and excluded(p) for p in [*dr4["P"], *nss]):
        return "DR4_CORRECTION"
    return "DR4_KNOWN"


def dr4_line(dr4):
    if dr4["verdict"] == "NEW":
        return "• Ön onay: Gaia DR4 değişken listesinde yok"
    if dr4["verdict"] == "NO_EB_SOLUTION":
        return "• Ön onay: Gaia DR4 değişken diyor, örten çift çözümü yok"
    return "• Ön onay: Gaia DR4 P = " + ", ".join(f"{tr_num(p, 4)} gün" for p in dr4["P"]) + "; ZTF bu periyodu dışlıyor"


def star_message(state, data, star, rec):
    """Photo caption, Telegram HTML."""
    oid, ra, dec = star["oid"], star["ra"], star["dec"]
    if "fading_nights" in rec:
        bright, faint = rec["r"]["min"], rec["r"]["max"]
        trust = f"{rec['fading_nights']['g_confirmed']} gecede sönükleşme doğrulandı"
    else:
        zr = rec["bands"]["zr"]
        bright, faint = zr["max_mag_model"], zr["min_mag_model"]
        second = rec["secondary_combined"]["sigma"]
        if second >= 5:
            trust = f"İkincil tutulma net ({tr_num(second, 1)}σ)"
        else:
            trust = f"Ana tutulma net ({tr_num(zr['depth1'] / zr['depth1_err'], 1)}σ)"
    alerce = f"https://alerce.online/object/{oid}"
    vsx = f"https://vsx.aavso.org/index.php?view=results.get&coords={ra:.5f}+{dec:+.5f}&format=d&size=10"
    dr4 = rec["auto"]["dr4"]
    return "\n".join([
        f"<b>{HEADLINE[dr4['verdict']]}</b>",
        f"<code>{html.escape(oid)}</code> · <b>{html.escape(star['const'])}</b>",
        "",
        f"<blockquote>• <b>Tür:</b> {html.escape(class_tr(rec))}\n"
        f"• <b>Dönem:</b> <code>{html.escape(period_tr(rec))}</code> · <b>Parlaklık:</b> <code>{tr_num(bright, 2)}–{tr_num(faint, 2)} mag</code>\n"
        f"• <b>Güvenirlik:</b> {html.escape(trust)}\n"
        f"{html.escape(dr4_line(dr4))}</blockquote>",
        "",
        f"📦 <b>{package_number(state, data)}. Makale Paketi:</b> <code>{package_progress(data)}</code>",
        f"🎯 <b>365 Yıldız Hedefi:</b> <code>{year_progress(state, data)}</code>",
        "",
        f'🔗 <a href="{html.escape(alerce)}">ALeRCE</a>  ·  <a href="{html.escape(vsx)}">AAVSO VSX</a>'])


def package_full_message(state, data):
    ready, target = data.get("ready_count", 0), data["target"]
    return "\n".join([
        f"🚀 <b>ZTF · {package_number(state, data)}. MAKALE PAKETİ DOLDU!</b> (<code>{ready} / {target}</code>)", "",
        f"<blockquote>{ready} temiz yıldız analizi tamamlandı. Müsait olduğunda makaleyi derleyebiliriz.</blockquote>",
        f"🎯 <b>365 Yıldız Hedefi:</b> <code>{year_progress(state, data)}</code>"])


def send_telegram(text, photo=None):
    """True when sent. False without credentials; raises when Telegram refuses."""
    token, chat_id = os.environ.get("TELEGRAM_BOT_TOKEN"), os.environ.get("TELEGRAM_CHAT_ID")
    if not (token and chat_id):
        print("[WARN] TELEGRAM_BOT_TOKEN/TELEGRAM_CHAT_ID tanimli degil; mesaj gonderilmedi.")
        return False
    base = f"https://api.telegram.org/bot{token}/"
    if photo:
        with open(photo, "rb") as fh:
            resp = requests.post(base + "sendPhoto", data={"chat_id": chat_id, "caption": text, "parse_mode": "HTML"},
                                 files={"photo": fh}, timeout=60)
    else:
        resp = requests.post(base + "sendMessage",
                             data={"chat_id": chat_id, "text": text[:4096], "parse_mode": "HTML",
                                   "disable_web_page_preview": "true"},
                             timeout=60)
    if not resp.ok:
        raise RuntimeError(f"Telegram {resp.status_code}: {resp.text[:300]}")
    return True


# ---------- analysis ----------

def load_modules(qdir):
    """Import the analysis scripts that live next to the data."""
    sys.path[:0] = [str(qdir), str(ROOT), str(ROOT / "scripts")]
    import bundle2_analysis as analysis
    import bundle2_aperiodic as aperiodic
    import bundle2_catalogs as catalogs
    import bundle2_report as report
    import pipeline.catalog
    import sunday_oejv_sweep  # noqa: F401
    # the catalog script picks its own mirrors at import; use the sweep's (CDS, then IDIA)
    pipeline.catalog.VIZIER_URLS = (
        "https://vizier.cds.unistra.fr/viz-bin/asu-tsv", "https://vizier.idia.ac.za/viz-bin/asu-tsv")
    return analysis, aperiodic, catalogs, report


def positive_control():
    """A dead mirror must not read as "unknown star": VSX has to know RR Lyr."""
    from sunday_oejv_sweep import RR_LYR
    from pipeline.catalog import vizier_rows
    try:
        return bool(vizier_rows("B/vsx/vsx", *RR_LYR, 10.0, "_r", max_rows=1))
    except RuntimeError:
        return False


def dr4_tap(adql):
    """Rows of a Gaia archive query; raises on any failure, so an error never reads as "not in DR4"."""
    for wait in (3, 8, 20, None):  # the archive answers 503 when its queue is full
        resp = requests.post(DR4_TAP, data={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "json", "QUERY": adql},
                             timeout=120)
        if wait is None or resp.status_code not in (429, 500, 502, 503, 504):
            break
        time.sleep(wait)
    resp.raise_for_status()
    js = resp.json()
    cols = [c["name"] for c in js["metadata"]]
    return [dict(zip(cols, row)) for row in js["data"]]


def dr4_lookup(dr3_source_id):
    """The DR4 counterpart of a DR3 source: {"dr4_ids", "variable", "P" (eclipsing-binary periods), "nss" (orbits)}."""
    # a single query joining the tables times out on the archive (HTTP 408, 2026-12-18), hence one per table
    ids = [r["source_id"] for r in dr4_tap("SELECT source_id FROM gaiadr4.dr3_neighbourhood "
                                           f"WHERE dr3_source_id = {int(dr3_source_id)} AND probable_match = 'true'")]
    if not ids:
        raise ValueError("DR4 karsiligi yok")  # every DR3 source has one: an empty answer is a failure
    id_list = ", ".join(map(str, ids))
    rows = dr4_tap("SELECT s.source_id, e.frequency FROM gaiadr4.vari_summary AS s LEFT JOIN gaiadr4.vari_eclipsing_binary "
                   f"AS e ON e.source_id = s.source_id WHERE s.source_id IN ({id_list})")
    orbits = dr4_tap(f"SELECT solution_type, period FROM gaiadr4.nss_two_body_orbit WHERE source_id IN ({id_list})")
    return {"dr4_ids": ids, "variable": bool(rows), "P": [1 / r["frequency"] for r in rows if r["frequency"]],
            "nss": [{"type": r["solution_type"], "P": r["period"]} for r in orbits]}


def dr4_alive():
    """A dead or changed archive must not read as "not in DR4": it has to know RR Lyr and a published binary orbit."""
    try:
        return dr4_lookup(RR_LYR_DR3)["variable"] and bool(dr4_lookup(NSS_EB_DR3)["nss"])
    except (requests.RequestException, ValueError, KeyError):
        return False


def period_excluded(mods, oid, rec, P):
    """Criterion 1 at another period: at least 25 % of the eclipse-core points are bright there."""
    analysis = mods[0]
    d = analysis.load(oid)
    m = analysis.field_offsets(d, analysis.deep_mask(d))[0]
    depth = {b: v["depth1"] for b, v in rec["bands"].items()}
    rows = analysis.alias_table(d, m, analysis.normalised(d, m), P, rec["D_pct"] / 100, depth)
    row = next((r for r in rows if r["name"] == "P"), None)  # None: P outside the searched 0.08-60 d range
    return row is not None and row["bright_in_core"] >= 0.25 * row["core_points"]


def fetch_catalogs(qdir, catalogs, oid):
    """Query and cache the catalogs; None if any required one failed and has no earlier successful answer either."""
    path = qdir / "BUNDLE2_CATALOGS.json"
    earlier = read_json(path).get(oid, {})
    argv, sys.argv = sys.argv, ["bundle2_catalogs", oid]
    try:
        catalogs.main()
    finally:
        sys.argv = argv
    stored = read_json(path)
    cats = stored[oid]
    for key, old in earlier.items():  # a server that is down today must not erase what it answered before
        if isinstance(old, dict) and old["status"] == "OK" and cats.get(key, {}).get("status") != "OK":
            cats[key] = {"answered_utc": earlier["queried_utc"], **old}
            print(f"[WARN] {key} bugun cevap vermedi; {cats[key]['answered_utc']} tarihli cevabi kullanildi")
    path.write_text(json.dumps(stored, indent=1), encoding="utf-8")
    failed = [k for k in (*REQUIRED, "neighbour_ZTF") if k in cats and cats[k]["status"] != "OK"]
    if failed:
        print(f"[WARN] katalog sorgusu basarisiz ({', '.join(failed)}); sonraki kosuda tekrar denenecek")
        return None
    return cats


def fit_eclipses(analysis, report, oid):
    analysis.PERIOD_FACTOR.pop(oid, None)
    rec = analysis.analyse(oid)
    if rec["secondary_combined"]["sigma"] < 5:
        analysis.PERIOD_FACTOR[oid] = 2
        doubled = analysis.analyse(oid)
        diff, err = doubled["depth_difference"]["zr"]
        if abs(diff) >= 5 * err:
            rec = doubled
    return rec


def vet_star(mods, star, cats):
    """('stars' | 'aperiodic', record) for one star."""
    import numpy as np
    analysis, aperiodic, _, report = mods
    oid = star["oid"]
    catalog = report.catalog_summary(cats)
    # a crash here must reach process() and leave the star PENDING: the aperiodic rule would misjudge an eclipser
    rec = fit_eclipses(analysis, report, oid)
    status = periodic_status(report.check_criteria(rec, catalog), catalog)
    if status:
        if len(rec["o_minus_c_min"]) < 3:
            raise ValueError("tutulma 3 mevsimden azinda olculebiliyor")
        rec["auto"] = {"status": status, "class": auto_class(rec)}
        return "stars", rec
    rec = aperiodic.measure(oid)
    rec.update(aperiodic.decide(rec, cats, catalog))
    rec["neighbour_ztf"] = aperiodic.neighbour_scatter(oid)
    rec["star"] = star
    try:
        rec["comparison_stars"] = aperiodic.comparison_stars(star, rec)
    except requests.RequestException:
        raise
    except Exception as exc:
        print(f"[WARN] karsilastirma yildizi yok: {exc}")
        rec["comparison_stars"] = {}
    d = analysis.load(oid)
    r = (d["b"] == "zr") & (d["f"] == rec["primary_field"]["r"])
    scatter = float(1.4826 * np.median(np.abs(d["m"][r] - np.median(d["m"][r]))))
    status = fallback_status(rec["status"], scatter)
    rec["auto"] = {"status": status}
    if status != rec["status"]:
        rec["auto"]["reason"] = (f"sakin yildiz (r sacilimi {scatter:.3f} mag): az gecede gorulen orten cift olabilir, "
                                 f"aperiyodik kuralin {rec['status']} karari uygulanmadi")
        rec["status"] = status
    return "aperiodic", rec


def plot(qdir, mods, oid, rec):
    import matplotlib.pyplot as plt
    import numpy as np
    analysis, _, _, _ = mods
    colours = {"zr": "#eb6834", "zg": "#2a78d6"}
    d = analysis.load(oid)
    fig, ax = plt.subplots(figsize=(9, 5))
    periodic = "fading_nights" not in rec
    mag = analysis.field_offsets(d, analysis.deep_mask(d))[0] if periodic else d["m"]
    x = ((d["t"] - rec["T0"]) / rec["P"] + 0.25) % 1 - 0.25 if periodic else d["t"] - 2458000
    for band, colour in colours.items():
        s = d["b"] == band
        ax.scatter(x[s], mag[s], s=5, c=colour, alpha=0.6, linewidths=0, label=f"ZTF {band[1]}")
        if periodic:
            v = rec["bands"][band]
            ph = np.linspace(-0.25, 0.75, 2000)
            wrapped = analysis.wrap(ph)
            second = analysis.wrap(ph - (rec["phi_sec"] if rec.get("eccentric") else 0.5))
            model = (v["base"] + v["a1"] * np.cos(2 * np.pi * wrapped) + v["a2"] * np.cos(4 * np.pi * wrapped)
                     + v["depth1"] * analysis.trap(wrapped, rec["D_pct"] / 100, rec["flat_frac"])
                     + v["depth2"] * analysis.trap(second, rec["D_pct"] / 100, rec["flat_frac"]))
            ax.plot(ph, model, color="#0b0b0b", lw=0.8)
    ax.invert_yaxis()
    ax.set_xlabel("phase" if periodic else "BJD_TDB - 2458000")
    ax.set_ylabel("mag")
    title = f"P = {rec['P']:.7f} d, {rec['class']}" if periodic else f"{rec['type']}, Q = {rec['r']['Q']:.2f}"
    ax.set_title(f"{oid}  {title}", loc="left", fontsize=10)
    ax.legend(frameon=False)
    fig.tight_layout()
    path = qdir / "plots" / f"{oid}.png"
    path.parent.mkdir(exist_ok=True)
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path


def awaiting(state, data):
    """Queued stars without a verdict, least recently tried first so a failing star cannot block the ones behind it."""
    done = {oid for oid, rec in records(data).items() if rec.get("status") != "PENDING"}
    return sorted((s for s in state["queued_stars"] if s["oid"] not in done), key=lambda s: s.get("vet_tried_utc", ""))


def store_pending(data, oid, reason):
    data.get("aperiodic", {}).pop(oid, None)
    data["stars"][oid] = {"oid": oid, "status": "PENDING", "class": None,
                          "auto": {"status": "PENDING", "reason": reason[:300]}}


def process(qdir, mods, state, data, star):
    """Analyse one star and rebuild the dossier; returns nothing when the star must be retried."""
    _, _, catalogs, report = mods
    oid = star["oid"]
    print(f"=== {oid}", flush=True)
    try:
        cats = fetch_catalogs(qdir, catalogs, oid)
        if cats is None:
            return
        section, rec = vet_star(mods, star, cats)
    except requests.RequestException as exc:
        print(f"[WARN] ag hatasi, sonraki kosuda tekrar: {exc}")
        return
    except Exception as exc:
        traceback.print_exc()
        section, rec = None, None
        store_pending(data, oid, str(exc))
    if section:
        for sec in ("stars", "aperiodic"):  # the entry of an earlier run may be in the other section
            data.get(sec, {}).pop(oid, None)
        data.setdefault(section, {})[oid] = rec
    write_data(qdir, data)
    try:
        report.main()
    except Exception as exc:  # one odd star must not take the whole dossier down
        traceback.print_exc()
        store_pending(data, oid, f"rapor hatasi: {exc}")
        write_data(qdir, data)
        try:
            report.main()
        except Exception:
            # still broken without this star, so the fault is not the star's: forget it, fail loudly, retry later
            data["stars"].pop(oid)
            write_data(qdir, data)
            raise
    data.clear()
    data.update(read_json(qdir / "BUNDLE2_ANALYSIS.json"))
    rec = records(data)[oid]
    print(f"--> {oid}: {rec['status']}", flush=True)
    if rec["status"] == "REJECT":
        state["queued_stars"] = [s for s in state["queued_stars"] if s["oid"] != oid]
        state["checked_rejected_oids"].append(oid)
        write_state(qdir, state)
    elif rec["status"] == "READY":
        rec["auto"]["ready_utc"] = utc_now().strftime("%Y-%m-%d")
        plot(qdir, mods, oid, rec)
        write_data(qdir, data)


def announce(qdir, mods, state, data, dry_run):
    from bundle2_common import count_ready
    queue = {s["oid"]: s for s in state["queued_stars"]}
    alive = None
    for oid, rec in records(data).items():
        auto = rec.get("auto")
        if not auto or rec.get("status") != "READY" or auto.get("notified"):
            continue
        if alive is None:
            alive = dr4_alive()
            if not alive:
                print("[WARN] Gaia DR4 pozitif kontrolu basarisiz (RR Lyr ya da bilinen cift yorungesi yok); bu kosuda yildiz bildirimi yok.")
        if not alive:
            continue
        try:
            dr4 = dr4_lookup(queue[oid]["gaia_source_id"])
            dr4["verdict"] = dr4_verdict(rec, dr4, lambda p: period_excluded(mods, oid, rec, p))
        except Exception as exc:  # not marked notified: the star is tried again next run
            print(f"[WARN] DR4 on onayi yapilamadi, sonraki kosuda tekrar: {exc}")
            continue
        auto["dr4"] = dr4
        count_ready(data, set(state.get("already_submitted_or_packaged", [])))
        write_data(qdir, data)  # the count needs the verdict even when no message goes out
        print(f"DR4 {oid}: {dr4['verdict']}", flush=True)
        if dr4["verdict"] == "DR4_KNOWN":
            auto["notified"] = True  # silent: DR4 already has this star
            write_data(qdir, data)
            continue
        text = star_message(state, data, queue[oid], rec)
        photo = qdir / "plots" / f"{oid}.png"
        if not photo.exists():
            photo = plot(qdir, mods, oid, rec)
        if dry_run:
            print(f"\n--- DRY RUN fotoğraf: {photo} ---\n{text}\n")
        elif send_telegram(text, photo):
            auto["notified"] = True
            write_data(qdir, data)
    ready = data.get("ready_count", 0)
    if ready >= data["target"] and not state.get("bundle_alerted"):
        text = package_full_message(state, data)
        if dry_run:
            print(f"\n--- DRY RUN ---\n{text}\n")
        elif send_telegram(text):
            state["bundle_alerted"] = True
            write_state(qdir, state)


def self_check():
    """Replays the status and class rules on the stored records; they must give the stored verdicts."""
    assert periodic_status([True] * 4, dict.fromkeys(NOVELTY, "NO_MATCH_IN_SCOPE")) == "READY"
    assert periodic_status([True] * 4, {**dict.fromkeys(NOVELTY, "NO_MATCH_IN_SCOPE"), "TNS": "MATCH"}) == "HOLD"
    assert periodic_status([True, False, True, True], {}) == "HOLD"
    assert periodic_status([False, False, True, True], {}) is None
    assert fallback_status("REJECT", 0.031) == "HOLD" and fallback_status("READY", 0.085) == "READY"
    assert progress_bar(9, 16) == "[█████░░░░░]" and progress_bar(17, 16) == "[" + "█" * 10 + "]"
    queue = {"queued_stars": [{"oid": "A", "vet_tried_utc": "2"}, {"oid": "B"}, {"oid": "C"}]}
    assert [s["oid"] for s in awaiting(queue, {"stars": {"A": {"status": "PENDING"}, "C": {"status": "HOLD"}}})] == ["B", "A"]
    ecl, fade, yes, no = {"P": 2.0}, {"fading_nights": {}}, (lambda _p: True), (lambda _p: False)
    dr4 = lambda variable, periods=(), orbits=(): {"variable": variable, "P": list(periods),
                                                   "nss": [{"type": "EclipsingBinary", "P": p} for p in orbits]}
    assert dr4_verdict(ecl, dr4(False), no) == "NEW" and dr4_verdict(fade, dr4(False), no) == "NEW"
    assert dr4_verdict(ecl, dr4(True), no) == "NO_EB_SOLUTION" and dr4_verdict(fade, dr4(True, [4.0]), yes) == "DR4_KNOWN"
    assert dr4_verdict(ecl, dr4(True, [2.019]), yes) == "DR4_KNOWN"  # same period within 1 %
    assert dr4_verdict(ecl, dr4(True, [4.0]), yes) == "DR4_CORRECTION"
    assert dr4_verdict(ecl, dr4(True, [4.0]), no) == "DR4_KNOWN"  # P/2P not settled by ZTF
    for variable in (True, False):  # an orbit alone is enough, whatever its period
        assert {dr4_verdict(ecl, dr4(variable, (), [p]), yes) for p in (2.0, 4.0, 700.0, None)} == {"DR4_KNOWN"}
    assert dr4_verdict(ecl, dr4(True, [4.0], [2.0]), yes) == "DR4_KNOWN"  # the orbit has the right period
    assert dr4_verdict(ecl, dr4(True, [4.0], [None]), yes) == "DR4_KNOWN"
    assert dr4_verdict(ecl, dr4(True, [4.0], [4.0]), yes) == "DR4_CORRECTION"  # both wrong
    assert dr4_verdict(fade, dr4(False, (), [2.0]), yes) == "NEW"
    real_post, real_sleep = requests.post, time.sleep

    def archive(broken=None):
        def post(_url, data, timeout):
            table = next(t for t in ("dr3_neighbourhood", "vari_summary", "nss_two_body_orbit") if t in data["QUERY"])
            rows = {"dr3_neighbourhood": (["source_id"], [[7]]), "vari_summary": (["source_id", "frequency"], [[7, None]]),
                    "nss_two_body_orbit": (["solution_type", "period"], [["EclipsingBinary", 2.0]])}[table]
            resp = requests.Response()
            resp.status_code = 503 if table == broken else 200
            resp._content = json.dumps({"metadata": [{"name": n} for n in rows[0]], "data": rows[1]}).encode()
            return resp
        return post

    try:
        time.sleep = lambda _s: None
        requests.post = archive()
        assert dr4_lookup(1) == {"dr4_ids": [7], "variable": True, "P": [], "nss": [{"type": "EclipsingBinary", "P": 2.0}]}
        requests.post = archive(broken="nss_two_body_orbit")
        try:
            dr4_lookup(1)
            raise AssertionError("a failed orbit query must raise, never read as no orbit")
        except requests.HTTPError:
            pass
        assert not dr4_alive()
    finally:
        requests.post, time.sleep = real_post, real_sleep
    mods = load_modules(QUEUE_DIR)
    _, aperiodic, _, report = mods
    from bundle2_common import count_ready
    ready = lambda v: {"status": "READY", "auto": {"dr4": {"verdict": v}} if v else None}
    tally = {"stars": {"A": ready("NEW"), "B": ready("NO_EB_SOLUTION"), "C": ready("DR4_KNOWN"), "D": ready(None), "E": ready("NEW")},
             "aperiodic": {"F": ready("DR4_KNOWN"), "G": {**ready("NEW"), "status": "HOLD"}}}
    count_ready(tally, {"E"})
    assert (tally["ready_count"], tally["ready_known_count"]) == (2, 2)
    with tempfile.TemporaryDirectory() as tmp:  # today SIMBAD is down: X has an earlier answer, Y has none
        path = Path(tmp) / "BUNDLE2_CATALOGS.json"
        answers = {k: {"status": "OK", "data": []} for k in REQUIRED}
        down = {**answers, "queried_utc": "2", "SIMBAD": {"status": "FAILED"}}
        path.write_text(json.dumps({"X": {**answers, "queried_utc": "1"}}), encoding="utf-8")
        outage = type("Outage", (), {"main": staticmethod(
            lambda: path.write_text(json.dumps({**read_json(path), sys.argv[1]: down}), encoding="utf-8"))})
        with contextlib.redirect_stdout(None):
            assert fetch_catalogs(Path(tmp), outage, "X")["SIMBAD"] == {"answered_utc": "1", "status": "OK", "data": []}
            assert fetch_catalogs(Path(tmp), outage, "Y") is None
    crash = type("Crash", (), {"PERIOD_FACTOR": {}, "analyse": staticmethod(lambda _oid: 1 / 0)})
    summary = type("Summary", (), {"catalog_summary": staticmethod(lambda _cats: {})})
    try:
        vet_star((crash, None, None, summary), {"oid": "X"}, {})
        raise AssertionError("a crashed eclipse fit must not fall through to the aperiodic rule")
    except ZeroDivisionError:
        pass
    data = read_json(QUEUE_DIR / "BUNDLE2_ANALYSIS.json")
    cats = read_json(QUEUE_DIR / "BUNDLE2_CATALOGS.json")
    n = 0
    for oid, rec in data["stars"].items():
        if rec.get("auto") or rec.get("status") not in ("READY", "HOLD"):
            continue
        assert periodic_status(report.check_criteria(rec, rec["catalog"]), rec["catalog"]) == rec["status"], oid
        if rec["status"] == "READY":  # the class of a HOLD star is not used
            assert auto_class(rec) == rec["class"], (oid, auto_class(rec), rec["class"])
        n += 1
    for oid, rec in data.get("aperiodic", {}).items():
        if rec.get("auto"):  # its status may be the quiet-star fallback, whose scatter is not stored
            continue
        assert aperiodic.decide(rec, cats[oid], rec["catalog"])["status"] == rec["status"], oid
        n += 1
    # the DR4 period test must reproduce the stored alias rows (2P is the alias most often in question)
    for oid, rec in list((o, r) for o, r in data["stars"].items() if r.get("status") == "READY" and r.get("aliases"))[:2]:
        row = next(a for a in rec["aliases"] if a["name"] == "2P")
        assert period_excluded(mods, oid, rec, row["P"]) == (row["bright_in_core"] >= 0.25 * row["core_points"]), oid
        n += 1
    print(f"auto_bundle_vet self-check OK ({n} stored verdicts reproduced)")


def main():
    sys.stdout.reconfigure(encoding="utf-8")  # σ and the rocket on a Windows console
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--max-stars", type=int, default=4, help="each analysis takes minutes; the rest wait for the next run")
    ap.add_argument("--star", metavar="OID", help="vet only this queued star, also when it already has a verdict")
    ap.add_argument("--self-check", action="store_true")
    args = ap.parse_args()
    if args.self_check:
        return self_check()

    qdir = QUEUE_DIR
    if args.dry_run:
        qdir = Path(tempfile.mkdtemp(prefix="vet_dry_")) / "oejv_queue"
        shutil.copytree(QUEUE_DIR, qdir, ignore=shutil.ignore_patterns("tess", "tess_*", "__pycache__", ".git"))
        print(f"[DRY RUN] gecici kopyada calisiliyor: {qdir}")
    mods = load_modules(qdir)
    state = read_json(qdir / "QUEUE_STATUS.json")
    data = read_json(qdir / "BUNDLE2_ANALYSIS.json")
    for key, value in (("year_goal", 365), ("submitted_total", 16), ("bundle_alerted", False)):
        state.setdefault(key, value)

    pending = awaiting(state, data)
    if args.star:
        pending = [s for s in state["queued_stars"] if s["oid"] == args.star]
        if not pending:
            ap.error("--star: kuyrukta boyle bir yildiz yok")
    print(f"Analiz bekleyen: {len(pending)} (bu kosuda en cok {args.max_stars})", flush=True)
    if pending and not positive_control():
        print("[WARN] VizieR pozitif kontrolu basarisiz (RR Lyr bulunamadi); bu kosuda analiz yok.")
        pending = []
    for star in pending[: args.max_stars]:
        star["vet_tried_utc"] = utc_now().strftime("%Y-%m-%dT%H:%M:%SZ")
        write_state(qdir, state)
        process(qdir, mods, state, data, star)
    announce(qdir, mods, state, data, args.dry_run)
    print(f"[OZET] READY {data.get('ready_count', 0)} / {data['target']}, DR4_KNOWN {data.get('ready_known_count', 0)}")


if __name__ == "__main__":
    main()
