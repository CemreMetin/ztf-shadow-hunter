"""Sunday summary: new READY stars of the last 7 days, stars on HOLD, bundle and year progress.

Usage:
    python scripts/weekly_telegram_digest.py [--dry-run]
Env: TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID
"""

import argparse
import datetime
import sys

from auto_bundle_vet import (QUEUE_DIR, class_tr, package_number, package_progress, period_tr, read_json, records,
                             send_telegram, utc_now, year_progress)

MONTHS = ("Ocak", "Şubat", "Mart", "Nisan", "Mayıs", "Haziran",
          "Temmuz", "Ağustos", "Eylül", "Ekim", "Kasım", "Aralık")


def build_message(state, data, today):
    since = (today - datetime.timedelta(days=7)).isoformat()
    packaged = set(state.get("already_submitted_or_packaged", []))  # earlier bundles are not news
    queue = {s["oid"]: s for s in state["queued_stars"] if s["oid"] not in packaged}
    new, hold, stuck = [], 0, 0
    for oid, rec in records(data).items():
        if rec.get("status") == "HOLD":
            hold += 1
        elif rec.get("status") == "PENDING":
            stuck += 1
        elif rec.get("status") == "READY" and oid in queue:
            added = rec.get("auto", {}).get("ready_utc") or queue[oid]["discovered_utc"]
            if added > since:
                new.append(f"• {oid} · {queue[oid]['const']} ({class_tr(rec)}, {period_tr(rec)})")
    waiting = sum(oid not in records(data) for oid in queue)
    lines = [f"✨ ZTF · Haftalık Özet ({today.day} {MONTHS[today.month - 1]})", ""]
    if new:
        lines += [f"Bu hafta {len(new)} yeni yıldız eklendi:", *new]
    else:
        lines += ["Bu hafta yeni yıldız çıkmadı, tarama sürüyor."]
    lines.append("")
    for count, label in ((hold, "⏳ İnceleme bekleyen"), (stuck, "🔍 Elle bakılacak"), (waiting, "🕒 Sırada bekleyen")):
        if count:
            lines.append(f"{label}: {count} yıldız")
    lines += [f"📦 {package_number(state, data)}. Paket: {package_progress(data)}",
              f"🎯 Yıllık hedef: {year_progress(state, data)}"]
    if data.get("ready_count", 0) < data["target"]:
        lines += ["", "Şimdilik yapacağın bir şey yok, av devam ediyor."]
    return "\n".join(lines)[:4096]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    state = read_json(QUEUE_DIR / "QUEUE_STATUS.json")
    data = read_json(QUEUE_DIR / "BUNDLE2_ANALYSIS.json")
    text = build_message(state, data, utc_now().date())
    if args.dry_run:
        print(text)
    elif not send_telegram(text):
        sys.exit(1)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
