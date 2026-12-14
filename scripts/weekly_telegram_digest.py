"""Sunday summary: new READY stars of the last 7 days, stars on HOLD, bundle and year progress.

Usage:
    python scripts/weekly_telegram_digest.py [--dry-run]
Env: TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID
"""

import argparse
import datetime
import sys

from auto_bundle_vet import QUEUE_DIR, bundle_lines, read_json, records, send_telegram, utc_now


def build_message(state, data, today):
    since = (today - datetime.timedelta(days=7)).isoformat()
    queue = {s["oid"]: s for s in state["queued_stars"]}
    new, hold, stuck = [], 0, 0
    for oid, rec in records(data).items():
        if rec.get("status") == "HOLD":
            hold += 1
        elif rec.get("status") == "PENDING":
            stuck += 1
        elif rec.get("status") == "READY" and oid in queue:
            added = rec.get("auto", {}).get("ready_utc") or queue[oid]["discovered_utc"]
            if added > since:
                new.append(f"• {oid} ({queue[oid]['const']}, {rec.get('class') or rec.get('type')})")
    waiting = sum(oid not in records(data) for oid in queue)
    return "\n".join([
        "Haftalık ZTF özeti", "", f"Son 7 günde yeni READY: {len(new)}", *new, f"HOLD bekleyen: {hold}",
        f"Otomatik analiz edilemeyen (elle bakılacak): {stuck}",
        f"Analiz sırasında bekleyen: {waiting}", "", bundle_lines(state, data)])[:4096]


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
