"""Sunday summary: new READY stars of the last 7 days, stars on HOLD, bundle and year progress.

Usage:
    python scripts/weekly_telegram_digest.py [--dry-run]
Env: TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID
"""

import argparse
import datetime
import html
import sys

from auto_bundle_vet import (QUEUE_DIR, class_tr, package_number, package_progress, period_tr, read_json,
                             records, send_telegram, tr_num, utc_now, year_progress)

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
                alerce = f"https://alerce.online/object/{oid}"
                new.append(
                    f'• <code>{html.escape(oid)}</code> · <b>{html.escape(queue[oid]["const"])}</b> — '
                    f'{html.escape(class_tr(rec))} · <code>{html.escape(period_tr(rec))}</code> '
                    f'(<a href="{html.escape(alerce)}">ALeRCE</a>)'
                )
    waiting = sum(oid not in records(data) for oid in queue)
    ready = data.get("ready_count", 0)
    total_done = state.get("submitted_total", 16) + ready
    goal = state.get("year_goal", 365)
    pct = tr_num(100.0 * total_done / goal, 1) if goal else "0,0"
    year_filled = min(round(10 * total_done / goal), 10) if goal else 0
    year_bar = "[" + "█" * year_filled + "░" * (10 - year_filled) + "]"
    screened = len(state.get("checked_rejected_oids", [])) + len(packaged) + len(queue)

    lines = [
        "🔭 <b>ZTF SHADOW HUNTER · HAFTALIK RAPOR</b>",
        f"<i>{today.day} {MONTHS[today.month - 1]} {today.year} · Palomar 48&quot; Otonom Gökyüzü Taraması</i>",
        "",
    ]
    if new:
        lines.append(
            f"<blockquote>✨ <b>Bu Hafta Yakalananlar ({len(new)})</b>\n" + "\n".join(new) + "</blockquote>"
        )
    else:
        lines.append(
            "<blockquote>🛰️ <b>Haftalık Tarama Özeti</b>\n"
            "Bu hafta yeni katalog dışı yıldız çıkmadı — sıkı Gaia DR4 &amp; katalog süzgeci aktif.</blockquote>"
        )

    lines += [
        "",
        "<b>📊 Görev Telemetrisi</b>",
        f"• 📦 <b>{package_number(state, data)}. Makale Paketi:</b> <code>{package_progress(data)}</code>",
        f"• 🎯 <b>365 Yıldız Hedefi:</b> <code>{year_progress(state, data)}</code>  <code>{year_bar}</code> <b>%{pct}</b>",
        f"• 🧬 <b>Toplam Elenen Aday:</b> <code>{screened:,}</code>".replace(",", "."),
    ]
    for count, label in ((hold, "⏳ İnceleme Bekleyen"), (stuck, "🔍 Elle Bakılacak"), (waiting, "🕒 Sırada Bekleyen")):
        if count:
            lines.append(f"• {label}: <code>{count}</code> yıldız")

    if ready < data["target"]:
        lines += ["", "<i>Sistem 7/24 Palomar arşivini taramaya devam ediyor.</i> 🌌"]
    else:
        lines += ["", "🚀 <b>Yeni makale paketi doldu — derlemeye hazır!</b>"]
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
