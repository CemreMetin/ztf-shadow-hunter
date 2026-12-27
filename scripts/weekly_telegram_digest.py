"""Sunday summary: new READY stars of the last 7 days, stars on HOLD, bundle and year progress.

Usage:
    python scripts/weekly_telegram_digest.py [--dry-run]
Env: TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID
"""

import argparse
import datetime
import html
import json
import sys

from auto_bundle_vet import (QUEUE_DIR, ROOT, class_tr, package_number, period_tr, read_json,
                             records, send_telegram, tr_num, utc_now, year_progress)

MONTHS = ("Ocak", "Şubat", "Mart", "Nisan", "Mayıs", "Haziran",
          "Temmuz", "Ağustos", "Eylül", "Ekim", "Kasım", "Aralık")
MILESTONES = (50, 100, 150, 200, 250, 300, 365)


def tr_int(n):
    return f"{n:,}".replace(",", ".")


def bar(done, target, width=10):
    filled = min(round(width * done / target), width) if target else 0
    return "[" + "█" * filled + "░" * (width - filled) + "]"


def csv_rows(path):
    if not path.exists():
        return 0
    return max(0, sum(1 for line in path.read_text(encoding="utf-8").splitlines() if line.strip()) - 1)


def scan_telemetry(state, packaged, queue):
    seen_path = ROOT / "data" / "seen_oids.json"
    scanned = len(json.loads(seen_path.read_text(encoding="utf-8"))) if seen_path.exists() else 0
    batches = len(list((QUEUE_DIR / "pending_candidates").glob("batch_*.npz")))
    byprod = (
        csv_rows(ROOT / "data" / "known_eclipsing_binaries.csv")
        + csv_rows(ROOT / "data" / "known_cataclysmic_variables.csv")
        + csv_rows(ROOT / "data" / "known_agn_flares.csv")
    )
    deep_screened = len(state.get("checked_rejected_oids", [])) + len(packaged) + len(queue)
    return scanned, batches, deep_screened, byprod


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
    target = data["target"]
    submitted = state.get("submitted_total", 16)
    papers_done = submitted // target if target else 0
    total_done = submitted + ready
    goal = state.get("year_goal", 365)
    milestone = next((m for m in MILESTONES if total_done < m), goal)
    m_pct = tr_num(100.0 * total_done / milestone, 0) if milestone else "0"
    scanned, batches, deep_screened, byprod = scan_telemetry(state, packaged, queue)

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

    pkg_extra = []
    if hold:
        pkg_extra.append(f"{hold} incelemede")
    if stuck:
        pkg_extra.append(f"{stuck} elle bakılacak")
    if data.get("ready_known_count"):
        pkg_extra.append(f"{data['ready_known_count']} DR4'te biliniyor, sayılmaz")
    if waiting:
        pkg_extra.append(f"{waiting} sırada")
    pkg_suffix = f" <i>(+ {', '.join(pkg_extra)})</i>" if pkg_extra else ""

    lines += [
        "",
        "<b>📊 Güncel Görev Durumu</b>",
        f"• 📚 <b>Tamamlanan Makaleler:</b> <code>{papers_done}</code> (<code>{submitted}</code> yıldız hazır · <code>V1–V{submitted}</code>)",
        f"• 📦 <b>{package_number(state, data)}. Makale Paketi:</b> <code>{ready} / {target}</code>{pkg_suffix}",
        f"• 🏆 <b>{milestone} Yıldız Kilometre Taşı:</b> <code>{total_done} / {milestone}</code>  <code>{bar(total_done, milestone)}</code> <b>%{m_pct}</b>",
        f"• 🎯 <b>Yıllık Hedef:</b> <code>{year_progress(state, data)}</code>",
        "",
        "<b>🛰️ Tarama Telemetrisi</b>",
        f"• 🌌 <b>Taranan Gökcismi:</b> <code>{tr_int(scanned)}</code> <i>({batches} tarama paketi)</i>",
        f"• 🧬 <b>Derin Katalog Süzgeci:</b> <code>{tr_int(deep_screened)}</code> aday · <code>{tr_int(byprod)}</code> bilinen EB/CV ayrıştırıldı",
    ]

    if ready < target:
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
