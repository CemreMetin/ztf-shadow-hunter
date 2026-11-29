"""Export the top uncataloged & interesting ZTF candidates to PNG plots and a clickable Sunday report.

Usage:
    python scripts/export_sunday_picks.py
"""

import glob
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _compute_paired_color(dt, mag, fid):
    g_mask = (fid == 1) & np.isfinite(dt) & np.isfinite(mag)
    r_mask = (fid == 2) & np.isfinite(dt) & np.isfinite(mag)
    if not np.any(g_mask) or not np.any(r_mask):
        return np.array([]), np.array([])
    g_t, g_m = dt[g_mask], mag[g_mask]
    r_t, r_m = dt[r_mask], mag[r_mask]
    out_t, out_c = [], []
    for t, m in zip(g_t, g_m):
        j = int(np.argmin(np.abs(r_t - t)))
        if abs(r_t[j] - t) <= 2.5:
            out_t.append(t)
            out_c.append(m - r_m[j])
    return np.array(out_t), np.array(out_c)


def render_candidate_png(data, idx: int, out_path: Path) -> None:
    oid = str(data["oids"][idx])
    ra = float(data["ra"][idx])
    dec = float(data["dec"][idx])
    track = str(data["tracks"][idx])
    tags = str(data["tags"][idx])
    cat_status = str(data["catalog_status"][idx]) if "catalog_status" in data else "UNKNOWN"
    f = data["features"][idx]
    neg_frac, amp_mag, _rise, _fade, g_minus_r, _drift, lc_ent, ai_dis, _span, rb_med = [
        float(x) for x in f
    ]
    score = float(data["weirdness_scores"][idx])

    fig = plt.figure(figsize=(14, 7.2), facecolor="#0d1117")
    ax_lc = fig.add_axes([0.06, 0.12, 0.50, 0.70], facecolor="#161b22")
    ax_col = fig.add_axes([0.62, 0.51, 0.34, 0.31], facecolor="#161b22")
    ax_bar = fig.add_axes([0.62, 0.12, 0.34, 0.30], facecolor="#161b22")

    track_color = "#ff7b72" if track == "SHADOW" else ("#d2a8ff" if track == "HYBRID" else "#58a6ff")
    cat_badge = "★ UNCATALOGED (NOT IN SIMBAD/VSX)" if cat_status == "UNCATALOGED" else cat_status
    fig.text(
        0.06, 0.90,
        f"[{track}] {oid}  |  Weirdness: {score * 100:.1f}%  |  Catalog: {cat_badge}",
        color="#3fb950" if cat_status == "UNCATALOGED" else track_color,
        fontsize=11, family="monospace", fontweight="bold",
    )
    fig.text(
        0.06, 0.855,
        f"Tags: {tags} | RA/Dec: {ra:.4f}, {dec:+.4f} | ndet: {int(data['ndet'][idx])} | "
        f"Amp: {amp_mag:.2f}m | Stamp AI: {data['stamp_top_class'][idx]}({float(data['stamp_top_prob'][idx])*100:.0f}%) "
        f"vs LC AI: {data['lc_top_class'][idx]}({float(data['lc_top_prob'][idx])*100:.0f}%)",
        color="#c9d1d9", fontsize=9.2, family="monospace",
    )

    dt = data["lc_dt"][idx]
    mag = data["lc_mag"][idx]
    err = data["lc_err"][idx]
    fid = data["lc_fid"][idx]
    sign = data["lc_sign"][idx]
    valid = np.isfinite(dt) & np.isfinite(mag)

    specs = [
        ((fid == 1) & (sign >= 0) & valid, "o", "#39c5cf", "g-band brightening (+)"),
        ((fid == 1) & (sign < 0) & valid, "v", "#a371f7", "g-band DIMMING (-)"),
        ((fid == 2) & (sign >= 0) & valid, "o", "#f0883e", "r-band brightening (+)"),
        ((fid == 2) & (sign < 0) & valid, "v", "#ff4d6d", "r-band DIMMING (-)"),
    ]
    for mask, marker, color, lbl in specs:
        if np.any(mask):
            ax_lc.errorbar(
                dt[mask], mag[mask], yerr=np.clip(err[mask], 0.0, 1.0),
                fmt=marker, color=color, ms=6.5 if marker == "v" else 5.5,
                elinewidth=1.0, capsize=2, label=lbl,
            )

    ax_lc.invert_yaxis()
    ax_lc.set_title("ZTF Light Curve (Up = Brighter | Down = Dimming)", color="#c9d1d9", fontsize=10)
    ax_lc.set_xlabel("Days since first detection", color="#8b949e", fontsize=9)
    ax_lc.set_ylabel("Brightness (mag)", color="#8b949e", fontsize=9)
    ax_lc.grid(True, color="#21262d", linestyle="--")
    ax_lc.tick_params(colors="#8b949e")
    ax_lc.legend(loc="best", facecolor="#0d1117", edgecolor="#30363d", labelcolor="#c9d1d9", fontsize=8)

    ct, cc = _compute_paired_color(dt[valid], mag[valid], fid[valid])
    ax_col.axhspan(-2.0, 0.0, color="#1f6feb", alpha=0.12)
    ax_col.axhspan(0.5, 3.0, color="#da3633", alpha=0.10)
    ax_col.axhline(0.0, color="#58a6ff", linestyle=":", lw=1)
    if len(ct) > 0:
        ax_col.plot(ct, cc, "s-", color="#79c0ff", ms=5, lw=1.2)
        ax_col.set_ylim(min(-0.6, float(np.min(cc)) - 0.25), max(0.8, float(np.max(cc)) + 0.25))
    else:
        ax_col.text(
            0.5, 0.5, f"No paired g-r epochs\n(Median g-r: {g_minus_r:+.2f})",
            transform=ax_col.transAxes, ha="center", va="center", color="#8b949e", fontsize=9,
        )
        ax_col.set_ylim(-0.8, 1.0)
    ax_col.set_title("Color Evolution (g - r) | Blue Zone < 0 = Hot / TDE-FBOT", color="#c9d1d9", fontsize=9.5)
    ax_col.set_ylabel("g - r (mag)", color="#8b949e", fontsize=8.5)
    ax_col.grid(True, color="#21262d", linestyle="--")
    ax_col.tick_params(colors="#8b949e")

    labels = ["Real/Bogus", "AI Entropy", "AI Conflict", "Dimming (-)", "Weirdness"]
    vals = [rb_med, lc_ent, ai_dis, neg_frac, score]
    colors = ["#3fb950", "#d29922", "#f78166", "#a371f7", "#58a6ff"]
    y_pos = np.arange(len(labels))
    ax_bar.barh(y_pos, vals, color=colors, height=0.6)
    ax_bar.set_yticks(y_pos)
    ax_bar.set_yticklabels(labels, color="#c9d1d9", fontsize=8.5)
    ax_bar.set_xlim(0.0, 1.05)
    for yp, v in zip(y_pos, vals):
        ax_bar.text(min(v + 0.02, 0.90), yp, f"{v*100:.0f}%", va="center", color="#c9d1d9", fontsize=8)
    ax_bar.set_title("Anomaly & AI Signal Breakdown", color="#c9d1d9", fontsize=9.5)
    ax_bar.grid(True, axis="x", color="#21262d", linestyle="--")
    ax_bar.tick_params(colors="#8b949e")

    fig.savefig(out_path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)


def main() -> None:
    scored_files = sorted(glob.glob("pending_candidates/scored_*.npz"))
    if not scored_files:
        print("No scored_*.npz found. Run `python -m ai.weirdness` first.")
        return

    npz_path = scored_files[-1]
    data = np.load(npz_path, allow_pickle=True)
    n = len(data["oids"])

    day = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    out_dir = Path("journal") / day
    out_dir.mkdir(parents=True, exist_ok=True)

    # Curate a balanced, high-value Sunday shortlist:
    # 1. Positive control (top known dimming star, if any)
    # 2. Top 6 UNCATALOGED SHADOW/HYBRID deep dimmers with crisp real/bogus (>=0.70) & >=6 detections
    # 3. Top 4 UNCATALOGED BLINDSPOT / BLUE_FIRE / fresh 2025-2026 objects
    picks = []
    used = set()

    def add_pick(i: int, category: str) -> None:
        if i not in used:
            used.add(i)
            picks.append((i, category))

    # 1) Positive control: highest weirdness known object
    for i in range(n):
        if str(data["catalog_status"][i]) != "UNCATALOGED":
            add_pick(i, "Positive Control (Known Reference)")
            break

    # 2) Top 6 UNCATALOGED Shadow/Hybrid with strong real/bogus and >= 6 detections
    shadow_count = 0
    for i in range(n):
        if shadow_count >= 6:
            break
        if (
            str(data["catalog_status"][i]) == "UNCATALOGED"
            and str(data["tracks"][i]) in ("SHADOW", "HYBRID")
            and float(data["features"][i, 9]) >= 0.70
            and int(data["ndet"][i]) >= 6
        ):
            add_pick(i, "Uncataloged Shadow Dipper")
            shadow_count += 1

    # 3) Top 4 UNCATALOGED Fresh (ZTF25/ZTF26) or Blue Fire / Blindspot
    fresh_count = 0
    for i in range(n):
        if fresh_count >= 4:
            break
        oid = str(data["oids"][i])
        tags = str(data["tags"][i])
        if (
            str(data["catalog_status"][i]) == "UNCATALOGED"
            and float(data["features"][i, 9]) >= 0.65
            and (oid.startswith(("ZTF25", "ZTF26")) or "BLUE_FIRE" in tags)
        ):
            add_pick(i, "Uncataloged Fresh / Blue Fire")
            fresh_count += 1

    # Fill up to 12 if needed with highest weirdness UNCATALOGED
    for i in range(n):
        if len(picks) >= 12:
            break
        if str(data["catalog_status"][i]) == "UNCATALOGED" and float(data["features"][i, 9]) >= 0.70:
            add_pick(i, "Uncataloged High Weirdness")

    md_lines = [
        f"# Sunday Triage Shortlist — {day}",
        "",
        f"- **Source pack:** `{npz_path}`",
        f"- **Total scored candidates:** `{n}`",
        f"- **Total UNCATALOGED (not in SIMBAD/VSX):** `{sum(1 for c in data['catalog_status'] if c == 'UNCATALOGED')}`",
        f"- **Curated picks exported below:** `{len(picks)}`",
        "",
        "---",
        "",
    ]

    for rank, (i, cat) in enumerate(picks, start=1):
        oid = str(data["oids"][i])
        ra = float(data["ra"][i])
        dec = float(data["dec"][i])
        track = str(data["tracks"][i])
        tags = str(data["tags"][i])
        cstatus = str(data["catalog_status"][i])
        w = float(data["weirdness_scores"][i]) * 100.0
        f = data["features"][i]
        ndet = int(data["ndet"][i])

        png_name = f"{rank:02d}_{oid}_{track}.png"
        png_path = out_dir / png_name
        render_candidate_png(data, i, png_path)

        alerce_url = f"https://alerce.online/object/{oid}"
        legacy_url = f"https://www.legacysurvey.org/viewer?ra={ra:.6f}&dec={dec:.6f}&layer=ls-dr10&zoom=15"
        tns_url = f"https://www.wis-tns.org/search?ra={ra:.5f}&decl={dec:.5f}&radius=5&coords_unit=arcsec"
        vsx_url = f"https://www.aavso.org/vsx/index.php?view=results.submit1&coords={ra:.5f}+{dec:+.5f}&size=10&unit=3"

        md_lines.extend([
            f"## {rank}. `{oid}` — {cat}",
            f"- **Track:** `{track}` | **Weirdness:** `{w:.1f}%` | **Catalog:** `{cstatus}`",
            f"- **Stats:** `ndet={ndet}` | `neg={float(f[0]):.2f}` | `amp={float(f[1]):.2f} mag` | `g-r={float(f[4]):+.2f}` | `Real/Bogus={float(f[9]):.2f}`",
            f"- **Tags:** `{tags}`",
            f"- **Links:** [ALeRCE]({alerce_url}) · [Legacy Survey]({legacy_url}) · [TNS]({tns_url}) · [AAVSO VSX]({vsx_url})",
            "",
            f"![{oid}]({png_name})",
            "",
            "---",
            "",
        ])
        print(f"[{rank:02d}] {oid} | {cat} | W={w:.1f}% | ndet={ndet} | amp={float(f[1]):.2f} | rb={float(f[9]):.2f} -> {png_path}")

    report_path = out_dir / "SUNDAY_REPORT.md"
    report_path.write_text("\n".join(md_lines), encoding="utf-8")
    print(f"\n[OK] Report ready -> {report_path}")


if __name__ == "__main__":
    main()
