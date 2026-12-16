"""Export the Sunday shortlist to PNG plots (same layout as triage.py) and a clickable Markdown report.

Usage:
    python scripts/export_sunday_picks.py
"""

import glob
import sys
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pipeline.catalog import NOVEL_LABEL  # noqa: E402
from pipeline.features import FEATURE_NAMES  # noqa: E402
from triage import ZTFWeirdTriage  # noqa: E402

N_PICKS = 12


def main() -> None:
    scored_files = sorted(glob.glob("journal/oejv_queue/pending_candidates/scored_*.npz"))
    if not scored_files:
        print("No scored_*.npz found. Run `python -m ai.weirdness` first.")
        return

    npz_path = scored_files[-1]
    data = np.load(npz_path, allow_pickle=True)
    n = len(data["oids"])
    status = data["catalog_status"].astype(str)
    novel = np.char.startswith(status, NOVEL_LABEL)
    known_var = np.char.find(status, "VSX:") >= 0
    tracks = data["tracks"].astype(str)

    day = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    out_dir = Path("journal") / day
    out_dir.mkdir(parents=True, exist_ok=True)

    # Input is sorted by weirdness, so "first match" = highest score
    picks = []

    def take(mask: np.ndarray, label: str, limit: int) -> None:
        for i in np.flatnonzero(mask)[:limit]:
            if len(picks) < N_PICKS and i not in [p for p, _ in picks]:
                picks.append((int(i), label))

    take(known_var, "Positive Control (known VSX variable)", 1)
    take(novel & np.isin(tracks, ("SHADOW", "HYBRID")), "Dipper, no VSX/TNS match", 8)
    take(novel & (tracks == "BLINDSPOT"), "Classifier blind spot, no VSX/TNS match", 3)
    take(np.ones(n, dtype=bool), "Top weirdness", N_PICKS)

    viewer = ZTFWeirdTriage(npz_path)
    md_lines = [
        f"# Sunday Triage Shortlist — {day}",
        "",
        f"- **Source pack:** `{npz_path}`",
        f"- **Total scored candidates:** `{n}`",
        f"- **No VSX/TNS match:** `{int(novel.sum())}` (SIMBAD is shown for context only)",
        "- **Light curves:** ALeRCE `magpsf_corr` apparent magnitudes; dip = recent 30-day faint state vs band median",
        f"- **Curated picks exported below:** `{len(picks)}`",
        "",
        "---",
        "",
    ]

    for rank, (i, label) in enumerate(picks, start=1):
        oid = str(data["oids"][i])
        ra, dec = float(data["ra"][i]), float(data["dec"][i])
        fx = {name: float(v) for name, v in zip(FEATURE_NAMES, data["features"][i])}
        w = float(data["weirdness_scores"][i]) * 100.0
        ndet = int(data["ndet"][i])

        png_name = f"{rank:02d}_{oid}_{tracks[i]}.png"
        viewer.idx = i
        viewer.update_plot()
        viewer.fig.savefig(out_dir / png_name, dpi=150, facecolor=viewer.fig.get_facecolor())

        links = " · ".join([
            f"[ALeRCE](https://alerce.online/object/{oid})",
            f"[Legacy Survey](https://www.legacysurvey.org/viewer?ra={ra:.6f}&dec={dec:.6f}&layer=ls-dr10&zoom=15)",
            f"[TNS](https://www.wis-tns.org/search?ra={ra:.5f}&decl={dec:.5f}&radius=10&coords_unit=arcsec)",
            f"[AAVSO VSX](https://www.aavso.org/vsx/index.php?view=results.submit1&coords={ra:.5f}+{dec:+.5f}&size=10&unit=3)",
            f"[ASAS-SN](https://asas-sn.osu.edu/photometry?ra={ra:.5f}&dec={dec:.5f}&radius=0.5)",
        ])
        md_lines.extend([
            f"## {rank}. `{oid}` — {label}",
            f"- **Track:** `{tracks[i]}` | **Weirdness:** `{w:.1f}%` | **Catalog:** `{status[i]}`",
            f"- **Stats:** `ndet={ndet}` | `dip={fx['dip_mag']:+.2f} mag ({fx['dip_sigma']:.1f}σ)` | "
            f"`amp={fx['amp_mag']:.2f} mag` | `g-r={fx['g_minus_r']:+.2f}` | `lc_entropy={fx['lc_entropy']:.2f}` | "
            f"`LC AI={data['lc_top_class'][i]}` | `Real/Bogus={fx['rb_median']:.2f}`",
            f"- **Tags:** `{data['tags'][i]}`",
            f"- **Links:** {links}",
            "",
            f"![{oid}]({png_name})",
            "",
            "---",
            "",
        ])
        print(f"[{rank:02d}] {oid} | {label} | W={w:.1f}% | ndet={ndet} | dip={fx['dip_mag']:+.2f} ({fx['dip_sigma']:.1f} sigma)")

    report_path = out_dir / "SUNDAY_REPORT.md"
    report_path.write_text("\n".join(md_lines), encoding="utf-8")
    print(f"\n[OK] Report ready -> {report_path}")


if __name__ == "__main__":
    main()
