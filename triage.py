"""Sunday dark-mode keyboard triage UI for ZTF Shadow & Blindspot Hunter.

Controls:
  [Right]  Verify / Interesting candidate (saves to triage_logs/verified_candidates.csv)
  [Down]   Reject / Noise or boring       (saves to triage_logs/rejected_candidates.csv)
  [Up]     Flag for deep follow-up        (saves to triage_logs/flagged_candidates.csv)
  [Left]   Undo previous decision
  [o]      Open ALeRCE + Legacy Survey + TNS + VSX + ASAS-SN in browser for current candidate
  [q/Esc]  Save & quit
"""

import glob
import os
import sys
import webbrowser
from datetime import datetime, timezone

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from pipeline.catalog import NOVEL_LABEL
from pipeline.features import FEATURE_NAMES

plt.rcParams["toolbar"] = "None"


class ZTFWeirdTriage:
    def __init__(self, npz_path: str, log_dir: str = "triage_logs"):
        self.npz_path = npz_path
        self.log_dir = log_dir
        os.makedirs(self.log_dir, exist_ok=True)

        data = np.load(npz_path, allow_pickle=True)
        self.oids = data["oids"]
        self.ra = data["ra"]
        self.dec = data["dec"]
        self.tracks = data["tracks"]
        self.tags = data["tags"]
        self.catalog_status = (
            data["catalog_status"]
            if "catalog_status" in data
            else np.full(len(self.oids), "UNKNOWN", dtype=object)
        )
        self.features = data["features"]
        self.lc_dt = data["lc_dt"]
        self.lc_mag = data["lc_mag"]
        self.lc_err = data["lc_err"]
        self.lc_fid = data["lc_fid"]
        self.lc_sign = data["lc_sign"]
        self.ndet = data["ndet"]
        self.brightest_mag = data["brightest_mag"]
        self.stamp_cls = data["stamp_top_class"]
        self.stamp_prob = data["stamp_top_prob"]
        self.lc_cls = data["lc_top_class"]
        self.lc_prob = data["lc_top_prob"]
        self.scores = (
            data["weirdness_scores"]
            if "weirdness_scores" in data
            else np.full(len(self.oids), np.nan)
        )

        self.total = len(self.oids)
        self.idx = 0
        self.decisions = {}

        self.setup_ui()
        self.update_plot()

    def setup_ui(self) -> None:
        self.fig = plt.figure(figsize=(14, 7.2), facecolor="#0d1117")
        self.fig.canvas.manager.set_window_title(
            f"ZTF Shadow & Blindspot Triage - {os.path.basename(self.npz_path)}"
        )

        # Left: Light curve (g & r apparent magnitudes, marker = sign of the difference vs reference)
        self.ax_lc = self.fig.add_axes([0.06, 0.13, 0.50, 0.69], facecolor="#161b22")
        # Right-top: g - r color evolution
        self.ax_col = self.fig.add_axes([0.62, 0.51, 0.34, 0.31], facecolor="#161b22")
        # Right-bottom: Dip, entropy & weirdness horizontal bars
        self.ax_bar = self.fig.add_axes([0.62, 0.13, 0.34, 0.29], facecolor="#161b22")

        self.hud = self.fig.text(
            0.06, 0.89, "", color="#58a6ff", fontsize=10.5, family="monospace", fontweight="bold"
        )
        self.subhud = self.fig.text(
            0.06, 0.85, "", color="#c9d1d9", fontsize=9.5, family="monospace"
        )
        self.fig.text(
            0.06,
            0.03,
            "[Right] Verify | [Down] Reject | [Up] Flag | [Left] Undo | [s] Save PNG | [o] Web | [q] Quit",
            color="#8b949e",
            fontsize=9,
            family="monospace",
        )

        self.fig.canvas.mpl_connect("key_press_event", self.on_key)
        self.fig.canvas.mpl_connect("close_event", self.on_close)

    def _compute_paired_color(self, dt, mag, fid):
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

    def update_plot(self) -> None:
        if self.idx >= self.total:
            self.hud.set_text("ALL CANDIDATES REVIEWED! Decisions saved — press [q] to exit.")
            self.subhud.set_text("")
            self.fig.canvas.draw_idle()
            return

        oid = str(self.oids[self.idx])
        ra = float(self.ra[self.idx])
        dec = float(self.dec[self.idx])
        track = str(self.tracks[self.idx])
        tags = str(self.tags[self.idx])
        fx = {name: float(v) for name, v in zip(FEATURE_NAMES, self.features[self.idx])}
        score = float(self.scores[self.idx])
        score_str = f"%{score * 100:.1f}" if np.isfinite(score) else "N/A"

        track_color = "#ff7b72" if track == "SHADOW" else ("#d2a8ff" if track == "HYBRID" else "#58a6ff")
        cat_status = str(self.catalog_status[self.idx])
        is_novel = cat_status.startswith(NOVEL_LABEL)
        self.hud.set_color("#3fb950" if is_novel else track_color)
        self.hud.set_text(
            f"[{track}] {oid}  |  Weirdness: {score_str}  |  Catalog: {cat_status}  |  ({self.idx + 1}/{self.total})"
        )
        self.subhud.set_text(
            f"Tags: {tags} | RA/Dec: {ra:.4f}, {dec:+.4f} | ndet: {int(self.ndet[self.idx])} | "
            f"Dip: {fx['dip_mag']:+.2f}m ({fx['dip_sigma']:.1f}σ) | Amp: {fx['amp_mag']:.2f}m | "
            f"LC AI: {self.lc_cls[self.idx]}({self.lc_prob[self.idx]*100:.0f}%)"
        )

        # --- Left Panel: Light Curve ---
        self.ax_lc.clear()
        self.ax_lc.set_facecolor("#161b22")
        dt = self.lc_dt[self.idx]
        mag = self.lc_mag[self.idx]
        err = self.lc_err[self.idx]
        fid = self.lc_fid[self.idx]
        sign = self.lc_sign[self.idx]
        valid = np.isfinite(dt) & np.isfinite(mag)

        specs = [
            ((fid == 1) & (sign >= 0) & valid, "o", "#39c5cf", "g (brighter than reference)"),
            ((fid == 1) & (sign < 0) & valid, "v", "#a371f7", "g (fainter than reference)"),
            ((fid == 2) & (sign >= 0) & valid, "o", "#f0883e", "r (brighter than reference)"),
            ((fid == 2) & (sign < 0) & valid, "v", "#ff4d6d", "r (fainter than reference)"),
        ]
        for mask, marker, color, lbl in specs:
            if np.any(mask):
                self.ax_lc.errorbar(
                    dt[mask],
                    mag[mask],
                    yerr=np.clip(err[mask], 0.0, 1.0),
                    fmt=marker,
                    color=color,
                    ms=6.5 if marker == "v" else 5.5,
                    elinewidth=1.0,
                    capsize=2,
                    label=lbl,
                )

        self.ax_lc.invert_yaxis()  # Astronomy convention: smaller mag = brighter (up)
        self.ax_lc.set_title("ZTF Light Curve — magpsf_corr (Up = Brighter | Down = Dimming)", color="#c9d1d9", fontsize=10)
        self.ax_lc.set_xlabel("Days since first detection", color="#8b949e", fontsize=9)
        self.ax_lc.set_ylabel("Apparent magnitude (reference-corrected)", color="#8b949e", fontsize=9)
        self.ax_lc.grid(True, color="#21262d", linestyle="--")
        self.ax_lc.tick_params(colors="#8b949e")
        self.ax_lc.legend(loc="best", facecolor="#0d1117", edgecolor="#30363d", labelcolor="#c9d1d9", fontsize=8)

        # --- Right-Top Panel: g - r Color Evolution ---
        self.ax_col.clear()
        self.ax_col.set_facecolor("#161b22")
        ct, cc = self._compute_paired_color(dt[valid], mag[valid], fid[valid])
        self.ax_col.axhspan(-2.0, 0.0, color="#1f6feb", alpha=0.12)
        self.ax_col.axhspan(0.5, 3.0, color="#da3633", alpha=0.10)
        self.ax_col.axhline(0.0, color="#58a6ff", linestyle=":", lw=1)
        if len(ct) > 0:
            self.ax_col.plot(ct, cc, "s-", color="#79c0ff", ms=5, lw=1.2)
            ylo = min(-0.6, float(np.min(cc)) - 0.25)
            yhi = max(0.8, float(np.max(cc)) + 0.25)
            self.ax_col.set_ylim(ylo, yhi)
        else:
            self.ax_col.text(
                0.5, 0.5, f"No paired g-r epochs\n(Median g-r: {fx['g_minus_r']:+.2f})",
                transform=self.ax_col.transAxes, ha="center", va="center", color="#8b949e", fontsize=9
            )
            self.ax_col.set_ylim(-0.8, 1.0)

        self.ax_col.set_title("Color Evolution (g - r, apparent mag) | < 0 = Blue / Hot", color="#c9d1d9", fontsize=9.5)
        self.ax_col.set_ylabel("g - r (mag)", color="#8b949e", fontsize=8.5)
        self.ax_col.grid(True, color="#21262d", linestyle="--")
        self.ax_col.tick_params(colors="#8b949e")

        # --- Right-Bottom Panel: Weirdness & AI Metrics ---
        self.ax_bar.clear()
        self.ax_bar.set_facecolor("#161b22")
        # Bars are drawn on 0..1, the printed text keeps the real units
        labels = ["Real/Bogus", "LC Entropy", "Dip σ (/10)", "Dip mag (/2)", "Weirdness"]
        w = score if np.isfinite(score) else 0.0
        vals = [fx["rb_median"], fx["lc_entropy"], fx["dip_sigma"] / 10.0, fx["dip_mag"] / 2.0, w]
        texts = [f"{fx['rb_median']:.2f}", f"{fx['lc_entropy']:.2f}", f"{fx['dip_sigma']:.1f}σ",
                 f"{fx['dip_mag']:+.2f} mag", f"{w * 100:.0f}%"]
        vals = [float(np.clip(v, 0.0, 1.0)) for v in vals]
        colors = ["#3fb950", "#d29922", "#f78166", "#a371f7", "#58a6ff"]
        y_pos = np.arange(len(labels))
        self.ax_bar.barh(y_pos, vals, color=colors, height=0.6)
        self.ax_bar.set_yticks(y_pos)
        self.ax_bar.set_yticklabels(labels, color="#c9d1d9", fontsize=8.5)
        self.ax_bar.set_xlim(0.0, 1.05)
        for yp, v, txt in zip(y_pos, vals, texts):
            self.ax_bar.text(min(v + 0.02, 0.85), yp, txt, va="center", color="#c9d1d9", fontsize=8)
        self.ax_bar.set_title("Dip & Classifier Signal Breakdown", color="#c9d1d9", fontsize=9.5)
        self.ax_bar.grid(True, axis="x", color="#21262d", linestyle="--")
        self.ax_bar.tick_params(colors="#8b949e")

        self.fig.canvas.draw_idle()

    def save_snapshot(self) -> None:
        if self.idx >= self.total:
            return
        day = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        snap_dir = os.path.join("journal", day)
        os.makedirs(snap_dir, exist_ok=True)
        oid = str(self.oids[self.idx])
        track = str(self.tracks[self.idx])
        out_path = os.path.join(snap_dir, f"{oid}_{track}.png")
        self.fig.savefig(out_path, dpi=160, facecolor=self.fig.get_facecolor())
        print(f"[SNAP] Grafik kaydedildi -> {out_path}")

    def open_in_browser(self) -> None:
        if self.idx >= self.total:
            return
        oid = str(self.oids[self.idx])
        ra = float(self.ra[self.idx])
        dec = float(self.dec[self.idx])
        urls = [
            f"https://alerce.online/object/{oid}",
            f"https://www.legacysurvey.org/viewer?ra={ra:.6f}&dec={dec:.6f}&layer=ls-dr10&zoom=15",
            f"https://www.wis-tns.org/search?ra={ra:.5f}&decl={dec:.5f}&radius=5&coords_unit=arcsec",
            f"https://www.aavso.org/vsx/index.php?view=results.submit1&coords={ra:.5f}+{dec:+.5f}&size=10&unit=3",
            # Independent second telescope (ASAS-SN, V < ~17) to confirm a ZTF dip before a VSX submission
            f"https://asas-sn.osu.edu/photometry?ra={ra:.5f}&dec={dec:.5f}&radius=0.5",
        ]
        for u in urls:
            webbrowser.open_new_tab(u)
        print(f"[WEB] {oid} tarayicida acildi (ALeRCE + Legacy Survey + TNS + AAVSO VSX + ASAS-SN)")

    def record_decision(self, label: str) -> None:
        if self.idx >= self.total:
            return
        fx = {name: round(float(v), 3) for name, v in zip(FEATURE_NAMES, self.features[self.idx])}
        score = float(self.scores[self.idx]) if np.isfinite(self.scores[self.idx]) else -1.0
        self.decisions[self.idx] = {
            "oid": str(self.oids[self.idx]),
            "decision": label,
            "track": str(self.tracks[self.idx]),
            "tags": str(self.tags[self.idx]),
            "catalog_status": str(self.catalog_status[self.idx]),
            "weirdness_score": round(score, 4),
            "ra": round(float(self.ra[self.idx]), 5),
            "dec": round(float(self.dec[self.idx]), 5),
            **{k: fx[k] for k in ("dip_mag", "dip_sigma", "amp_mag", "g_minus_r", "lc_entropy")},
            "stamp_class": str(self.stamp_cls[self.idx]),
            "lc_class": str(self.lc_cls[self.idx]),
            "source_batch": os.path.basename(self.npz_path),
            "alerce_url": f"https://alerce.online/object/{self.oids[self.idx]}",
        }
        self.idx += 1
        self.update_plot()

    def undo(self) -> None:
        if self.idx <= 0:
            return
        self.idx -= 1
        self.decisions.pop(self.idx, None)
        self.update_plot()

    def save_decisions(self) -> None:
        if not self.decisions:
            return
        batch_name = os.path.basename(self.npz_path)
        for label in ("verified", "rejected", "flagged"):
            rows = [r for r in self.decisions.values() if r["decision"] == label]
            if not rows:
                continue
            csv_path = os.path.join(self.log_dir, f"{label}_candidates.csv")
            new_df = pd.DataFrame(rows)
            if os.path.exists(csv_path) and os.path.getsize(csv_path) > 0:
                old_df = pd.read_csv(csv_path, dtype={"oid": str})
                if "source_batch" in old_df.columns:
                    keep_mask = ~(
                        (old_df["source_batch"] == batch_name)
                        & (old_df["oid"].isin(new_df["oid"]))
                    )
                    old_df = old_df[keep_mask]
                out_df = pd.concat([old_df, new_df], ignore_index=True)
            else:
                out_df = new_df
            out_df.to_csv(csv_path, index=False)
        print(f"Triyaj kararlari kaydedildi ({len(self.decisions)} aday) -> {self.log_dir}/")

    def on_close(self, _event) -> None:
        self.save_decisions()

    def on_key(self, event) -> None:
        if event.key == "right":
            self.record_decision("verified")
        elif event.key == "down":
            self.record_decision("rejected")
        elif event.key == "up":
            self.record_decision("flagged")
        elif event.key == "left":
            self.undo()
        elif event.key == "o":
            self.open_in_browser()
        elif event.key == "s":
            self.save_snapshot()
        elif event.key in ("q", "escape"):
            self.save_decisions()
            plt.close(self.fig)
            sys.exit(0)


def find_latest_npz():
    for pattern in ("journal/oejv_queue/pending_candidates/scored_*.npz", "journal/oejv_queue/pending_candidates/batch_*.npz"):
        files = sorted(glob.glob(pattern))
        if files:
            return files[-1]
    return None


if __name__ == "__main__":
    target_npz = sys.argv[1] if len(sys.argv) >= 2 else find_latest_npz()
    if not target_npz or not os.path.exists(target_npz):
        print("Kullanim: python triage.py [journal/oejv_queue/pending_candidates/scored_sunday_xxx.npz]")
        print("journal/oejv_queue/pending_candidates/ icinde henuz paket bulunamadi.")
        sys.exit(1)
    ZTFWeirdTriage(target_npz)
    plt.show()
