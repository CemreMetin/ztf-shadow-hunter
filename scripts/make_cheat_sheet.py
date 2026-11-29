"""Generate a visual dark-mode cheat sheet explaining how to read ZTF light curves in triage.py."""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np


def build_cheat_sheet(out_path: str = "triage_cheat_sheet.png") -> Path:
    rng = np.random.default_rng(42)
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), facecolor="#0d1117")
    fig.suptitle(
        "ZTF Shadow & Blindspot — Sunday Triage Light Curve Cheat Sheet",
        color="#e6edf3",
        fontsize=14,
        fontweight="bold",
        y=0.97,
    )

    t = np.linspace(0, 30, 18)

    # 1. Shadow Dipper (KEEP!): recent faint state well below the reference-image brightness
    ax = axes[0, 0]
    ax.set_facecolor("#161b22")
    ref_g, ref_r = 16.0, 15.6
    bump = 1.3 * np.exp(-0.5 * ((t - 22) / 3.2) ** 2)
    g_dip = ref_g + 0.15 * np.sin(t / 2.0) + bump + rng.normal(0, 0.04, size=len(t))
    r_dip = ref_r + 0.12 * np.sin(t / 2.0) + 0.85 * bump + rng.normal(0, 0.04, size=len(t))
    for mag, ref, col, band in ((g_dip, ref_g, "#a371f7", "g"), (r_dip, ref_r, "#ff4d6d", "r")):
        fainter = mag > ref
        ax.plot(t[fainter], mag[fainter], "v", color=col, ms=7, label=f"{band} fainter than reference")
        ax.plot(t[~fainter], mag[~fainter], "o", color=col, ms=5, alpha=0.7)
        ax.axhline(ref, color=col, ls="--", lw=1, alpha=0.6)
    ax.invert_yaxis()
    ax.set_title("[VERIFY / FLAG] SHADOW DIPPER (Real Dimming Star)", color="#a371f7", fontsize=10.5, fontweight="bold")
    ax.text(
        0.03, 0.06,
        "Dashed = brightness in the reference image (the star's usual level).\n"
        "Recent points >= 0.5 mag AND >= 3 sigma below it = SHADOW_DIP.",
        transform=ax.transAxes, color="#c9d1d9", fontsize=8.5,
        bbox=dict(facecolor="#0d1117", edgecolor="#30363d"),
    )

    # 2. Reference trap (REJECT!): constantly "fainter than reference" but flat in real brightness
    ax = axes[0, 1]
    ax.set_facecolor("#161b22")
    ref_bright = 15.2
    g_flat = 16.4 + rng.normal(0, 0.03, size=len(t))
    r_flat = 15.9 + rng.normal(0, 0.03, size=len(t))
    ax.plot(t, g_flat, "v", color="#a371f7", ms=6, label="g (every point fainter than reference)")
    ax.plot(t, r_flat, "v", color="#ff4d6d", ms=6, label="r")
    ax.axhline(ref_bright, color="#8b949e", ls="--", lw=1)
    ax.invert_yaxis()
    ax.set_title("[REJECT] Reference Trap (old SN / moving star)", color="#f85149", fontsize=10.5, fontweight="bold")
    ax.text(
        0.03, 0.45,
        "Flat apparent magnitude, yet always below a bright reference.\n"
        "Reference shot while an old SN was on, or a fast star moved away.",
        transform=ax.transAxes, color="#c9d1d9", fontsize=8.5,
        bbox=dict(facecolor="#0d1117", edgecolor="#30363d"),
    )

    # 3. Textbook Supernova (Boring / Already Reported)
    ax = axes[1, 0]
    ax.set_facecolor("#161b22")
    r_sn = 19.5 - 2.0 * np.exp(-((t - 8) ** 2) / 90.0) + rng.normal(0, 0.05, size=len(t))
    g_sn = r_sn + np.linspace(-0.1, 1.1, len(t)) + rng.normal(0, 0.05, size=len(t))
    ax.plot(t, g_sn, "o-", color="#39c5cf", ms=5.5, label="g (cools/fades fast)")
    ax.plot(t, r_sn, "o-", color="#f0883e", ms=5.5, label="r (fades slower)")
    ax.invert_yaxis()
    ax.set_title("[REJECT / ALREADY REPORTED] Textbook Supernova", color="#d29922", fontsize=10.5, fontweight="bold")
    ax.text(
        0.03, 0.08,
        "Classic bell curve + rapid reddening (g - r increases).\nSurvey bots report these to TNS within hours.",
        transform=ax.transAxes, color="#c9d1d9", fontsize=8.5,
        bbox=dict(facecolor="#0d1117", edgecolor="#30363d"),
    )

    # 4. Artifact / Bogus / Noise (REJECT!)
    ax = axes[1, 1]
    ax.set_facecolor("#161b22")
    noise_g = 19.0 + rng.normal(0, 0.65, size=len(t))
    noise_r = 19.0 + rng.normal(0, 0.65, size=len(t))
    ax.plot(t, noise_g, "o", color="#39c5cf", ms=5, label="g scattered")
    ax.plot(t, noise_r, "o", color="#f0883e", ms=5, label="r scattered")
    ax.invert_yaxis()
    ax.set_title("[REJECT] Sensor Noise / Artifact", color="#f85149", fontsize=10.5, fontweight="bold")
    ax.text(
        0.03, 0.08,
        "No coherent curve, random jumps across epochs.\nPress [o] to inspect ALeRCE stamps for streaks/cosmic rays.",
        transform=ax.transAxes, color="#c9d1d9", fontsize=8.5,
        bbox=dict(facecolor="#0d1117", edgecolor="#30363d"),
    )

    for ax in axes.flat:
        ax.grid(True, color="#21262d", linestyle="--")
        ax.tick_params(colors="#8b949e")
        ax.set_xlabel("Days since first alert", color="#8b949e", fontsize=8.5)
        ax.set_ylabel("Apparent magnitude (magpsf_corr)", color="#8b949e", fontsize=8.5)
        ax.legend(loc="upper right", facecolor="#0d1117", edgecolor="#30363d", labelcolor="#c9d1d9", fontsize=8)

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    path = Path(out_path)
    fig.savefig(path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    return path


if __name__ == "__main__":
    saved = build_cheat_sheet()
    print(f"[OK] Cheat sheet generated -> {saved}")
