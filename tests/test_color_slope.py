"""Acceptance and null tests of deep_vet.color_slope. Limits were fixed on 2026-12-31 before the first run.

Synthetic dips are added to 22 real, constant ZTF DR24 field stars (tests/data/quiet_stars.npz, none of them a candidate),
so the cadence, the field offsets and the baseline noise are real. A faded point gets the extra noise of a fainter star.

Usage: python tests/test_color_slope.py   (also runs under pytest)
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from scripts.deep_vet import COLOR_MIN_PAIRS, G_CENSOR_MAG, color_slope  # noqa: E402

CENSORED = "CENSORED / UNCONSTRAINED"
MEASURED = ("GREY_CONSISTENT", "REDDENING", "BLUEING")
N_TRIALS = 3000


def stars():
    z = np.load(Path(__file__).resolve().parent / "data" / "quiet_stars.npz")
    for i in range(sum(k.endswith("_t") for k in z.files)):
        v, bf = z[f"s{i}_v"].astype(float), z[f"s{i}_bf"]
        yield pd.DataFrame({"bjd": z[f"s{i}_t"], "mag": v[:, 0], "err": v[:, 1],
                            "band": np.where(bf[:, 0] == 1, "zg", "zr"), "field": bf[:, 1]})


def inject(df, center, width, depth_r, slope, rng, limit=20.8):
    """Gaussian dip of FWHM width; g points fainter than the ZTF limit vanish, as they do in the data release."""
    d = depth_r * np.exp(-0.5 * ((df["bjd"] - center) / (width / 2.355)) ** 2) * np.where(df["band"] == "zg", slope, 1.0)
    err = df["err"] * 10 ** (0.4 * d)
    mag = df["mag"] + d + rng.normal(0, 1, len(df)) * np.sqrt(err ** 2 - df["err"] ** 2)
    out = df.assign(mag=mag, err=err)
    return out[(out["band"] == "zr") | (out["mag"] < limit)]


def run(slope, seed, n=N_TRIALS):
    """Fits of n random dips: 10-60 d wide, 0.2-1.0 mag deep in r, anywhere in the light curve."""
    rng, pool, res = np.random.default_rng(seed), list(stars()), []
    for _ in range(n):
        df = pool[rng.integers(len(pool))]
        center = rng.uniform(df["bjd"].min(), df["bjd"].max())
        res.append(color_slope(inject(df, center, rng.uniform(10, 60), rng.uniform(0.2, 1.0), slope, rng), center))
    return res


def summary(res, slope):
    fits = [r for r in res if r["verdict"] in MEASURED]
    pull = np.array([(r["slope"] - slope) / r["slope_err"] for r in fits])
    return {"trials": len(res), "measured": len(fits), "censored": sum(r["verdict"] == CENSORED for r in res),
            "too_few_pairs": sum(r["verdict"] == "INSUFFICIENT_COLOR_PAIRS" for r in res),
            "within_2sigma": float(np.mean(np.abs(pull) <= 2)), "median_pull": float(np.median(pull)),
            "median_error": float(np.median([r["slope_err"] for r in fits])),
            "reddening": sum(r["verdict"] == "REDDENING" for r in fits), "blueing": sum(r["verdict"] == "BLUEING" for r in fits)}


def test_grey_recovery_and_null():
    s = summary(run(1.0, 1), 1.0)
    print("grey 1.0 ", s)
    assert s["measured"] >= 300 and s["within_2sigma"] >= 0.90, s
    assert (s["reddening"] + s["blueing"]) / s["measured"] <= 0.01, s


def test_dusty_recovery():
    s = summary(run(1.4, 2), 1.4)
    print("dusty 1.4", s)
    assert s["measured"] >= 300 and s["within_2sigma"] >= 0.90, s
    assert s["blueing"] == 0, s


def test_censoring():
    """Every dip whose true g minimum is fainter than the limit must give CENSORED, for grey and dusty dips alike."""
    rng, pool = np.random.default_rng(3), list(stars())
    verdicts = []
    for _ in range(1000):
        df = pool[rng.integers(len(pool))]
        slope, base = rng.choice([1.0, 1.4]), df.loc[df["band"] == "zg", "mag"].median()
        depth = (G_CENSOR_MAG + rng.uniform(0.1, 1.5) - base) / slope
        r_nights = df.loc[df["band"] == "zr", "bjd"].to_numpy()
        center = rng.choice(r_nights)  # an r night at the minimum: without one nothing shows how deep the dip was
        verdicts.append(color_slope(inject(df, center, rng.uniform(10, 60), depth, slope, rng), center)["verdict"])
    counts = {v: verdicts.count(v) for v in sorted(set(verdicts))}
    print("censored ", counts)
    assert "BLUEING" not in counts, counts
    assert counts == {CENSORED: 1000}, counts


def test_pair_gate():
    df = next(stars())
    center = float(df["bjd"].median())
    rng = np.random.default_rng(4)
    dip = inject(df, center, 40, 0.5, 1.4, rng)
    full = color_slope(dip, center)
    assert full["verdict"] in MEASURED and full["n_pairs"] >= COLOR_MIN_PAIRS, full
    inside = (dip["bjd"] - center).abs() <= 30
    night = np.floor(dip["bjd"] - 0.5)
    few = dip[~inside | night.isin(np.unique(night[inside])[::8][:4])]
    r = color_slope(few, center)
    assert r["n_pairs"] < COLOR_MIN_PAIRS and r["verdict"] not in MEASURED and r["slope"] is None, r
    # g and r of the same nights but different fields are not pairs
    apart = dip[(dip["band"] == "zr") == (dip["field"] == dip["field"].mode()[0])]
    r = color_slope(apart, center)
    assert r["n_pairs"] == 0 and r["verdict"] not in MEASURED, r
    print("pair gate OK (", full["n_pairs"], "pairs measured, < 5 pairs and split fields refused )")


if __name__ == "__main__":
    failed = 0
    for name, test in [(k, v) for k, v in list(globals().items()) if k.startswith("test_")]:
        try:
            test()
            print("PASS", name, flush=True)
        except AssertionError as exc:
            failed += 1
            print("FAIL", name, exc, flush=True)
    sys.exit(bool(failed))
