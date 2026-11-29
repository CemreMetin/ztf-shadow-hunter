"""Recall + false-positive benchmark for the SHADOW dimming detector (live ALeRCE data).

Positives: 12 known dimming stars from AAVSO VSX (types RCB, UXOR, NL/VY; Dec > -25, max 12.5-16.5 mag),
the first 4 per type in VSX order that have >= 100 ZTF detections (selected 2026-11-29).
Recall is measured on the PHYSICAL detector only, without catalog vetos ("if these stars were not in
any catalog, would the dip rule catch them?"): each light curve is replayed night by night as if that
night were today, and the dip rule must fire on at least one night.

Negatives: known traps, measured end to end (quality vetos + catalog stage). A negative is a false
positive if it would land on the Sunday list as any candidate on any replayed night.

Usage:
    python scripts/benchmark_recall.py
"""

import sys
from collections import Counter
from pathlib import Path
from typing import Iterator, Optional, Tuple

import numpy as np
import pandas as pd
from alerce.core import Alerce
from astropy.time import Time

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pipeline.features import FEATURE_NAMES, extract_features_and_pack  # noqa: E402
from pipeline.vetos import DIP_MIN_MAG, DIP_MIN_SIGMA, evaluate_candidate  # noqa: E402
from pipeline.worker import catalog_verdict  # noqa: E402

POSITIVES = [
    ("ZTF18abuiqwo", "HH Per", "RCB"),
    ("ZTF17aaaaebw", "ASASSN-V J053213.93+340601.4", "RCB"),
    ("ZTF18abhjrcf", "ZTF18abhjrcf", "RCB"),
    ("ZTF18abayiax", "IRAS 18551+1345", "RCB"),
    ("ZTF18abxiitq", "V0477 Aur", "UXOR"),
    ("ZTF18acszyta", "V0963 Mon", "UXOR"),
    ("ZTF18abvtuhx", "AISV-ID J89.2383+27.764", "UXOR"),
    ("ZTF23aaoiamn", "VSSP J021637.27+552417.9", "UXOR"),
    ("ZTF18abimesz", "HV And", "NL/VY"),
    ("ZTF18acgpdgn", "WX Ari", "NL/VY"),
    ("ZTF17aadnmap", "KR Aur", "NL/VY"),
    ("ZTF18aabiptl", "MP Gem", "NL/VY"),
]

NEGATIVES = [
    ("ZTF18acydpej", "Gaia 1009 mas/yr star", "high proper motion"),
    ("ZTF18admsrkt", "SN 2018ebw", "SN light in reference"),
    ("ZTF18adnhifl", "AT 2018frw", "transient light in reference"),
    ("ZTF22aazpvlc", "US 3297", "quasar"),
    ("ZTF19aaoxfyk", "LBQS 1030-0050", "quasar"),
    ("ZTF19adboaxd", "flat star", "always fainter than reference"),
    ("ZTF18acrkbug", "flat star", "always fainter than reference"),
    ("ZTF18adapepa", "broken correction", "bad reference correction"),
    ("ZTF18acctlwa", "CSS_J040602.9+325124", "known eclipsing binary"),
    ("ZTF17aaafglk", "ASASSN-15bu", "known dwarf nova"),
]


def replay(det_df: pd.DataFrame, prob_df: pd.DataFrame) -> Iterator[Tuple[float, dict]]:
    """Yield (night_mjd, packed) using only detections up to and including each observing night."""
    for night in np.unique(np.floor(det_df["mjd"].to_numpy())):
        packed = extract_features_and_pack(det_df[det_df["mjd"] < night + 1], prob_df)
        if packed is not None:
            yield float(night), packed


def fx_of(packed: dict) -> dict:
    return {name: float(v) for name, v in zip(FEATURE_NAMES, packed["features"])}


def iso_date(mjd: Optional[float]) -> str:
    return Time(mjd, format="mjd").iso[:10] if mjd is not None else "-"


def run_positives(client: Alerce) -> Tuple[int, int]:
    print("\n== POZITIF SET (fiziksel dedektor, katalog vetosu yok) ==")
    print(f"{'oid':14s} {'tip':6s} {'ad':30s} {'gece':>5s} {'ates':>5s} {'max_dip':>8s} {'max_sig':>8s}  ilk ates")
    fired_total = dipped_total = 0
    for oid, name, vtype in POSITIVES:
        det = client.query_detections(oid, format="pandas")
        prob = client.query_probabilities(oid, format="pandas")
        nights = fired = 0
        first_fire = None
        max_dip = max_sig = 0.0
        for night, packed in replay(det, prob):
            fx = fx_of(packed)
            nights += 1
            max_dip, max_sig = max(max_dip, fx["dip_mag"]), max(max_sig, fx["dip_sigma"])
            if fx["dip_mag"] >= DIP_MIN_MAG and fx["dip_sigma"] >= DIP_MIN_SIGMA:
                fired += 1
                first_fire = first_fire or night
        fired_total += fired > 0
        dipped_total += max_dip >= DIP_MIN_MAG
        print(f"{oid:14s} {vtype:6s} {name[:30]:30s} {nights:5d} {fired:5d} {max_dip:+8.2f} {max_sig:8.1f}  {iso_date(first_fire)}")
    print(f"\n0.5 mag'lik bir dusus ZTF verisinde hic gorulen: {dipped_total}/{len(POSITIVES)}")
    return fired_total, len(POSITIVES)


def run_negatives(client: Alerce) -> Tuple[int, int]:
    print("\n== NEGATIF SET (uctan uca: kalite vetolari + katalog asamasi) ==")
    rejected = 0
    for oid, name, trap in NEGATIVES:
        det = client.query_detections(oid, format="pandas")
        prob = client.query_probabilities(oid, format="pandas")
        reasons: Counter = Counter()
        last_track = None
        for _, packed in replay(det, prob):
            verdict, label, _ = evaluate_candidate(packed)
            if verdict == "CANDIDATE":
                last_track = label
            else:
                reasons[label] += 1
        if last_track is None:
            outcome = f"elendi: {reasons.most_common(1)[0][0] if reasons else 'no_corrected_baseline'}"
            ok = True
        else:
            verdict, reason, status, _ = catalog_verdict(last_track, float(det["ra"].mean()), float(det["dec"].mean()))
            ok = verdict != "CANDIDATE"
            outcome = f"{'elendi' if ok else 'YANLIS POZITIF'} ({last_track} -> {verdict} {reason})"
        rejected += ok
        print(f"{oid:14s} {trap:30s} {name[:24]:24s} {outcome}")
    return rejected, len(NEGATIVES)


def main() -> None:
    client = Alerce()
    hits, n_pos = run_positives(client)
    rejected, n_neg = run_negatives(client)
    print("\n==============================")
    print(f"Recall                    = {hits}/{n_pos}")
    print(f"False Positive Rejection  = {rejected}/{n_neg}")
    print(f"Esikler: dip >= {DIP_MIN_MAG} mag ve >= {DIP_MIN_SIGMA} sigma, son 30 gun, en az 2 nokta")


if __name__ == "__main__":
    main()
