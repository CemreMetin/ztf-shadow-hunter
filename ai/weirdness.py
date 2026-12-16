"""Combine recent nightly .npz batches and score them with IsolationForest + domain weirdness.

Usage:
    python -m ai.weirdness                  # Merge & score last 7 days of batches
    python -m ai.weirdness --days 14        # Merge & score last 14 days
    python -m ai.weirdness path/to/batch.npz
"""

import argparse
import glob
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import RobustScaler

from pipeline.catalog import NOVEL_LABEL
from pipeline.features import FEATURE_NAMES

PENDING_DIR = Path("journal/oejv_queue/pending_candidates")
MIN_NDET = 10
# Below this many v2 candidates an outlier model has nothing to learn from: rank by domain score only
MIN_IF_SAMPLES = 100
# Shape-only features: timespan / rb_median / neg_frac would just reward short or artifact-ridden data
IF_FEATURES = ["dip_mag", "dip_sigma", "amp_mag", "rise_slope", "fade_slope", "g_minus_r", "color_drift", "lc_entropy"]


def _col(features: np.ndarray, name: str) -> np.ndarray:
    return features[:, FEATURE_NAMES.index(name)]


def compute_domain_weirdness(
    features: np.ndarray,
    tracks: np.ndarray,
    catalog_status: np.ndarray = None,
) -> np.ndarray:
    """0..1 domain score on a fixed, week-independent scale: 1 - exp(-raw), so it never saturates.

    raw adds up: dip depth in units of 0.75 mag, lc_entropy above 0.80 in units of 0.10,
    +0.3 for HYBRID and +0.3 for no VSX/TNS match. Examples: 0.5 mag dip -> 0.49, 1 mag -> 0.74, 2 mag -> 0.93.
    """
    dip = np.clip(_col(features, "dip_mag"), 0.0, None)
    entropy = _col(features, "lc_entropy")
    raw = dip / 0.75 + np.clip(entropy - 0.80, 0.0, None) / 0.10
    raw = raw + np.where(tracks == "HYBRID", 0.3, 0.0)
    if catalog_status is not None:
        raw = raw + np.where(np.char.startswith(catalog_status.astype(str), NOVEL_LABEL), 0.3, 0.0)

    # Slight weighting by real/bogus quality so crisp real signals rank above noisy ones
    quality = 0.75 + 0.25 * np.clip(_col(features, "rb_median"), 0.0, 1.0)
    return ((1.0 - np.exp(-raw)) * quality).astype(np.float32)


def compute_isolation_score(features: np.ndarray) -> np.ndarray:
    """Isolation Forest anomaly score on shape features, on the forest's own absolute scale.

    -score_samples is ~0.5 for ordinary points and approaches 1 for clear outliers; it is mapped
    with fixed constants (0.45 -> 0, 0.75 -> 1) instead of per-week min-max so weeks stay comparable.
    """
    n = features.shape[0]
    if n < MIN_IF_SAMPLES:
        return np.full(n, 0.5, dtype=np.float32)

    cols = np.column_stack([_col(features, name) for name in IF_FEATURES])
    clean = np.nan_to_num(cols, nan=0.0, posinf=0.0, neginf=0.0)
    scaled = RobustScaler().fit_transform(clean)
    iso = IsolationForest(n_estimators=200, contamination="auto", random_state=42).fit(scaled)
    raw = -iso.score_samples(scaled)
    return np.clip((raw - 0.45) / 0.30, 0.0, 1.0).astype(np.float32)


def load_and_merge_batches(paths: List[Path]) -> Dict[str, np.ndarray]:
    """Merge multiple batch_*.npz files and deduplicate by OID (keeping latest)."""
    merged_lists: Dict[str, List[np.ndarray]] = {}
    feature_names = None

    for p in paths:
        data = np.load(p, allow_pickle=True)
        if "oids" not in data or len(data["oids"]) == 0:
            continue
        if list(data["feature_names"]) != FEATURE_NAMES:
            print(f"[SKIP] {p.name}: eski ozellik seti (fark-goruntusu parlakligi), yeniden taranacak.")
            continue
        if feature_names is None and "feature_names" in data:
            feature_names = data["feature_names"]
        for k in data.files:
            if k == "feature_names":
                continue
            merged_lists.setdefault(k, []).append(data[k])

    if not merged_lists:
        return {}

    merged = {k: np.concatenate(v, axis=0) for k, v in merged_lists.items()}

    # Deduplicate by oid (keep last occurrence)
    oids = merged["oids"]
    seen_pos: Dict[str, int] = {}
    for i, oid in enumerate(oids):
        seen_pos[str(oid)] = i
    keep_idx = np.array(sorted(seen_pos.values()), dtype=np.int64)

    result = {k: v[keep_idx] for k, v in merged.items()}
    if feature_names is not None:
        result["feature_names"] = feature_names
    return result


def score_batches(batch_paths: List[Path], output_path: Path) -> Path:
    data = load_and_merge_batches(batch_paths)
    if data:
        keep = data["ndet"] >= MIN_NDET
        data = {k: (v if k == "feature_names" else v[keep]) for k, v in data.items()}
    if not data or len(data.get("oids", [])) == 0:
        raise RuntimeError("Skorlanacak aday bulunamadi.")

    features = data["features"].astype(np.float32)
    tracks = data["tracks"]
    catalog_status = data["catalog_status"] if "catalog_status" in data else None

    domain_scores = compute_domain_weirdness(features, tracks, catalog_status)
    iso_scores = compute_isolation_score(features)

    # Blend: 65% physical/AI domain weirdness + 35% unsupervised IsolationForest outlier score
    if len(features) >= MIN_IF_SAMPLES:
        weirdness = (0.65 * domain_scores + 0.35 * iso_scores).astype(np.float32)
    else:
        weirdness = domain_scores

    # Sort descending by weirdness score so the strangest objects appear first in triage.py
    order = np.argsort(-weirdness)
    sorted_data: Dict[str, np.ndarray] = {}
    for k, v in data.items():
        if k == "feature_names":
            sorted_data[k] = v
        else:
            sorted_data[k] = v[order]

    sorted_data["weirdness_scores"] = weirdness[order]
    sorted_data["domain_scores"] = domain_scores[order]
    sorted_data["iso_scores"] = iso_scores[order]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_path, **sorted_data)
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Score ZTF Shadow & Blindspot candidates for Sunday triage.")
    parser.add_argument("batch", nargs="?", help="Optional single .npz file to score")
    parser.add_argument("--days", type=int, default=14, help="How many latest batch_*.npz files to merge (default: 14, two runs a day)")
    args = parser.parse_args()

    if args.batch:
        paths = [Path(args.batch)]
    else:
        found = sorted(Path(p) for p in glob.glob(str(PENDING_DIR / "batch_*.npz")))
        paths = found[-args.days :]

    if not paths:
        print(f"{PENDING_DIR} icinde batch_*.npz dosyasi bulunamadi. Once `git -C journal/oejv_queue pull` veya worker calistir.")
        return

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d")
    out_path = PENDING_DIR / f"scored_sunday_{stamp}.npz"
    saved = score_batches(paths, out_path)

    scored = np.load(saved, allow_pickle=True)
    n = len(scored["oids"])
    top_oid = scored["oids"][0]
    top_score = float(scored["weirdness_scores"][0]) * 100.0
    print(f"[OK] {len(paths)} gece paketi birlestirildi -> {n} benzersiz aday skorlandi.")
    print(f"[TOP] En tuhaf aday: {top_oid} (Weirdness: %{top_score:.1f}) -> {saved}")
    print("Simdi Pazar triyajini baslat: python triage.py")


if __name__ == "__main__":
    main()
