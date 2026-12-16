"""Nightly GitHub Actions worker for ZTF Shadow & Blindspot Hunter.

Pulls recently active ZTF variable stars (YSO, Periodic-Other, CV/Nova) from ALeRCE and keeps:
  1. SHADOW    : recent apparent-magnitude drop below the star's own baseline (dippers)
  2. BLINDSPOT : light curves the ALeRCE lc_classifier is genuinely confused by (high entropy)
Supernova pools are parked on purpose: a weekly review can never win the TNS discovery race.

Saves compact .npz vectors to journal/oejv_queue/pending_candidates/ (a private repo: they name candidates) and byproduct CSVs to data/.
"""

import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from alerce.core import Alerce
from astropy.time import Time

from pipeline.catalog import HIGH_PM_MASYR, NOVEL_LABEL, check_catalogs, known_byproduct_kind, service_health_lines
from pipeline.features import FEATURE_NAMES, extract_features_and_pack
from pipeline.vetos import evaluate_candidate

SEEN_FILE = Path("data/seen_oids.json")
BYPRODUCT_CSV = {
    "eclipsing_binary": Path("data/known_eclipsing_binaries.csv"),
    "cataclysmic_variable": Path("data/known_cataclysmic_variables.csv"),
    "agn_flare": Path("data/agn_flares.csv"),
}
OUT_DIR = Path("journal/oejv_queue/pending_candidates")

LOOKBACK_DAYS = int(os.environ.get("ZTF_LOOKBACK_DAYS", "14"))
MAX_PER_QUERY = int(os.environ.get("ZTF_MAX_PER_QUERY", "400"))
MAX_CANDIDATES_PER_NIGHT = int(os.environ.get("ZTF_MAX_CANDIDATES", "60"))
# Stop scanning in time to save the batch; the workflow timeout must stay above this
SCAN_BUDGET_S = 60.0 * float(os.environ.get("ZTF_SCAN_BUDGET_MIN", "45"))
RESCAN_DAYS = 30.0


def load_seen() -> Dict[str, float]:
    """{oid: last_scanned_mjd}."""
    if not SEEN_FILE.exists():
        return {}
    try:
        data = json.loads(SEEN_FILE.read_text(encoding="utf-8"))
    except Exception:
        return {}
    if isinstance(data, dict):
        return {str(k): float(v) for k, v in data.items()}
    if isinstance(data, list):
        # Legacy list was scored on difference magnitudes; MJD 0 makes those objects due for a rescan
        return {str(oid): 0.0 for oid in data}
    return {}


def save_seen(seen: Dict[str, float], mjd_now: float) -> None:
    """Keep only objects still inside the rescan window; older ones are due again anyway."""
    SEEN_FILE.parent.mkdir(parents=True, exist_ok=True)
    recent = {oid: mjd for oid, mjd in seen.items() if mjd_now - mjd < RESCAN_DAYS}
    SEEN_FILE.write_text(json.dumps(recent, indent=1, sort_keys=True), encoding="utf-8")


def append_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    new_df = pd.DataFrame(rows)
    if path.exists() and path.stat().st_size > 0:
        old_df = pd.read_csv(path, dtype={"oid": str})
        merged = pd.concat([old_df, new_df], ignore_index=True).drop_duplicates(subset=["oid"], keep="last")
    else:
        merged = new_df
    merged.to_csv(path, index=False)


def safe_query_objects(client: Alerce, **kwargs: Any) -> pd.DataFrame:
    for attempt in range(1, 4):
        try:
            df = client.query_objects(format="pandas", **kwargs)
            return df if df is not None else pd.DataFrame()
        except Exception as exc:
            print(f"[WARN] query_objects deneme {attempt} hatasi ({kwargs.get('class_name')}): {exc}")
            if attempt < 3:
                time.sleep(2 ** attempt)
    return pd.DataFrame()


def class_page_count(client: Alerce, query: Dict[str, Any]) -> int:
    """Pages available for this query (1 if the count fails, i.e. the newest slice only)."""
    try:
        total = int(client.query_objects(format="json", count=True, **{**query, "page_size": 1})["total"])
    except Exception as exc:
        print(f"[WARN] {query.get('class_name')} sayimi alinamadi: {exc}")
        return 1
    return max(1, -(-total // int(query["page_size"])))


def harvest_candidate_pool(client: Alerce, mjd_now: float) -> pd.DataFrame:
    """Gather recently active ZTF variable stars from ALeRCE."""
    mjd_start = mjd_now - LOOKBACK_DAYS
    frames: List[pd.DataFrame] = []
    slot = int(mjd_now * 2)  # half-day: the morning and evening runs draw different pages
    rng = np.random.default_rng(slot)

    # Active variable stars with a real history (>= 10 detections) to build a baseline from
    for cls_name in ("YSO", "Periodic-Other", "CV/Nova"):
        query = dict(
            classifier="lc_classifier",
            class_name=cls_name,
            ndet=[10, 3000],
            lastmjd=[mjd_start, mjd_now],
            order_by="lastmjd",
            order_mode="DESC",
            page_size=MAX_PER_QUERY,
        )
        # Tens of thousands are active per class: a slot-seeded random page reaches the whole pool,
        # not just the same newest slice every night
        page = int(rng.integers(1, class_page_count(client, query) + 1))
        df = safe_query_objects(client, page=page, **query)
        if df.empty and page > 1:
            df = safe_query_objects(client, page=1, **query)
        print(f"[INFO] {cls_name}: sayfa {page}, {len(df)} nesne")
        frames.append(df)

    non_empty = [f for f in frames if not f.empty and "oid" in f.columns]
    if not non_empty:
        return pd.DataFrame()

    combined = pd.concat(non_empty, ignore_index=True)
    combined = combined.drop_duplicates(subset=["oid"])
    # Shuffle deterministically by slot so the class pools are sampled evenly
    combined = combined.sample(frac=1.0, random_state=slot).reset_index(drop=True)
    return combined


def catalog_verdict(track: str, ra: float, dec: float) -> Tuple[str, str, str, bool]:
    """Catalog stage for an evaluated candidate: (verdict, reason_or_kind, catalog_status, novel).

    verdict is "REJECT" (reason), "BYPRODUCT" (kind) or "CANDIDATE" (track).
    """
    cat = check_catalogs(ra, dec)
    status = str(cat["status"])
    if cat["pm_masyr"] > HIGH_PM_MASYR:
        # Nearby fast star: it drifts off its reference position and fakes a "dimming" residual
        return "REJECT", "high_proper_motion", status, False
    # Known dwarf novae, eclipsing binaries and quasars are explained already: keep them as datasets
    known_kind = known_byproduct_kind(status)
    if known_kind:
        return "BYPRODUCT", known_kind, status, False
    # A "dip" below the reference of a TNS transient means the reference was built while it was still bright
    if track in ("SHADOW", "HYBRID") and "TNS:" in status:
        return "REJECT", "transient_reference", status, False
    return "CANDIDATE", track, status, bool(cat["novel"])


def run_nightly_worker() -> None:
    client = Alerce()
    seen = load_seen()
    mjd_now = float(Time(datetime.now(timezone.utc)).mjd)

    print(f"[INFO] ZTF Shadow & Blindspot gece taramasi basliyor (MJD={mjd_now:.2f}, seen={len(seen)})")
    pool = harvest_candidate_pool(client, mjd_now)
    if pool.empty:
        print("[WARN] ALeRCE havuzu bos dondu; bu gece cikti uretilmedi.")
        return

    print(f"[INFO] Toplam benzersiz havuz: {len(pool)} nesne")

    t0 = time.monotonic()
    kept: List[Dict[str, Any]] = []
    byproducts: Dict[str, List[Dict[str, Any]]] = {kind: [] for kind in BYPRODUCT_CSV}
    n_scanned = 0
    n_fetch_failed = 0
    rejected_counts: Dict[str, int] = {}

    for _, row in pool.iterrows():
        if len(kept) >= MAX_CANDIDATES_PER_NIGHT:
            break
        if time.monotonic() - t0 > SCAN_BUDGET_S:
            print(f"[INFO] Tarama butcesi doldu ({SCAN_BUDGET_S / 60:.0f} dk); kalanlar sonraki gecelere.")
            break

        oid = str(row["oid"])
        if mjd_now - seen.get(oid, float("-inf")) < RESCAN_DAYS:
            continue

        ra = float(row.get("meanra", np.nan))
        dec = float(row.get("meandec", np.nan))

        try:
            det_df = client.query_detections(oid, format="pandas")
            prob_df = client.query_probabilities(oid, format="pandas")
        except Exception as exc:
            print(f"[WARN] {oid} veri cekilemedi: {exc}")
            n_fetch_failed += 1
            continue
        # Only mark as scanned after both queries succeeded, so network failures are retried
        seen[oid] = mjd_now
        n_scanned += 1

        packed = extract_features_and_pack(det_df, prob_df)
        if packed is None:
            rejected_counts["no_corrected_baseline"] = rejected_counts.get("no_corrected_baseline", 0) + 1
            continue

        verdict, label, tags = evaluate_candidate(packed)

        if verdict == "REJECT":
            rejected_counts[label] = rejected_counts.get(label, 0) + 1
            continue

        def byproduct_row(catalog_status: str = "") -> Dict[str, Any]:
            return {
                "oid": oid,
                "ra": round(ra, 5),
                "dec": round(dec, 5),
                "ndet": packed["ndet"],
                "lc_class": packed["lc_top_class"],
                "lc_prob": round(packed["lc_top_prob"], 3),
                "amp_mag": round(float(packed["features"][FEATURE_NAMES.index("amp_mag")]), 3),
                "dip_mag": round(float(packed["features"][FEATURE_NAMES.index("dip_mag")]), 3),
                "catalog_status": catalog_status,
                "discovered_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
            }

        if verdict == "BYPRODUCT":
            byproducts[label].append(byproduct_row())
            continue

        cat_verdict, reason, catalog_status, novel = catalog_verdict(label, ra, dec)
        if cat_verdict == "REJECT":
            rejected_counts[reason] = rejected_counts.get(reason, 0) + 1
            continue
        if cat_verdict == "BYPRODUCT":
            byproducts[reason].append(byproduct_row(catalog_status))
            continue
        if novel:
            tags = list(tags) + [NOVEL_LABEL]

        kept.append(
            {
                "oid": oid,
                "ra": ra,
                "dec": dec,
                "track": label,
                "tags": ",".join(tags),
                "catalog_status": catalog_status,
                **packed,
            }
        )

    # Save byproducts
    for kind, rows in byproducts.items():
        append_csv(BYPRODUCT_CSV[kind], rows)

    # Save compact .npz batch for local AI scoring & Sunday triage
    if kept:
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H")
        out_path = OUT_DIR / f"batch_{stamp}.npz"

        np.savez_compressed(
            out_path,
            oids=np.array([k["oid"] for k in kept], dtype=object),
            ra=np.array([k["ra"] for k in kept], dtype=np.float64),
            dec=np.array([k["dec"] for k in kept], dtype=np.float64),
            tracks=np.array([k["track"] for k in kept], dtype=object),
            tags=np.array([k["tags"] for k in kept], dtype=object),
            catalog_status=np.array([k["catalog_status"] for k in kept], dtype=object),
            features=np.vstack([k["features"] for k in kept]).astype(np.float32),
            feature_names=np.array(FEATURE_NAMES, dtype=object),
            lc_dt=np.vstack([k["lc_dt"] for k in kept]).astype(np.float32),
            lc_mag=np.vstack([k["lc_mag"] for k in kept]).astype(np.float32),
            lc_err=np.vstack([k["lc_err"] for k in kept]).astype(np.float32),
            lc_fid=np.vstack([k["lc_fid"] for k in kept]).astype(np.int8),
            lc_sign=np.vstack([k["lc_sign"] for k in kept]).astype(np.int8),
            ndet=np.array([k["ndet"] for k in kept], dtype=np.int32),
            t0_mjd=np.array([k["t0_mjd"] for k in kept], dtype=np.float64),
            brightest_mag=np.array([k["brightest_mag"] for k in kept], dtype=np.float32),
            stamp_top_class=np.array([k["stamp_top_class"] for k in kept], dtype=object),
            stamp_top_prob=np.array([k["stamp_top_prob"] for k in kept], dtype=np.float32),
            lc_top_class=np.array([k["lc_top_class"] for k in kept], dtype=object),
            lc_top_prob=np.array([k["lc_top_prob"] for k in kept], dtype=np.float32),
        )
        print(f"[OK] {len(kept)} unorthodox aday kaydedildi -> {out_path}")
    else:
        print("[INFO] Bu gece yeni unorthodox aday cikmadi.")

    print("[SAGLIK] Dis servisler:")
    fetch_total = n_scanned + n_fetch_failed
    alerce_level = "[WARN]" if fetch_total and n_fetch_failed / fetch_total > 0.20 else "[OK]"
    print(f"  {alerce_level} ALeRCE: {n_scanned}/{fetch_total} basarili")
    for line in service_health_lines():
        print(f"  {line}")

    save_seen(seen, mjd_now)
    print(
        f"[OZET] Taranan: {n_scanned} | Aday: {len(kept)} | "
        f"Yan urun: { {k: len(v) for k, v in byproducts.items()} } | Elenen: {rejected_counts}"
    )


if __name__ == "__main__":
    try:
        run_nightly_worker()
    except Exception as err:
        print(f"HATA: {err}", file=sys.stderr)
        sys.exit(1)
