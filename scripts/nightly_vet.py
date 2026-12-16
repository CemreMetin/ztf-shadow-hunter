"""Cloud vetting of tonight's dippers: deep_vet each SHADOW/HYBRID candidate and send only the strong ones to Telegram.

Strong = VSX and TNS both answered with no match, no Gaia/ASAS-SN variable match, no blocking quality flag.
The VSX submission itself stays manual: the message carries the plot and the filled draft.

Usage:
    python scripts/nightly_vet.py [journal/oejv_queue/pending_candidates/batch_YYYYMMDD_HH.npz]
    python scripts/nightly_vet.py --self-check

Env: TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID (sending is skipped with a warning when either is missing)
"""

import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

import numpy as np
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts import deep_vet  # noqa: E402

PENDING_DIR = Path("journal/oejv_queue/pending_candidates")
REPORTED_FILE = Path("data/reported_oids.json")
DIPPER_TRACKS = ("SHADOW", "HYBRID")
NOVELTY_CATALOGS = ("VSX", "TNS")
VARIABLE_CATALOGS = ("Gaia DR3 vari", "ASAS-SN vari")
BLOCKING_FLAGS = ("LOW_DIP_SAMPLING", "BLENDING_RISK", "NO_GAIA_ID", "GAIA_CSTAR_BLEND", "GAIA_IPD_BLEND")
WARNING_FLAGS = ("RUWE_QUARANTINE", "G_CENSORING_WARNING", "IR_EXCESS=YES")


def is_strong(result: Dict[str, object]) -> bool:
    states: Dict[str, str] = result["states"]  # type: ignore[assignment]
    flags: List[str] = result["flags"]  # type: ignore[assignment]
    # FAILED is not "no match": an unanswered catalog cannot prove novelty
    if any(states.get(name) != "NO_MATCH_IN_SCOPE" for name in NOVELTY_CATALOGS):
        return False
    if any(states.get(name, "").startswith("MATCH") for name in VARIABLE_CATALOGS):
        return False
    return not any(f.startswith(BLOCKING_FLAGS) for f in flags)


def caption(result: Dict[str, object], track: str, dip_mag: float) -> str:
    oid, ra, dec = result["oid"], float(result["ra"]), float(result["dec"])
    states: Dict[str, str] = result["states"]  # type: ignore[assignment]
    warnings = [f for f in result["flags"] if f.startswith(WARNING_FLAGS)]  # type: ignore[union-attr]
    lines = [
        f"Guclu aday: {oid} ({track})",
        f"Kararma: {dip_mag:.2f} mag | RA {ra:.5f} Dec {dec:+.5f}",
        *[f"{name}: {state}" for name, state in states.items()],
        f"Uyari: {', '.join(warnings)}" if warnings else "Uyari: yok",
        "Gondermeden once ALeRCE damgalarina ve kontrol listesine bak.",
        f"https://alerce.online/object/{oid}",
        f"https://www.aavso.org/vsx/index.php?view=results.submit1&coords={ra:.5f}+{dec:+.5f}&size=60&unit=3",
        f"https://asas-sn.osu.edu/photometry?ra={ra:.5f}&dec={dec:.5f}&radius=0.5",
    ]
    return "\n".join(lines)[:1024]


def telegram_post(token: str, method: str, data: Dict[str, str], field: str, path: object) -> None:
    with open(path, "rb") as fh:  # type: ignore[arg-type]
        resp = requests.post(f"https://api.telegram.org/bot{token}/{method}", data=data, files={field: fh}, timeout=60)
    if not resp.ok:
        # Telegram's description (e.g. "chat not found") is the diagnosis; the URL would only show the masked token
        raise RuntimeError(f"Telegram {method} {resp.status_code}: {resp.text[:300]}")


def send_telegram(token: str, chat_id: str, result: Dict[str, object], text: str) -> None:
    telegram_post(token, "sendPhoto", {"chat_id": chat_id, "caption": text}, "photo", result["png"])
    telegram_post(token, "sendDocument", {"chat_id": chat_id}, "document", result["draft"])


def main(batch_path: Path) -> None:
    if not batch_path.exists():
        print(f"[INFO] {batch_path} yok; bu gece kontrol edilecek aday yok.")
        return
    batch = np.load(batch_path, allow_pickle=True)
    dip_col = list(batch["feature_names"]).index("dip_mag")
    reported: Dict[str, str] = json.loads(REPORTED_FILE.read_text(encoding="utf-8")) if REPORTED_FILE.exists() else {}
    token, chat_id = os.environ.get("TELEGRAM_BOT_TOKEN"), os.environ.get("TELEGRAM_CHAT_ID")
    if not (token and chat_id):
        print("[WARN] TELEGRAM_BOT_TOKEN/TELEGRAM_CHAT_ID tanimli degil; Telegram atlandi.")

    n_vetted, strong = 0, []
    for oid, track, features in zip(batch["oids"], batch["tracks"], batch["features"]):
        oid, track = str(oid), str(track)
        if track not in DIPPER_TRACKS or oid in reported:
            continue
        try:
            result = deep_vet.main(oid)
        except Exception as exc:
            print(f"[WARN] {oid} deep_vet hatasi: {exc}")
            continue
        n_vetted += 1
        if result is None or not is_strong(result):
            continue
        strong.append(oid)
        if token and chat_id:
            send_telegram(token, chat_id, result, caption(result, track, float(features[dip_col])))
            reported[oid] = datetime.now(timezone.utc).strftime("%Y-%m-%d")
            REPORTED_FILE.write_text(json.dumps(reported, indent=1, sort_keys=True), encoding="utf-8")

    print(f"[OZET] Kontrol edilen: {n_vetted} | Guclu: {len(strong)} {strong}")


def self_check() -> None:
    clean = {"VSX": "NO_MATCH_IN_SCOPE", "SIMBAD": "MATCH: SIMBAD:Y*O (X) refs=3", "TNS": "NO_MATCH_IN_SCOPE",
             "Gaia DR3 vari": "NO_MATCH_IN_SCOPE", "ASAS-SN vari": "OUT_OF_SCOPE (G=18.9 outside 10.0-17.0)"}
    ok = {"states": clean, "flags": ["RUWE_QUARANTINE (1.31 > 1.25)", "IR_EXCESS=YES"]}
    assert is_strong(ok)
    assert not is_strong({**ok, "states": {**clean, "VSX": "MATCH: VSX:YSO (X)"}})
    assert not is_strong({**ok, "states": {**clean, "TNS": "FAILED (timeout)"}})
    assert not is_strong({**ok, "states": {**clean, "Gaia DR3 vari": "MATCH: varisum 123"}})
    assert not is_strong({**ok, "flags": ["BLENDING_RISK", "IR_EXCESS=NO"]})
    assert not is_strong({**ok, "flags": ["NO_GAIA_ID"]})
    text = caption({**ok, "oid": "ZTF00test", "ra": 1.0, "dec": -2.0}, "SHADOW", 0.8)
    assert "RUWE_QUARANTINE" in text and len(text) <= 1024
    print("nightly_vet self-check OK")


if __name__ == "__main__":
    if sys.argv[1:] == ["--self-check"]:
        self_check()
    else:
        default = max(PENDING_DIR.glob("batch_*.npz"), default=PENDING_DIR / "none.npz")
        main(Path(sys.argv[1]) if len(sys.argv) > 1 else default)
