"""Lightweight, API-key-free catalog cross-match: SIMBAD, AAVSO VSX, TNS and Gaia DR3 proper motion.

"Novel" here only means: no match in the variable-star (VSX) and transient (TNS) catalogs.
SIMBAD is reported for context; most faint field stars are simply absent from it.
Fail-safe by design: network errors never crash the nightly pipeline.
"""

import math
import re
import time
from typing import Dict, List, Optional

import requests

# CDS /simbad/ answered 404 after the Nov 2026 cyber incident; try IDIA and CfA Harvard mirrors first, CDS as fallback
SIMBAD_TAP_URLS = (
    "https://simbad.idia.ac.za/simbad/sim-tap/sync",
    "https://simbad.cfa.harvard.edu/simbad/sim-tap/sync",
    "https://simbad.cds.unistra.fr/simbad/sim-tap/sync",
)
# CDS asu-tsv answered 404 in Nov 2026, so the Harvard mirror goes first
VIZIER_URLS = (
    "https://vizier.cfa.harvard.edu/viz-bin/asu-tsv",
    "https://vizier.cds.unistra.fr/viz-bin/asu-tsv",
)
TNS_SEARCH_URL = "https://tns.alerce.online/search"

NOVEL_LABEL = "NO_VSX_TNS_MATCH"
HIGH_PM_MASYR = 50.0
WARN_FAIL_RATE = 0.20

# {service: [ok, failed]} for the nightly health summary; a dead service must not fail silently
SERVICE_STATS: Dict[str, List[int]] = {name: [0, 0] for name in ("SIMBAD", "VSX", "TNS", "Gaia")}


def _record(service: str, ok: bool) -> None:
    SERVICE_STATS[service][0 if ok else 1] += 1


def service_health_lines() -> List[str]:
    """One line per service; [WARN] when more than WARN_FAIL_RATE of its calls failed."""
    lines = []
    for name, (ok, failed) in SERVICE_STATS.items():
        total = ok + failed
        level = "[WARN]" if total and failed / total > WARN_FAIL_RATE else "[OK]"
        lines.append(f"{level} {name}: {ok}/{total} basarili")
    return lines


def _query_simbad(ra: float, dec: float, radius_arcsec: float = 5.0) -> Optional[str]:
    """Return 'SIMBAD:otype (name) refs=N' (N = papers citing it) or None; raise if every mirror fails."""
    adql = (
        f"SELECT TOP 1 main_id, otype, nbref FROM basic "
        f"WHERE CONTAINS(POINT('ICRS', ra, dec), "
        f"CIRCLE('ICRS', {ra:.6f}, {dec:.6f}, {radius_arcsec / 3600.0:.6f})) = 1"
    )
    last_err = None
    for url in SIMBAD_TAP_URLS:
        try:
            resp = requests.get(
                url,
                params={"request": "doQuery", "lang": "adql", "format": "json", "query": adql},
                timeout=(6, 12),
            )
            resp.raise_for_status()
            rows = resp.json().get("data", [])
            return f"SIMBAD:{rows[0][1]} ({rows[0][0]}) refs={rows[0][2] or 0}" if rows else None
        except Exception as exc:
            last_err = exc
    raise RuntimeError(f"SIMBAD query failed: {last_err}")


def _vizier_nearest(source: str, ra: float, dec: float, radius_arcsec: float, cols: str) -> Optional[List[str]]:
    """Return the nearest row's requested columns from a VizieR catalog, or None; raise if all mirrors fail."""
    rows = vizier_rows(source, ra, dec, radius_arcsec, cols, max_rows=1)
    return rows[0] if rows else None


def vizier_rows(source: str, ra: float, dec: float, radius_arcsec: float, cols: str, max_rows: int = 50) -> List[List[str]]:
    """All rows (nearest first) of the requested columns within the cone; raise if all mirrors fail."""
    params = {
        "-source": source,
        "-c": f"{ra:.6f} {dec:+.6f}",
        "-c.rs": f"{radius_arcsec:.1f}",
        "-out": cols,
        "-sort": "_r",
        "-out.max": str(max_rows),
    }
    last_err = None
    for url in VIZIER_URLS:
        for attempt in range(2):
            try:
                resp = requests.get(url, params=params, timeout=(8, 25))
                resp.raise_for_status()
                if resp.text.lstrip().startswith("<"):
                    raise ValueError("HTML error page instead of asu-tsv")
                if "-----" not in resp.text:
                    # an empty cone still lists the table's columns; an error (missing table, overload) does not, despite HTTP 200
                    if "#Column" in resp.text:
                        return []
                    raise ValueError((re.search(r"Error=.*", resp.text) or ["no table in the answer"])[0].strip()[:200])
                # asu-tsv returns comments, header, units, dashes, then data rows
                rows = resp.text.split("-----", 1)[1].splitlines()[1:]
                return [[p.strip() for p in r.split("\t")] for r in rows if r.strip() and not r.startswith("#")]
            except requests.HTTPError as exc:
                last_err = exc
                if exc.response is not None and exc.response.status_code < 500:
                    break  # 404 (e.g. offline CDS) won't succeed on retry; move to next mirror
            except Exception as exc:
                last_err = exc
            if attempt == 0:
                time.sleep(2)
    raise RuntimeError(f"VizieR {source} query failed: {last_err}")


def _query_vsx(ra: float, dec: float, radius_arcsec: float = 5.0) -> Optional[str]:
    row = _vizier_nearest("B/vsx/vsx", ra, dec, radius_arcsec, "Name,Type")
    if row is None:
        return None
    name = row[0] or "VSX"
    vtype = row[1] if len(row) > 1 and row[1] else "Var"
    return f"VSX:{vtype} ({name})"


def _query_tns(ra: float, dec: float) -> Optional[str]:
    # ALeRCE's key-free TNS proxy ignores `radius` and matches within ~3", which is enough
    # for ZTF's sub-arcsec astrometry; switch to the official TNS bot API if wider cones are needed.
    # It answers HTTP 200 even when TNS timed out or rate-limited it, so only an explicit empty result means "no match".
    for wait in (10, 30, None):
        resp = requests.post(TNS_SEARCH_URL, json={"ra": ra, "dec": dec, "radius": 15}, timeout=15)
        resp.raise_for_status()
        body = resp.json()
        obj = body.get("object_data")
        if obj:
            otype = (obj.get("object_type") or {}).get("name") or "AT"
            return f"TNS:{obj.get('name_prefix', '')} {obj.get('objname', '?')} ({otype})"
        if body.get("id_code") == 200 and body.get("data") == []:
            return None
        if wait:
            time.sleep(wait)
    raise RuntimeError(f"TNS query failed: {str(body)[:200]}")


def query_gaia_pm(ra: float, dec: float, radius_arcsec: float = 6.0) -> float:
    """Total Gaia DR3 proper motion (mas/yr) of the nearest source; NaN if none or the query fails."""
    try:
        row = _vizier_nearest("I/355/gaiadr3", ra, dec, radius_arcsec, "pmRA,pmDE")
        _record("Gaia", True)
        if row is None or len(row) < 2 or not row[0] or not row[1]:
            return float("nan")
        return math.hypot(float(row[0]), float(row[1]))
    except RuntimeError:
        _record("Gaia", False)
        return float("nan")
    except ValueError:
        return float("nan")


SIMBAD_AGN_TYPES = ("QSO", "AGN", "Sy1", "Sy2", "SyG", "BLL", "Bla", "LIN", "Q?", "AG?")


def known_byproduct_kind(status: str) -> Optional[str]:
    """Map a catalog status to a known class that belongs in a byproduct CSV, not the candidate list.

    VSX UG* -> cataclysmic_variable (dwarf nova quiescence below an outburst-lit reference),
    VSX EA/EB/EW -> eclipsing_binary (periodic, known dips), SIMBAD QSO/AGN -> agn_flare.
    """
    vsx = re.search(r"VSX:([^ ]+) \(", status)
    # Primary type only: "UGSU+E" is a dwarf nova, "EA/RS" an eclipsing binary, "NL:+E" stays (nova-like low states are real fades)
    vtype = re.split(r"[+/]", vsx.group(1))[0].rstrip(":") if vsx else ""
    if vtype.startswith("UG"):
        return "cataclysmic_variable"
    if vtype in ("E", "EA", "EB", "EW"):
        return "eclipsing_binary"
    simbad = re.search(r"SIMBAD:([^ ]+) \(", status)
    if simbad and simbad.group(1) in SIMBAD_AGN_TYPES:
        return "agn_flare"
    return None


def check_catalogs(ra: float, dec: float) -> Dict[str, object]:
    """Cross-match one coordinate.

    Returns {"status": str, "novel": bool, "pm_masyr": float}:
      - novel=True only if BOTH VSX and TNS answered and neither has a match.
      - status lists every match, NO_VSX_TNS_MATCH, and CHECK_FAILED(...) for services that failed.
    """
    matches: List[str] = []
    failed: List[str] = []
    answered = set()
    for name, query in (
        ("SIMBAD", lambda: _query_simbad(ra, dec)),
        ("VSX", lambda: _query_vsx(ra, dec)),
        ("TNS", lambda: _query_tns(ra, dec)),
    ):
        try:
            hit = query()
            answered.add(name)
            _record(name, True)
            if hit:
                matches.append(hit)
        except Exception:
            failed.append(name)
            _record(name, False)

    known = any(m.startswith(("VSX:", "TNS:")) for m in matches)
    novel = {"VSX", "TNS"} <= answered and not known
    parts = ([NOVEL_LABEL] if novel else []) + matches
    if failed:
        parts.append(f"CHECK_FAILED({','.join(failed)})")
    return {"status": " | ".join(parts) or "NO_MATCH_INCOMPLETE", "novel": novel, "pm_masyr": query_gaia_pm(ra, dec)}


def self_check() -> None:
    """Offline checks, run in CI before the nightly scan."""
    assert known_byproduct_kind("SIMBAD:CV* (X) | VSX:UGSU+E (ASASSN-15bu)") == "cataclysmic_variable"
    assert known_byproduct_kind("SIMBAD:EB* (X) | VSX:EA (CSS_J040602.9+325124)") == "eclipsing_binary"
    assert known_byproduct_kind("NO_VSX_TNS_MATCH | SIMBAD:QSO (US 3297)") == "agn_flare"
    assert known_byproduct_kind("SIMBAD:TT* (Haro 4-259) | VSX:Var (NSV 2007)") is None
    assert known_byproduct_kind("SIMBAD:EB* (X) | VSX:E (Gaia DR3 3389939385186146816)") == "eclipsing_binary"
    assert known_byproduct_kind("VSX:EA/RS (X)") == "eclipsing_binary"
    assert known_byproduct_kind("VSX:NL:+E (ZTF17aaaciwj)") is None
    assert known_byproduct_kind("VSX:ELL (X)") is None
    assert known_byproduct_kind("NO_VSX_TNS_MATCH | SIMBAD:QSO (US 3297) refs=12") == "agn_flare"

    # HTTP 200 with an error inside must raise, never read as "no match"
    def answer(text: str):
        resp = requests.Response()
        resp.status_code, resp._content = 200, text.encode()
        return lambda *_a, **_k: resp

    def fails(query) -> bool:
        try:
            query()
        except RuntimeError:
            return True
        return False

    real = requests.get, requests.post, time.sleep
    time.sleep = lambda _s: None
    try:
        requests.post = answer('{"data": [], "id_code": 200, "id_message": "OK"}')
        assert _query_tns(1.0, 2.0) is None
        requests.post = answer('{"object_data": {"objname": "2011fe", "name_prefix": "SN"}}')
        assert _query_tns(1.0, 2.0) == "TNS:SN 2011fe (AT)"
        for bad in ('{"data": "Too Many Requests", "id_code": 429}', '{"error": "Read timed out."}', "{}",
                    '{"data": [], "id_code": 500}'):
            requests.post = answer(bad)
            assert fails(lambda: _query_tns(1.0, 2.0)), bad
        requests.get = answer("#INFO\tMaxTuples=50\n#Table\tVizieR_0:\n#Column\t_r\t(F4.2)\n")
        assert vizier_rows("B/vsx/vsx", 1.0, 2.0, 5.0, "_r") == []
        for bad in ("#INFO\tError=Table or Catalog not found: X\n", ""):
            requests.get = answer(bad)
            assert fails(lambda: vizier_rows("X", 1.0, 2.0, 5.0, "_r")), bad
    finally:
        requests.get, requests.post, time.sleep = real
    print("catalog self-check OK")


if __name__ == "__main__":
    self_check()
    assert known_byproduct_kind("SIMBAD:BY* (ZTF J053048.78+100521.7) | VSX:TTS/ROT (ZTF J0530)") is None
    print("Tabby's Star  :", check_catalogs(301.564386, 44.456886))
    print("SN 2026aguc   :", check_catalogs(69.517202, -10.872126))
    print("HPM ZTF18acydpej:", check_catalogs(197.159779, 8.073754))
    print("Empty patch   :", check_catalogs(150.0123, 2.0456))
