# Vetting Notes

Where things stood on 2026-12-10, at commit `f56f673`. This is the bookkeeping behind the README: how many objects the pipeline actually looked at, how the detector did on stars whose answer I already knew, what I threw out and why, and what the method still can't tell apart.

A few candidates that came out of this have been sent for outside review (AAVSO VSX and OEJV). I'm not listing them, their coordinates or what I think they are until that review is done.

---

## 1. What Got Scanned

The v2 nightly worker ran on 10 nights between 2026-11-29 and 2026-12-09 (no batch on 2026-12-02). Everything in this list can be recounted from the tracked files at `f56f673`:

- 7,431 different ZTF objects scanned (`data/seen_oids.json`).
- 227 known objects routed to the byproduct files instead of the candidate list: 133 eclipsing binaries (`data/known_eclipsing_binaries.csv`), 85 cataclysmic variables (`data/known_cataclysmic_variables.csv`) and 9 AGN (`data/agn_flares.csv`), one row per object.
- 208 candidate rows across the 10 `batch_*.npz` files, no OID repeated. (Since 2026-12-16 these files are kept in a private data repo.)

The next steps are not in the repo (the Sunday scoring output, `scored_*.npz`, is gitignored), so these are my local numbers:

- 138 of the 208 rows went through Sunday scoring: the 4 rows of `batch_20261129.npz` on 2026-11-29, and the 134 rows of `batch_20261201.npz` to `batch_20261208.npz` on 2026-12-09. The other 70 (`batch_20261130.npz`: 36, `batch_20261209.npz`: 34) were never scored.
- 79 of those 134 came back `NO_VSX_TNS_MATCH`. That only means VSX and TNS had nothing nearby. 29 of the 79 do have a SIMBAD entry, including five SIMBAD eclipsing binaries and three supernovae that my TNS query missed.

After that, everything was done by hand, one object at a time, with `scripts/deep_vet.py`, plus a look through the unscored batches and the pre-v2 run on 2026-11-29. So there is no automatic "candidates per object scanned" rate here, and I wouldn't quote one.

---

## 2. Does the Detector Find Stars I Already Know About?

`scripts/benchmark_recall.py`, run on 2026-11-29.

**Positive controls.** 12 known dimming stars from AAVSO VSX, 4 each of RCB, UXOR and NL/VY: the first 4 per type in VSX order with Dec > −25°, maximum brightness 12.5–16.5 mag and at least 100 ZTF detections, picked before the run. Each one is replayed night by night as if that night were "tonight", through the physical dip rule only. The catalog vetos are switched off, otherwise they would reject these stars for being known, which is exactly their job.

- 9 of 12 recovered (95% Wilson interval 0.47–0.91), or 9 of 11 if you only count stars that actually dropped ≥ 0.5 mag in ZTF.
- Missed: ASASSN-V J053213.93+340601.4 and IRAS 18551+1345 (dip significance just under 3σ on the dip nights), and KR Aur (never 0.5 mag below its reference).
- With the vetos off, this tests the dimming rule, not the whole pipeline.

**Traps.** 10 objects that fooled earlier versions, run end to end (quality vetos plus catalog stage): a 1,009 mas/yr high-proper-motion star, two references with supernova or transient light in them, two quasars, two flat stars that sit fainter than their reference forever, one broken reference correction, a known eclipsing binary and a known dwarf nova.

- 10 of 10 rejected. These are the same failure modes the vetos were written for, so it's a sanity check, not a false-positive rate.

---

## 3. Thrown Out or On Hold

| ZTF OID | Date | Outcome | Why |
| :--- | :--- | :--- | :--- |
| `ZTF19aazsoal` | 2026-12-10 | Rejected | Already published: a cross-check against van Roestel (2026) found it as ZTFJ2118+0216. |
| `ZTF18aaakxrr` | 2026-11-29 | On hold, not claimed | `deep_vet.py` found Gaia neighbors at 3.8″ and 6.5″ (`BLENDING_RISK`), a −0.18 mag offset between ZTF fields, and a symmetric light curve (Cody M = −0.05 / −0.13). |
| `ZTF18acvtxcx` | 2026-12-09 | Rejected | `deep_vet.py`: RUWE = 6.29, Gaia `C*` excess and IPD multi-peak blending. |
| `ZTF18acydpej` | 2026-11-29 | Rejected | A 1,009 mas/yr star moving off its ZTF reference position, which faked years of "dimming". |
| `ZTF26acbuqpg`, `ZTF26accuybn` | 2026-11-29 | Rejected | Already in TNS (AT 2026afve and SN 2026aquc, a SN Ia-91T-like). I only caught them after adding TNS to `pipeline/catalog.py`. |

---

## 4. What This Method Can't Rule Out Yet

- **Only ZTF.** Light curves are ZTF DR23 (`catflags = 0`) plus alerts, checked against public catalogs (VSX, SIMBAD, TNS, Gaia DR3 variability, ASAS-SN and AllWISE through `deep_vet.py`; Chen et al. 2020 and ATLAS checked separately; last checked 2026-12-10). No independent photometry (TESS, ATLAS light curves, my own telescope time) and no spectra.
- **Artifacts.** `catflags = 0` doesn't remove every image artifact. Triage opens the ALeRCE and Legacy Survey pages for a by-eye look, but I don't inspect difference images epoch by epoch, and I don't run ZTF forced photometry.
- **Faint-end censoring.** Near g ≈ 19.5–20, faint epochs drop out of g before r, which can make a fading star look bluer than it is. `deep_vet.py` warns at `g ≥ 20.0` but doesn't correct for it.
- **Period aliases.** A period found from eclipses alone can come out at half or double the true value when the second eclipse is weak.
- **Infrared excess.** Mid-IR excess (WISE W3) in nebulous fields can come from background emission rather than the star.
- **Distances.** For faint stars whose parallax is about the size of its error, the Gaia distance is mostly the prior.
- **"No match" has a date.** Catalogs keep growing; a clean cross-match is only true as of the day it was run.
- **Uneven sky.** 73% of the 208 candidate rows sit between RA 4h and 8h (from the `ra` column of the batch files). This is an exploratory scan, not a survey with a completeness correction.
