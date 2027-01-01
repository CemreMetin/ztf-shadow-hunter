# ZTF Shadow & Blindspot Hunter

![Python](https://img.shields.io/badge/Python-3.11%2B-blue?logo=python&logoColor=white)
![GitHub Actions](https://img.shields.io/badge/GitHub%20Actions-Nightly-2088FF?logo=githubactions&logoColor=white)
![ZTF / ALeRCE](https://img.shields.io/badge/Data-ZTF%20%2F%20ALeRCE-8957E5)
![Scikit-Learn](https://img.shields.io/badge/ML-Isolation%20Forest-F7931E)

**Part III of the Sunday Hunter Trilogy** — after chasing exoplanets in space ([TESS Planet Hunter](https://github.com/CemreMetin/tess-planet-hunter)) and buried Roman walls under Anatolian wheat fields ([Subsurface Ghost Hunter](https://github.com/CemreMetin/subsurface-ghost-hunter)), I pointed my Sunday coffee ritual back up at the night sky, this time with **ZTF (Zwicky Transient Facility)**.

The original plan was simple: if I can't name a planet, maybe I can at least catch a fresh **supernova**. New ones explode every night in open ZTF data, so the odds looked great — right up until I realized every automated broker on Earth already runs `SN probability > 0.70` and reports the obvious ones to TNS before I've even finished brushing my teeth.

A weekly Sunday review can never win that race, so the supernova hunt is parked. Instead, a free GitHub Actions worker scans ALeRCE every night for something that *does* move at Sunday speed: **variable stars that recently dropped below their own long-term brightness** and **light curves ALeRCE's classifier genuinely can't place**. Candidates are cross-checked against **AAVSO VSX**, **TNS**, **SIMBAD** and **Gaia DR3**, then packed into tiny `.npz` files for a 15-minute Sunday keyboard review.

### The Sunday Hunter Trilogy
| Part | Project | What It Hunts | Open Data |
| :---: | :--- | :--- | :--- |
| **I** | [TESS Planet Hunter](https://github.com/CemreMetin/tess-planet-hunter) | Undiscovered exoplanets | NASA TESS |
| **II** | [Subsurface Ghost Hunter](https://github.com/CemreMetin/subsurface-ghost-hunter) | Buried Roman foundations in Niğde | ESA Sentinel-2 |
| **III** | **ZTF Shadow & Blindspot Hunter** *(this repo)* | Suddenly dimming stars & AI blind spots | ZTF / ALeRCE |

---

### My Twist on the Idea

- **Hunt shadows, measured against real brightness:** A star counts as dimming only if it recently got clearly fainter than its own ZTF reference image, and that drop is well outside its normal quiet wobble. The reference is a stack of many nights, so unlike the alerts themselves it isn't biased toward the nights the star happened to change. Dips caused by an old supernova still glowing in the reference are thrown out. What's left: dust-obscured young stars, R CrB-like fades and Boyajian's-Star analogs. *Exact rule:* median of the 2 faintest points in the last 30 days **≥ 0.5 mag below the reference** and **≥ 3σ beyond the quiet-state scatter** (MAD of points at or above the reference only, floored at 0.05 mag, so past dips can't inflate the noise), on ALeRCE's `magpsf_corr`, with ≥ 10 valid points.
- **Hunt the classifier's blind spot:** Objects where ALeRCE's `lc_classifier` (latest version only) spreads its probability almost evenly across its 15 classes (normalized entropy ≥ 0.92).
- **Honest novelty check:** Every candidate is matched against **AAVSO VSX** (variable stars) and **TNS** (transients). Only when both answer with no match does it get `NO_VSX_TNS_MATCH`; SIMBAD hits are shown for context. **Gaia DR3** proper motion > 50 mas/yr is rejected, because a nearby fast star drifts off its reference position and fakes a dimming residual.
- **Keep the byproducts:** Already-explained objects become bonus datasets instead of candidates: eclipsing binaries (`lc_classifier` E, or VSX E/EA/EB/EW) go to `data/known_eclipsing_binaries.csv`, dwarf novae (VSX UG*, whose quiescence sits below an outburst-lit reference) to `data/known_cataclysmic_variables.csv`, and quasars/AGN (`lc_classifier` or SIMBAD QSO/AGN) to `data/agn_flares.csv`, so the entropy channel isn't flooded by quasars.

---

## How It Works

Just like my TESS pipeline, I kept the cloud worker super lightweight (no heavy ML libraries in CI) and split everything into **three stages**:

```mermaid
flowchart TD
    A[ALeRCE / ZTF Nightly Pool<br/>YSO + Periodic-Other + CV/Nova] --> B[Nightly GitHub Actions<br/>03:17 UTC]
    B --> C[Feature Extraction & Veto<br/>magpsf_corr baseline dip, g-r color, lc entropy]
    C -->|Known Eclipsing Binaries| D[data/known_eclipsing_binaries.csv]
    C -->|Dwarf Novae| CV[data/known_cataclysmic_variables.csv]
    C -->|Big AGN Flares| E[data/agn_flares.csv]
    C -->|Dippers & Blind Spots| F[VSX + TNS + SIMBAD + Gaia PM Check<br/>batch_YYYYMMDD_HH.npz, private data repo]
    F --> G[Sunday Local Scoring<br/>Isolation Forest + Domain Weirdness]
    G --> H[Keyboard Triage UI<br/>Right: Verify · Down: Reject · Up: Flag · o: Open Web]
```

- **Stage 1 — Nightly Cloud Autopilot (`pipeline/worker.py`):** Runs every night at `03:17 UTC` on GitHub Actions, samples recently active YSO / Periodic-Other / CV-Nova objects with ≥ 10 detections, drops bogus data and broken reference corrections, runs the catalog checks, and commits a compact `.npz` batch to a private data repo, because the batches name candidates I have not published yet. `data/seen_oids.json` stores `{oid: last_scanned_mjd}`, so every object is re-examined after 30 days.
- **Stage 2 — Local Weirdness Scorer (`ai/weirdness.py`):** On Sunday, merges the week's `.npz` batches and ranks candidates with ≥ 10 detections using **65% domain score** (`1 - exp(-x)` of dip depth, entropy excess, hybrid and no-match bonuses, on a fixed scale) and **35% Isolation Forest** on light-curve shape features only (no timespan or real/bogus, so short data isn't rewarded).
- **Stage 3 — Sunday Keyboard Review (`triage.py`):** Dark-mode matplotlib UI showing the `g` and `r` **apparent magnitude** light curve (`magpsf_corr`; triangles `v` = fainter than the reference image), the `g - r` color evolution, and the dip / entropy breakdown. Press `o` to instantly open **ALeRCE**, **Legacy Survey**, **TNS**, **AAVSO VSX**, and **ASAS-SN** in your browser for the current target.

### Does It Actually Work? (`scripts/benchmark_recall.py`)

12 known dimming stars from AAVSO VSX (R CrB, UX Ori, VY Scl types) are replayed night by night through the physical dip detector with catalog vetos switched off, so these positive controls test the dimming rule, not the whole pipeline. 10 known traps (moving star, supernova-lit references, quasars, flat "always fainter" stars, a known eclipsing binary and dwarf nova) are run end to end. First result (2026-11-29): **Recall = 8/12**: all three misses that did dip ≥ 0.5 mag failed the 3σ test, because σ came from the MAD of all detections and the dips themselves inflated it (V0963 Mon dropped 2.77 mag and scored 2.6σ). After measuring σ on the quiet side only: **Recall = 9/12**, **False Positive Rejection = 10/10**. Twelve stars is a small sample, so 9/12 really means "somewhere between about half and nine in ten" (95% Wilson interval 0.47–0.91). Still missed: ASASSN-V J0532 and IRAS 18551+1345 (σ just under 3 on the dip nights) and KR Aur (never 0.5 mag below its reference). The negatives are the same traps the vetos were built against, so 10/10 is an in-sample number.

Each candidate also links to **ASAS-SN** photometry (`o` in triage), an independent telescope to check a ZTF dip before submitting it to AAVSO VSX.

### Where Things Stand (2026-12-10)

In its first 10 nights (2026-11-29 to 2026-12-09, commit `f56f673`) the worker looked at 7,431 different ZTF objects, sent 227 already-known ones to the byproduct files (133 eclipsing binaries, 85 CVs, 9 AGN) and kept 208 candidate rows. I've scored 138 of those on Sundays so far; the other 70 are still waiting.

Going through the survivors one at a time with `deep_vet.py`, mostly saying no, left a handful of variable-star candidates that are now with AAVSO VSX and OEJV. I'll name them here once someone other than me has looked at them. Until then, [docs/results/vetting_summary.md](docs/results/vetting_summary.md) has the counts, the benchmark details, what I threw out and why, and what this method can't rule out yet.

### Reading the Plots (`triage_cheat_sheet.png`)

Since I'm still learning to read astronomical light curves by eye, I also wrote a quick script (`scripts/make_cheat_sheet.py`) to generate a side-by-side reference card:

![ZTF Triage Cheat Sheet](triage_cheat_sheet.png)

---

## Real Bugs I Hit While Testing Live Data

- **The entropy calibration trap:** On my first live ALeRCE run, `lc_entropy >= 0.60` let 15 out of 20 objects straight through. Because `lc_classifier` splits probabilities across 15 classes, most normal variable stars sit around `0.65–0.82`. Tightening it to `>= 0.85`, and later to `>= 0.92`, cut the list down to genuinely confused objects.
- **Pool starvation:** Initially the worker processed the `YSO` query before everything else, so the nightly cap filled up before the `Periodic-Other` and `CV/Nova` pools ever got a turn. Shuffling the combined pool deterministically per day fixed the balance right away.
- **Difference magnitude is not brightness:** My first Sunday shortlist was full of "stars dimming for 7 years". `magpsf` only measures the flux *difference* against the reference image, so a star whose reference was taken in a bright state looks negative forever. One of them was a 13.7 mag star moving ~1"/yr (Gaia: 1009 mas/yr) whose reference position kept producing a negative residual. Switching to `magpsf_corr` with a per-band baseline, rejecting `sigmapsf_corr = 100` (failed correction) and adding a Gaia proper-motion veto removed all 56 "always negative" objects from the dipper track.
- **Alert medians lie about the baseline:** Alerts only exist when a star differs from its reference, so the median of detections skips every quiet night. Measuring the dip against the reference-image brightness fixed that, and exposed a new trap: old supernovae whose reference still contains the explosion "dip" forever, so TNS matches are now vetoed from the dipper track.
- **Classifier entropy counted twice:** ALeRCE returns several `lc_classifier` versions side by side; computing entropy over all of them inflated it. Only the newest version is used now.
- **"Uncataloged" supernovae:** SIMBAD and VSX don't list fresh transients, so two TNS-registered supernovae were labeled uncataloged. TNS is now part of the check.
- **Catalog TAP endpoints:** My first SIMBAD/VizieR TAP URLs timed out silently and returned `CHECK_FAILED` for every target. Switching to `simbad.u-strasbg.fr` (with a Harvard mirror fallback) and VizieR's lightweight `asu-tsv` cone-search endpoint made cross-matching fast and reliable.

---

## Want to Run It Yourself?

### 1. Local setup (one-time)
```bash
git clone https://github.com/CemreMetin/ztf-shadow-hunter.git
cd ztf-shadow-hunter

python -m venv venv
# Windows PowerShell:
.\venv\Scripts\Activate.ps1
# macOS / Linux:
# source venv/bin/activate

pip install -r requirements.txt
```

### 2. Turn on the nightly GitHub Actions autopilot
1. Go to **Settings → Actions → General → Workflow permissions** and enable **Read and write permissions**.
2. Go to **Actions → Nightly ZTF Shadow & Blindspot Hunter → Run workflow** to trigger your first run manually (or just wait for `03:17 UTC`).

### 3. Your Sunday routine (~15 min)
```bash
git pull
python -m ai.weirdness
python triage.py
```

**Keyboard controls inside `triage.py`:**
- `Right` — Verify / Interesting (`triage_logs/verified_candidates.csv`)
- `Down` — Reject (`triage_logs/rejected_candidates.csv`)
- `Up` — Flag for deeper follow-up (`triage_logs/flagged_candidates.csv`)
- `Left` — Undo
- `s` — Save current triage plot as PNG
- `o` — Open **ALeRCE + Legacy Survey + TNS + AAVSO VSX + ASAS-SN** in your browser
- `q` / `Esc` — Save & quit

**Deep-vet a pick before reporting it:** `python scripts/deep_vet.py <ZTF_OID>` merges ZTF DR (`catflags=0`, via SNAD) with post-DR alerts on a BJD_TDB axis, checks VSX / SIMBAD / TNS / Gaia DR3 variability / ASAS-SN variables as `MATCH` / `NO_MATCH_IN_SCOPE` / `OUT_OF_SCOPE` / `FAILED`, flags Gaia neighbors (`BLENDING_RISK`), Riello `C*` / IPD blending, `RUWE > 1.25` quarantine, AllWISE `IR_EXCESS` (with Koenig+2014 W3 cut), Cody `M` asymmetry and `g ≥ 20.0` censoring warnings, and writes a plot plus `VSX_DRAFT_<OID>.md` to `journal/vetting/<OID>/`.

---

## Project Layout

```text
.
├── .github/workflows/nightly_hunt.yml   # Nightly 03:17 UTC GitHub Actions job
├── pipeline/
│   ├── features.py                      # 10 physical/AI features & 64-pt LC packer
│   ├── vetos.py                         # Shadow/Blindspot rules & byproduct split
│   ├── catalog.py                       # SIMBAD + VSX + TNS + Gaia DR3 novelty checker
│   └── worker.py                        # Nightly ALeRCE harvester
├── ai/
│   └── weirdness.py                     # Isolation Forest + domain weirdness scorer
├── scripts/
│   ├── make_cheat_sheet.py              # Generates triage_cheat_sheet.png
│   ├── benchmark_recall.py              # Positive-control recall + trap benchmark
│   ├── deep_vet.py                      # One-object deep vetting + VSX draft
│   ├── nightly_vet.py                   # Cloud deep vetting + optional Telegram alerts
│   ├── observing_card.py                # Coming eclipses of one star from one observatory
│   └── export_sunday_picks.py           # Exports static Sunday triage report & plots
├── docs/results/
│   └── vetting_summary.md               # Scan counts, benchmark, rejects & known limits
├── triage.py                            # Dark-mode keyboard candidate reviewer
├── CITATION.cff                         # Citation metadata
├── requirements-worker.txt              # Lightweight CI dependencies
└── requirements.txt                     # Full local environment (scikit-learn + matplotlib)
```

---

## Credits
- Alert stream and broker APIs by **ZTF (Zwicky Transient Facility)** and **ALeRCE**.
- Catalog cross-matching via **CDS SIMBAD**, **VizieR**, **AAVSO VSX**, **TNS**, and **ESA Gaia DR3**.
- Built as the spiritual sequel to [TESS Planet Hunter](https://github.com/CemreMetin/tess-planet-hunter) by [Cemre Metin Karademir](https://cemremetin.xyz) ([ORCID](https://orcid.org/0009-0009-1407-9980)).
- Part of the code was written with AI coding assistants; the research questions, data vetting, interpretations, and mistakes are mine.
