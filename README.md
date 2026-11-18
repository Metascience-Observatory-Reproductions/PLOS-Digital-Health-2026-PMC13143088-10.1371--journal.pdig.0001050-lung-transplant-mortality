# Reproducing data in "Early identification of high-risk individuals for mortality after lung transplantation: A retrospective cohort study with topological feature engineering" with a random number generator

**Summary**

- Every non-missing cell of the supplementary "S1 Table" (252 "patients" × 37 columns, described as "Patient Cohort Description") is reproduced by one NumPy program seeded once with `numpy.random.RandomState(42)`: 8,966 cells (252 `mortality_y1`, 2,412 in 10 continuous columns, 6,302 in 26 0/1 columns), and the pattern of 358 blank cells out of 9,072.
- The recipe: `mortality_y1 = binomial(1, 0.25, 252)`; continuous columns = `abs(a + b·N(0,1))`; 0/1 columns = `binomial(1, p)`; blank cells where `rand < 0.04`. The screen had flagged only fragments (225 S1 values in 21 runs of 9–15 rows).
- In S3 Table, all 35 "Overall % Missing" values equal `round(12 · u, 1)` for the first 35 uniform draws of seed 42.
- The paper presents S1 as cohort data from "electronic medical records" and never says the values were generated; review text bundled with the article mentions "synthetic data" (Open checks).
- S3's missing-data percentages do not match the blank cells in S1 (correlation 0.03); Table 5's Cohen's d values do not match S1 (0 of 18 within 0.1).

## Paper

Tran-Dinh A, Atchade E, Tanaka S, Lortat-Jacob B, Castier Y, Mal H, Messika J, Mordant P, Montravers P, Morilla I. "Early identification of high-risk individuals for mortality after lung transplantation: A retrospective cohort study with topological feature engineering". *PLOS Digital Health* 5(5): e0001050 (2026). DOI [10.1371/journal.pdig.0001050](https://doi.org/10.1371/journal.pdig.0001050); [Europe PMC PMC13143088](https://europepmc.org/article/PMC/PMC13143088).

## Table or Dataset

- **S1 Table** (`pdig.0001050.s011.csv`, here `PLOS-Digital-Health-2026-PMC13143088-10.1371--journal.pdig.0001050-lung-transplant-mortality.csv`): one row per patient (P0001–P0252), 36 clinical variables plus `mortality_y1`. Caption: "Patient Cohort Description. This table offers a comprehensive description of the patient cohort." Results: "encapsulates five years of retrospective information on 252 lung transplant patients" and "Detailed pre-, intra-, and post-operative characteristics are presented in S1 Table." Methods: "Data were prospectively collected from electronic medical records and entered into a standardised database."
- **S3 Table** (`pdig.0001050.s013.csv`, here `s3_table_missing_data.csv`): "Percentage of missing values for each clinical variable in the overall cohort and stratified by outcome status (survivors vs. non-survivors at one year)."
- Data Availability: "The data that support the findings of this study are publicly available from https://github.com/MorillaLab/TopoAttention." The only seed statement is "we fixed the random seed at 42 for all analyses" (Methods, Validation strategy), about model training.

## Finding

```python
import numpy as np
rs = np.random.RandomState(42)
y = rs.binomial(1, 0.25, 252)                    # mortality_y1: 189 zeros, 63 ones
for name in variables_in_file_order:             # 36 columns
    rs.random_sample(gap)                        # 1-4 unused draws before each column
    if continuous:                               # 10 columns
        z = rs.standard_normal(252)              # 189 draws -> rows with y == 0, 63 -> rows with y == 1
        value = np.abs(a_class + b * z)
    else:                                        # 26 0/1 columns
        value = rs.binomial(1, p0, 189)  (y == 0 rows),  rs.binomial(1, p1, 63)  (y == 1 rows)
missing = rs.random_sample((36, 252)) < 0.04     # these cells are blank in S1
# S3: round(12 * np.random.RandomState(42).random_sample(35), 1)  ->  "Overall % Missing"
```

- **Fixed parameters** (not fitted): seed 42, `p = 0.25` for `mortality_y1`, the `0.04` missing-cell threshold, and `12` for S3.
- **Fitted parameters**: the paper gives no `a`, `b`, `p`. `fit_parameters.py` recovers them from the published cells (`replay.py` hard-codes them). For the 10 continuous columns, `a` (per class) and `b` are fitted to full precision (largest difference over 2,412 cells: 7.1e-15). For the 26 0/1 columns, `p` (per class) is the roundest value in the interval that reproduces the column, so those cells show consistency with the draws, not an independent recomputation.
- **Structure**: the absolute value matters (17 of 189 survivor draws in `age` are negative before it). Six continuous columns have a higher non-survivor mean; `bmi`, `mpap`, `mv_duration` and `icu_los` share one mean. Six 0/1 columns (`copd_etiology`, `diabetes`, `grade3_pgd`, `acr`, `amr`, `bad`) have clearly different `p` per class.
- The paper does not say that S1 or S3 values were simulated or generated.

Run `python replay.py`; it ends with:

```
9001 of 9001 published values reproduced (S1 non-missing cells incl. mortality_y1, plus 35 S3 values); 9072 of 9072 S1 missing/present statuses reproduced.
```

## Published vs generated values

S1 Table, first and last three rows, 5 of 37 columns (`—` = blank cell). All columns are in `compare.csv` (S1) and `compare_s3.csv`.

<table>
<tr><th rowspan="2">patient_id</th><th colspan="2">age</th><th colspan="2">bmi</th><th colspan="2">cold_ischemia_time</th><th colspan="2">saps2_day0</th><th colspan="2">mortality_y1</th></tr>
<tr><th>published</th><th>generated</th><th>published</th><th>generated</th><th>published</th><th>generated</th><th>published</th><th>generated</th><th>published</th><th>generated</th></tr>
<tr><td>P0001</td><td>1.8158</td><td>1.8158</td><td>2.7047</td><td>2.7047</td><td>1.8542</td><td>1.8542</td><td>—</td><td>—</td><td>0</td><td>0</td></tr>
<tr><td>P0002</td><td>—</td><td>—</td><td>3.0289</td><td>3.0289</td><td>4.9705</td><td>4.9705</td><td>7.3757</td><td>7.3757</td><td>1</td><td>1</td></tr>
<tr><td>P0003</td><td>2.0991</td><td>2.0991</td><td>3.1915</td><td>3.1915</td><td>1.5604</td><td>1.5604</td><td>5.4641</td><td>5.4641</td><td>0</td><td>0</td></tr>
<tr><td>P0250</td><td>3.8177</td><td>3.8177</td><td>2.2120</td><td>2.2120</td><td>—</td><td>—</td><td>5.7036</td><td>5.7036</td><td>1</td><td>1</td></tr>
<tr><td>P0251</td><td>0.7843</td><td>0.7843</td><td>4.1220</td><td>4.1220</td><td>0.3583</td><td>0.3583</td><td>4.7209</td><td>4.7209</td><td>0</td><td>0</td></tr>
<tr><td>P0252</td><td>1.2512</td><td>1.2512</td><td>3.5813</td><td>3.5813</td><td>1.5959</td><td>1.5959</td><td>4.0691</td><td>4.0691</td><td>0</td><td>0</td></tr>
</table>

S3 Table, "Overall % Missing" (35 values; first five and last three shown):

| Variable | Overall % Missing, published | 12 × u, rounded to 1 decimal | 12 × u, unrounded |
|---|---|---|---|
| Age | 4.5 | 4.5 | 4.4945 |
| Sex | 11.4 | 11.4 | 11.4086 |
| BMI | 8.8 | 8.8 | 8.7839 |
| COPD etiology | 7.2 | 7.2 | 7.1839 |
| ILD etiology | 1.9 | 1.9 | 1.8722 |
| ACR | 0.8 | 0.8 | 0.7806 |
| AMR | 11.4 | 11.4 | 11.3866 |
| Tracheotomy | 11.6 | 11.6 | 11.5876 |

## Supporting observations (`python checks.py`)

1. **Cohort size.** 252 rows, 189 with `mortality_y1` = 0 and 63 with 1, as the paper states.
2. **Precision.** 99.9% of the 2,412 non-missing continuous cells have 14 or more significant digits; `age` runs 0.02–6.73.
3. **Missing cells.** 358 of 9,072 cells (3.95%) are blank, 3–14 per variable; 56 rows have no blank. The paper reports "complete-case analysis comprising 187 patients" and S3 states "Overall missingness was 4.2%".
4. **S3 vs S1.** Across the 35 variables listed in S3 (it has no row for `other_etiology`), the "Overall % Missing" correlates 0.03 with the share missing in S1 (mean absolute difference 3.2 points; equal within 0.05 for 3 variables). The survivors and non-survivors columns correlate 0.06 and −0.04 with S1.
5. **S3 internal consistency.** "Overall" is a weighted mean of the two subgroup values, so it should lie between them; it lies outside for 14 of 35 variables. The text says "range 0–12%" but the survivors column reaches 13.5; the "Overall" summary row (4.2) differs from the column mean (5.46).
6. **Table 5 vs S1.** Cohen's d for 18 features: none is within 0.1 of S1 (e.g. acute renal failure 0.84 vs 0.21; cold ischemia time 0.15 vs 3.97; SAPS2 0.73 vs 2.94).
7. **Results text vs S1.** "Preoperative ECMO correlates with reduced survival rates": in S1 mortality is 21.9% with pre-op ECMO and 30.0% without. The text's "aged 26–30" cannot be checked: S1 `age` is not in years.

## Not explained

- The 1–4 unused draws before each column (`gap`: once 1, 21 times 2, 9 times 3, 5 times 4); I did not identify them.
- Where the values of `a`, `b`, `p` come from.
- S3 columns "Survivors", "Non-survivors" and "P-value" (35 values each) are not reproduced: `rngdetect screen --deep` (CPU) on each found no match (`screen/out_s3_col1..3`). Clipping at 0 or derivation from other draws could hide one.
- S3 summary rows Min 0.2, Max 11.6 and Mean (SD) 5.5 (3.6) equal the statistics of the reproduced column; "Overall 4.2" does not.
- The paper's other tables and figures were not checked.

## Open checks

- **Review history.** The editor's first decision letter says "the reviewers have identified substantial concerns, including the inadvertent release of patient information on the authors’ GitHub repository". A later reviewer (Reviewer #3) writes: "I appreciate that the authors acted quickly and responsibly in removing the original repository and replacing it with synthetic data and documentation after the privacy concern was raised." S1 may be that replacement, but the S1 and S3 captions do not say so. The author responses are attachments, not in the XML.
- Earlier version: ref. 17, Gouiaa F et al., *Computers in Biology and Medicine* 169:107969 (2024), "...with topological transformers", appears to be the same cohort. I did not retrieve it; compare its cohort table with S1.
- Whether the GitHub repository (MorillaLab/TopoAttention) holds the same file was not checked.
- The `p` values are inferences: other values inside the intervals reproduce the 0/1 cells equally.

## Status

- Found with `rngdetect` version 0.1.0 (Europe PMC table screen / PMC Open Access supplementary-spreadsheet screen, 2026-11-13).
- Reviewer verdict: *pending*.
- The authors and the journal have not been contacted.
- The repository documents a reproducible numerical match and does not establish how or why the values entered the paper.

## Technical notes

- Stream positions are in 53-bit uniform doubles (two 32-bit words each) of `RandomState(42)`. `mortality_y1` uses draws 0–251; the 36 columns follow in file order (age first), then the 36 × 252 missing-cell draws in variable-major order (`rs.random_sample((36, 252))`).
- `standard_normal` is NumPy's legacy polar method (2 doubles per accepted pair plus rejected pairs), so a normal column has no fixed width on the uniform stream. The screen's `normal:even` / `normal:odd` labels are the same stream from an even or odd double offset (`bmi`, `mv_duration` start at odd offsets).
- Rows take draws in row order within their class, and the two classes interleave in the file; that is why the screen found only runs of 9–15 consecutive rows.
- Fitted `a`, `b` per continuous column and the `p` intervals are printed in `screen/fit_parameters_output.txt`.

## About this reproduction

> This repository documents one paper. A short script reproduces values that the paper
> presents as data or results exactly from a standard random-number generator with a
> well-known seed. The scripts are self-contained (NumPy, and MATLAB/GNU Octave or R where the
> authors probably used that language), so you do not need to trust any detection tool: run
> them and compare the output with the published values.
>
> The match was replayed independently and reviewed against the paper's text. The scripts and
> this write-up were prepared with AI assistance (Claude Sonnet 5.5); `replay.py` fails unless every
> cell it reports as reproduced equals the published value, and any published cell that does
> not reproduce is listed under "Not explained".
>
> **Reading it.** A reproduced column shows that the published numbers equal a generator's
> output. It does not show how they got there. There can be innocent explanations, such as a
> placeholder table left in by mistake, a disclosed simulation we missed, or undisclosed
> anonymisation. The sections above state what the paper says about the values and what is
> still unexplained.

<!-- rngdetect-kit:start -->
## Generator details

Every block the `rngdetect` screen matched in this paper, with the call that regenerates it.
`rngdetect_replay_kit/` replays each block in a fresh session and checks it cell by cell against the
published values (`published_values.csv` gives each value's sheet and cell). The kit is
written automatically from the screen's fits and covers only those blocks; the sections above
cover the rest of the reproduction.

| block | where | Python (NumPy) | MATLAB / R | stream positions | values reproduced |
|---|---|---|---|---|---|
| F1B1 | , column 'cold_ischemia_time' | `np.random.seed(42)`, then `np.random.normal(1.2651317046, 0.6542638882, 3375)` | — | 3360–3374 | 15 of 15 |
| F1B2 | , column 'mpap' | `np.random.seed(42)`, then `np.random.normal(3.8657093696, 1.2769407916, 2303)` | — | 2290–2302 | 13 of 13 |
| F1B3 | , column 'bmi' | `np.random.seed(42)`, then `np.random.random_sample()`, then `np.random.normal(3.3176868601, 0.7670539503, 665)` | — | 653–664 | 12 of 12 |
| F1B4 | , column 'mpap' | `np.random.seed(42)`, then `np.random.normal(3.8657093696, 1.2769407916, 2159)` | — | 2147–2158 | 12 of 12 |
| F1B5 | , column 'mpap' | `np.random.seed(42)`, then `np.random.normal(3.8657093696, 1.2769407916, 2274)` | — | 2262–2273 | 12 of 12 |
| F1B6 | , column 'sofa_day0' | `np.random.seed(42)`, then `np.random.normal(3.8317360655, 1.8197566219, 4081)` | — | 4069–4080 | 12 of 12 |
| F1B7 | , column 'saps2_day0' | `np.random.seed(42)`, then `np.random.normal(4.2916146944, 1.0395133418, 4337)` | — | 4325–4336 | 12 of 12 |
| F1B8 | , column 'ne_duration' | `np.random.seed(42)`, then `np.random.normal(4.579071741, 1.692665424, 4591)` | — | 4579–4590 | 12 of 12 |
| F1B9 | , column 'icu_los' | `np.random.seed(42)`, then `np.random.normal(2.5604428835, 1.9110352816, 5223)` | — | 5211–5222 | 12 of 12 |
| F1B10 | , column 'saps2_day0' | `np.random.seed(42)`, then `np.random.normal(4.2916146944, 1.0395133418, 4479)` | — | 4468–4478 | 11 of 11 |
| F1B11 | , column 'ne_duration' | `np.random.seed(42)`, then `np.random.normal(4.579071741, 1.6926654238, 4706)` | — | 4695–4705 | 11 of 11 |
| F1B12 | , column 'cold_ischemia_time' | `np.random.seed(42)`, then `np.random.normal(1.2651317046, 0.6542638882, 3229)` | — | 3219–3228 | 10 of 10 |
| F1B13 | , column 'age' | `np.random.seed(42)`, then `np.random.normal(1.5846100258, 1.3352018937, 214)` | — | 205–213 | 9 of 9 |
| F1B14 | , column 'age' | `np.random.seed(42)`, then `np.random.normal(1.5846100258, 1.3352018937, 378)` | — | 369–377 | 9 of 9 |
| F1B15 | , column 'bmi' | `np.random.seed(42)`, then `np.random.random_sample()`, then `np.random.normal(3.3176868601, 0.7670539503, 756)` | — | 747–755 | 9 of 9 |
| F1B16 | , column 'bmi' | `np.random.seed(42)`, then `np.random.random_sample()`, then `np.random.normal(3.3176868601, 0.7670539503, 828)` | — | 819–827 | 9 of 9 |
| F1B17 | , column 'sofa_day0' | `np.random.seed(42)`, then `np.random.normal(3.8317360655, 1.8197566219, 4140)` | — | 4131–4139 | 9 of 9 |
| F1B18 | , column 'sofa_day0' | `np.random.seed(42)`, then `np.random.normal(3.8317360655, 1.8197566219, 4172)` | — | 4163–4171 | 9 of 9 |
| F1B19 | , column 'saps2_day0' | `np.random.seed(42)`, then `np.random.normal(4.2916146944, 1.0395133418, 4396)` | — | 4387–4395 | 9 of 9 |
| F1B20 | , column 'ne_duration' | `np.random.seed(42)`, then `np.random.normal(4.579071741, 1.692665424, 4682)` | — | 4673–4681 | 9 of 9 |
| F1B21 | , column 'mv_duration' | `np.random.seed(42)`, then `np.random.random_sample()`, then `np.random.normal(0.4096921952, 0.7939702771, 4957)` | — | 4948–4956 | 9 of 9 |
| F2B1 | , column 'Overall % Missing' | `np.random.seed(42)`, then `0 + 12 * np.random.random_sample(35)` | `rng(42)`, then `0 + 12 * rand(35, 1)` | 0–34 | 35 of 35 |

- **Stream positions** are 0-based draws after seeding. A block starting at position *k* takes
  the values that follow the first *k* draws; the code draws through the block's last position
  and keeps the block's slice (see `replay.py`).
- **Consecutive blocks.** Blocks under one seed whose positions follow on from each other are
  consistent with one run of the generator drawing them in order.
- **Normal draws** count standard-normal values (NumPy's legacy polar method, generated in pairs).
- **MATLAB.** `rng(seed); rand` gives the same stream as NumPy's `RandomState(seed).random_sample`;
  `rng('default')` is seed 5489. `replay.m` runs in MATLAB and in GNU Octave (Octave loads the
  MT19937 state file).
<!-- rngdetect-kit:end -->

## Files

| file | contents |
|---|---|
| `README.md` | this write-up |
| `PLOS-Digital-Health-2026-PMC13143088-10.1371--journal.pdig.0001050-lung-transplant-mortality.csv` | S1 Table as published (252 rows, 38 columns) |
| `s3_table_missing_data.csv` | S3 Table as published |
| `replay.py` | regenerates S1 and S3 values (NumPy only), compares every cell, writes `compare.csv` and `compare_s3.csv` |
| `fit_parameters.py` | recovers the fitted `a`, `b`, `p` and the draw gaps from the published cells; its output is in `screen/fit_parameters_output.txt` |
| `checks.py` | the supporting observations above |
| `compare.csv`, `compare_s3.csv` | published, generated, diff per cell (S1: one triplet per column) |
| `screen/` | `rngdetect screen --deep` runs on the three unreproduced S3 columns |
| `requirements.txt`, `.gitignore` | `numpy`, `scipy`; `sources/` is ignored |
| `rngdetect_replay_kit/` | the `rngdetect` replay kit: `published_values.csv` (each matched value with its sheet and cell), `replay.py`, `replay.m` (MATLAB/Octave), and the `compare.csv` they write |

## Run

```
pip install -r requirements.txt
python replay.py
python checks.py
python fit_parameters.py
cd rngdetect_replay_kit && python replay.py && octave --no-gui --quiet replay.m
```

**Funding stated** (Funding statement). "This study was supported by the National Research Association (Agence Nationale de la Recherche, ANR) under grant number Inflamex renewal 10-LABX-0017 (to IM); by the Consejería de Universidades, Ciencias y Desarrollo, fondos FEDER de la Junta de Andalucía under grant number ProyExec_0499 (to IM); and by Institute Mutualiste Montsouris funding (APC fees) (to AT). The funders had no role in study design, data collection and analysis, decision to publish, or preparation of the manuscript."

## Important

Findings discussed in this README file are presented for informational purposes only. Nothing shown or expressed is intended to be an accusation of misconduct against any party, nor should be used in place of an independent investigation by responsible authorities. We believe the material included here is accurate; however, this material has not been independently verified, audited, or tested. We cannot and do not guarantee that it is error-free. Everything here is based on publicly available information, which may be incomplete or in error. Additional information, such as raw data or clarification by the authors, could affect the information presented and any concerns expressed. So far as we know, none of the authors involved in the production of this material have any financial conflicts of interest with the research or researchers discussed.
