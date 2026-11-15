"""Consistency checks on the published S1 and S3 Tables that need no random-number generator.
Run:  python checks.py      (numpy only)
"""

import csv
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
S1 = next(HERE.glob("PLOS-*.csv"))
S3 = HERE / "s3_table_missing_data.csv"

rows = list(csv.DictReader(open(S1, newline="", encoding="utf-8")))
cols = list(rows[0].keys())
data = {c: np.array([float(r[c]) if r[c] != "" else np.nan for r in rows]) for c in cols[1:]}
raw = {c: [r[c] for r in rows] for c in cols}
y = data["mortality_y1"].astype(int)
VAR = [c for c in cols[1:] if c != "mortality_y1"]
BIN = [c for c in VAR if set(np.unique(data[c][~np.isnan(data[c])])) <= {0.0, 1.0}]
CONT = [c for c in VAR if c not in BIN]
s3_all = list(csv.reader(open(S3, newline="", encoding="utf-8")))
s3 = [dict(zip(s3_all[0], r)) for r in s3_all[1:36]]       # 35 variable rows
s3_tail = s3_all[36:]                                       # Overall, Min, Max, Mean (SD)

# S3 variable label -> S1 column
MAP = {"Age": "age", "Sex": "sex", "BMI": "bmi", "COPD etiology": "copd_etiology",
       "ILD etiology": "ild_etiology", "CF etiology": "cf_etiology", "Diabetes": "diabetes",
       "CAD": "cad", "mPAP": "mpap", "CMV mismatch": "cmv_mismatch", "Pre-op ECMO": "preop_ecmo",
       "HELT": "helt", "Double LT": "double_lt", "Cold ischemia time": "cold_ischemia_time",
       "TEA": "tea", "Intraop ECMO": "intraop_ecmo", "Intraop transfusion": "intraop_transfusion",
       "SOFA score Day 0": "sofa_day0", "SAPS2 Day 0": "saps2_day0", "NE duration": "ne_duration",
       "MV duration": "mv_duration", "ICU LOS": "icu_los", "ECMO duration": "ecmo_duration",
       "Grade 3 PGD": "grade3_pgd", "Acute renal failure": "acute_renal_failure", "RRT": "rrt",
       "Bacteremia": "bacteremia", "Pneumonia": "pneumonia", "VAP ESBL PA": "vap_esbl_pa",
       "Pleural empyema": "pleural_empyema", "BAD": "bad", "Bronchial stenosis": "bronchial_stenosis",
       "ACR": "acr", "AMR": "amr", "Tracheotomy": "tracheotomy"}

print("1. Cohort size and outcome (paper: 252 patients, 189 survivors, 63 non-survivors)")
print(f"   rows {len(rows)}, mortality_y1 = 0: {(y == 0).sum()}, = 1: {(y == 1).sum()} "
      f"({(y == 1).mean():.4f} of the rows)")

print("2. Precision of the continuous columns (10 columns)")
sig = []
for c in CONT:
    for t in raw[c]:
        if t != "":
            digits = t.replace(".", "").lstrip("0").replace("-", "")
            sig.append(len(digits.rstrip("0")))
sig = np.array(sig)
print(f"   {len(sig)} non-missing cells; significant digits per cell: min {sig.min()}, "
      f"median {int(np.median(sig))}, max {sig.max()}; {np.mean(sig >= 14):.1%} have 14 or more")

print("3. Ranges of the continuous columns (all cells > 0, none negative)")
for c in CONT:
    v = data[c][~np.isnan(data[c])]
    print(f"   {c:20s} min {v.min():9.4f}  max {v.max():8.4f}  mean {v.mean():7.3f}  sd {v.std(ddof=1):6.3f}")
print("   (the paper's text speaks of patients 'aged 26-30' and 'under 24'; the S1 column 'age' is "
      "0.02-6.73, so it is not in years)")

print("4. Survivors vs non-survivors, continuous columns: mean (sd) and Cohen's d (non-survivors - survivors)")


def cohen_d(c):
    a, b = data[c][y == 1], data[c][y == 0]
    a, b = a[~np.isnan(a)], b[~np.isnan(b)]
    sp = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
    return (a.mean() - b.mean()) / sp


for c in CONT:
    a, b = data[c][y == 0], data[c][y == 1]
    a, b = a[~np.isnan(a)], b[~np.isnan(b)]
    print(f"   {c:20s} survivors {a.mean():6.3f} ({a.std(ddof=1):5.3f})  non-survivors {b.mean():6.3f} "
          f"({b.std(ddof=1):5.3f})  d = {cohen_d(c):5.2f}")

print("5. 0/1 columns (26): proportion of ones, survivors vs non-survivors")
for c in BIN:
    a, b = data[c][y == 0], data[c][y == 1]
    a, b = a[~np.isnan(a)], b[~np.isnan(b)]
    print(f"   {c:20s} {a.mean():.3f} vs {b.mean():.3f}   d = {cohen_d(c):5.2f}")

print("6. Table 5 (Effect Sizes ... Top Predictive Features) against S1")
T5 = [("Acute Renal Failure", "acute_renal_failure", 0.84), ("Mechanical Ventilation Duration", "mv_duration", 0.79),
      ("SAPS2 Score at Day 0", "saps2_day0", 0.73), ("ICU Length of Stay", "icu_los", 0.71),
      ("Antibody-mediated Rejection", "amr", 0.68), ("ECMO Duration", "ecmo_duration", 0.65),
      ("Age", "age", 0.52), ("SOFA Score at Day 0", "sofa_day0", 0.49),
      ("Norepinephrine Duration", "ne_duration", 0.47), ("Grade 3 Primary Graft Dysfunction", "grade3_pgd", 0.44),
      ("Pre-operative ECMO", "preop_ecmo", 0.41), ("Double Lung Transplantation", "double_lt", 0.38),
      ("COPD Etiology", "copd_etiology", 0.35), ("Thoracic Epidural Analgesia", "tea", -0.32),
      ("CMV Mismatch", "cmv_mismatch", -0.28), ("Body Mass Index", "bmi", 0.24),
      ("Male Sex", "sex", 0.18), ("Cold Ischemia Time", "cold_ischemia_time", 0.15)]
close = 0
for label, c, d_paper in T5:
    d_s1 = cohen_d(c)
    close += abs(d_s1 - d_paper) <= 0.1
    print(f"   {label:34s} Table 5 d = {d_paper:5.2f}   S1 d = {d_s1:5.2f}")
print(f"   {close} of {len(T5)} features have an S1 Cohen's d within 0.1 of Table 5 "
      "(for 'Male Sex', S1 'sex' is coded 0/1 without a key)")

print("7. Missing values in S1 (36 variables x 252 rows)")
miss = np.array([np.isnan(data[c]) for c in VAR])
per_var = miss.sum(axis=1)
complete = int((~miss.any(axis=0)).sum())
print(f"   {miss.sum()} of {miss.size} cells missing = {miss.mean():.2%}; per variable {per_var.min()}-{per_var.max()} "
      f"({per_var.max() / 252:.1%} at most); mortality_y1 has none")
print(f"   rows with no missing value: {complete} "
      "(paper: 'complete-case analysis comprising 187 patients'; S3 text: 'overall missingness was 4.2%')")

print("8. S3 Table against S1")
ov = np.array([float(r["Overall % Missing"]) for r in s3])
sv = np.array([float(r["Survivors (n=189) % Missing"]) for r in s3])
nv = np.array([float(r["Non-survivors (n=63) % Missing"]) for r in s3])
s1_ov = np.array([100 * np.isnan(data[MAP[r["Variable"]]]).mean() for r in s3])
s1_sv = np.array([100 * np.isnan(data[MAP[r["Variable"]]][y == 0]).mean() for r in s3])
s1_nv = np.array([100 * np.isnan(data[MAP[r["Variable"]]][y == 1]).mean() for r in s3])
print(f"   S3 lists {len(s3)} variables; S1 has {len(VAR)} (S3 has no row for other_etiology)")
print(f"   'Overall % Missing' vs the share missing in S1: correlation {np.corrcoef(ov, s1_ov)[0, 1]:.2f}, "
      f"mean |difference| {np.abs(ov - s1_ov).mean():.2f} points, equal within 0.05 for "
      f"{int((np.abs(ov - s1_ov) <= 0.05).sum())} of {len(s3)} variables")
print(f"   survivors column vs S1: correlation {np.corrcoef(sv, s1_sv)[0, 1]:.2f};  "
      f"non-survivors column vs S1: correlation {np.corrcoef(nv, s1_nv)[0, 1]:.2f}")
lo, hi = np.minimum(sv, nv), np.maximum(sv, nv)
outside = (ov < lo - 0.051) | (ov > hi + 0.051)
wmean = (189 * sv + 63 * nv) / 252
print(f"   'Overall' must lie between the two subgroup values (it is their weighted mean): "
      f"outside for {int(outside.sum())} of {len(s3)} variables; largest gap between the weighted mean "
      f"and 'Overall' {np.abs(wmean - ov).max():.2f} points")
print(f"   column 'Overall % Missing': min {ov.min()}, max {ov.max()}, mean {ov.mean():.2f}, sd {ov.std(ddof=1):.2f}"
      f"   (printed summary rows: {[r[:2] for r in s3_tail]})")
print(f"   subgroup columns: survivors max {sv.max()}, non-survivors max {nv.max()} "
      "(paper text: 'overall missingness of 4.2% (range 0-12%)')")

print("9. Statements in the Results about S1 variables")
for c, text in (("preop_ecmo", "Preoperative ECMO correlates with reduced survival rates"),
                ("bronchial_stenosis", "bronchial fistula ... with over 80% mortality")):
    m1 = y[data[c] == 1].mean()
    m0 = y[data[c] == 0].mean()
    print(f"   {c}: mortality {m1:.1%} when 1 (n={int((data[c] == 1).sum())}), {m0:.1%} when 0 "
          f"(n={int((data[c] == 0).sum())})   [{text}]")
