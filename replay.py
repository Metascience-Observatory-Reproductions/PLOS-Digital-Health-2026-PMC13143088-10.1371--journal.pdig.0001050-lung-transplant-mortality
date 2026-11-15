"""Regenerate S1 Table and S3 Table of PMC13143088 from numpy.random.RandomState(42).

Paper: "Early identification of high-risk individuals for mortality after lung transplantation:
A retrospective cohort study with topological feature engineering", PLOS Digital Health 2026,
https://doi.org/10.1371/journal.pdig.0001050

S1 Table (supplementary file pdig.0001050.s011.csv, transcribed in <repo name>.csv): 252 "patients"
P0001-P0252 with 36 variables and mortality_y1. One program, seeded once with 42, produces it:

  1. mortality_y1 = rs.binomial(1, 0.25, 252)                      (189 zeros, 63 ones)
  2. for each variable, in file order, 252 consecutive draws, each column preceded by a few unused
     draws ("gap", in uniform doubles). The 189 rows with mortality_y1 == 0 take the first 189
     draws of the column in row order, the 63 rows with mortality_y1 == 1 take the last 63:
       continuous (10 columns): value = abs(a_class + b * N(0, 1))
       0/1        (26 columns): value = rs.binomial(1, p_class, n_class)
  3. missing cells: rs.random_sample((36, 252)) < 0.04, drawn after the last column.

S3 Table (pdig.0001050.s013.csv): "Overall % Missing" = round(12 * u, 1) for 35 variables, u the
first 35 uniform draws of a fresh RandomState(42).

The values of a, b (continuous) and p (0/1) are NOT stated in the paper. They were fitted to the
published cells by fit_parameters.py (fitted to 1e-13 or better for the continuous columns;
the p given here is the roundest value inside the interval that reproduces the column).
Fixed, not fitted: seed 42, p = 0.25 for mortality_y1, threshold 0.04 for missingness, 12 for S3.

Run:  python replay.py     (needs only numpy; exits non-zero if any cell fails to reproduce)
Writes compare.csv (S1: published, generated, diff for every column) and compare_s3.csv.
"""

import csv
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
S1_CSV = next(HERE.glob("PLOS-*.csv"))
S3_CSV = HERE / "s3_table_missing_data.csv"
N = 252
TOL = 1e-9          # continuous cells: |published - generated| must be below this

# (column, unused doubles before it, kind, parameters)
#   normal: (a for mortality_y1 == 0, a for mortality_y1 == 1, b);  binary: (p for 0, p for 1)
PARAMS = [
    ("age", 4, "normal", (1.5846100257813873, 2.9235955191535727, 1.3352018936875263)),
    ("sex", 2, "binary", (0.238, 0.2)),
    ("bmi", 3, "normal", (3.317686860083552, 3.317686860083552, 0.7670539503046282)),
    ("copd_etiology", 3, "binary", (0.11, 0.7)),
    ("ild_etiology", 2, "binary", (0.4, 0.4)),
    ("cf_etiology", 2, "binary", (0.24, 0.24)),
    ("other_etiology", 2, "binary", (0.244, 0.24)),
    ("diabetes", 3, "binary", (0.122, 0.51)),
    ("cad", 2, "binary", (0.33, 0.33)),
    ("mpap", 3, "normal", (3.865709369593359, 3.865709369593359, 1.2769407915688666)),
    ("cmv_mismatch", 2, "binary", (0.3, 0.304)),
    ("preop_ecmo", 2, "binary", (0.493, 0.5)),
    ("helt", 2, "binary", (0.385, 0.4)),
    ("double_lt", 2, "binary", (0.213, 0.21)),
    ("cold_ischemia_time", 2, "normal", (1.2651317046012664, 3.9962564709456747, 0.6542638882362153)),
    ("tea", 2, "binary", (0.22, 0.22)),
    ("intraop_ecmo", 2, "binary", (0.48, 0.46)),
    ("intraop_transfusion", 2, "binary", (0.403, 0.4)),
    ("sofa_day0", 4, "normal", (3.831736065523263, 5.6445691386713, 1.8197566219122017)),
    ("saps2_day0", 4, "normal", (4.291614694394291, 6.981342865215312, 1.0395133418346014)),
    ("ne_duration", 4, "normal", (4.579071740953723, 6.584822781084889, 1.6926654237900858)),
    ("mv_duration", 1, "normal", (0.40969219519073047, 0.40969219519073047, 0.7939702770526427)),
    ("icu_los", 3, "normal", (2.56044288349332, 2.56044288349332, 1.9110352815848475)),
    ("ecmo_duration", 4, "normal", (0.37763543012943396, 3.03279786509084, 1.1415036287362543)),
    ("grade3_pgd", 3, "binary", (0.281, 0.7)),
    ("acute_renal_failure", 2, "binary", (0.2, 0.22)),
    ("rrt", 2, "binary", (0.45, 0.44)),
    ("bacteremia", 2, "binary", (0.32, 0.33)),
    ("pneumonia", 2, "binary", (0.38, 0.383)),
    ("vap_esbl_pa", 2, "binary", (0.42, 0.42)),
    ("pleural_empyema", 2, "binary", (0.34, 0.34)),
    ("bad", 3, "binary", (0.3, 0.4)),
    ("bronchial_stenosis", 2, "binary", (0.41, 0.4)),
    ("acr", 3, "binary", (0.27, 0.6)),
    ("amr", 3, "binary", (0.13, 0.41)),
    ("tracheotomy", 2, "binary", (0.37, 0.37)),
]

# --- the generating recipe ---------------------------------------------------------------
rs = np.random.RandomState(42)
y = rs.binomial(1, 0.25, N)                       # mortality_y1
n0, n1 = int((y == 0).sum()), int((y == 1).sum())  # 189, 63
gen = {"mortality_y1": y.astype(float)}
for name, gap, kind, par in PARAMS:
    if gap:
        rs.random_sample(gap)                     # draws that no published value uses
    v = np.empty(N)
    if kind == "normal":
        a0, a1, b = par
        z = rs.standard_normal(N)                 # one N(0, 1) per row
        v[y == 0] = np.abs(a0 + b * z[:n0])       # first 189 draws: rows with mortality_y1 == 0
        v[y == 1] = np.abs(a1 + b * z[n0:])       # last 63 draws: rows with mortality_y1 == 1
    else:
        p0, p1 = par
        v[y == 0] = rs.binomial(1, p0, n0)
        v[y == 1] = rs.binomial(1, p1, n1)
    gen[name] = v
missing = rs.random_sample((len(PARAMS), N)) < 0.04
for j, (name, *_rest) in enumerate(PARAMS):
    gen[name] = np.where(missing[j], np.nan, gen[name])

# --- compare with the published S1 Table -------------------------------------------------
with open(S1_CSV, newline="", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))
cols = list(rows[0].keys())
assert len(rows) == N and [c for c in cols[1:] if c != "mortality_y1"] == [p[0] for p in PARAMS]
pub = {c: np.array([float(r[c]) if r[c] != "" else np.nan for r in rows]) for c in cols[1:]}

header = ["patient_id"]
for c in cols[1:]:
    header += [f"{c}_published", f"{c}_generated", f"{c}_diff"]
out_rows = [[r["patient_id"]] for r in rows]
n_ok = n_bad = 0
cnt = {"mortality": [0, 0], "normal": [0, 0], "binary": [0, 0]}     # [reproduced, cells]
n_miss_ok = n_miss_bad = 0
bad = []
for c in cols[1:]:
    kind = next((p[2] for p in PARAMS if p[0] == c), "mortality")
    for i in range(N):
        p, g = pub[c][i], gen[c][i]
        if np.isnan(p) or np.isnan(g):
            if np.isnan(p) == np.isnan(g):
                n_miss_ok += 1
            else:
                n_miss_bad += 1
                bad.append((c, rows[i]["patient_id"], p, g))
            out_rows[i] += ["" if np.isnan(p) else repr(float(p)), "" if np.isnan(g) else repr(float(g)), ""]
            continue
        d = p - g
        ok = abs(d) <= TOL if kind == "normal" else d == 0
        n_ok += ok
        n_bad += (not ok)
        cnt[kind][0] += ok
        cnt[kind][1] += 1
        if not ok:
            bad.append((c, rows[i]["patient_id"], p, g))
        out_rows[i] += [repr(float(p)), repr(float(g)), "0" if d == 0 else f"{d:.2e}"]
with open(HERE / "compare.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(header)
    w.writerows(out_rows)

# --- S3 Table, column "Overall % Missing" ------------------------------------------------
with open(S3_CSV, newline="", encoding="utf-8") as f:
    s3 = list(csv.DictReader(f))[:35]             # the 35 variable rows; the last four are summaries
u = np.random.RandomState(42).random_sample(35)
s3_ok = 0
s3_out = []
for r, ui in zip(s3, u):
    p = float(r["Overall % Missing"])
    g = 12.0 * ui
    ok = round(g, 1) == p                         # printed with one decimal
    s3_ok += ok
    if not ok:
        bad.append(("S3 Overall % Missing", r["Variable"], p, g))
    s3_out.append([r["Variable"], repr(float(p)), repr(float(g)), f"{p - g:.2e}"])
with open(HERE / "compare_s3.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["Variable", "Overall % Missing_published", "Overall % Missing_generated",
                "Overall % Missing_diff"])
    w.writerows(s3_out)

# --- summary -----------------------------------------------------------------------------
print(f"S1 mortality_y1: {cnt['mortality'][0]} of {cnt['mortality'][1]} equal "
      "(binomial(1, 0.25, 252), fixed parameters)")
print(f"S1 continuous columns (10): {cnt['normal'][0]} of {cnt['normal'][1]} non-missing cells "
      f"within {TOL:g} (fitted a, b)")
print(f"S1 0/1 columns (26): {cnt['binary'][0]} of {cnt['binary'][1]} non-missing cells equal (fitted p)")
print(f"S1 missing cells: {N * len(PARAMS) - n_miss_bad} of {N * len(PARAMS)} variable cells have the published "
      f"missing/present status (missing where rand < 0.04: {int(missing.sum())} missing)")
print(f"S3 'Overall % Missing': {s3_ok} of 35 equal round(12 * u, 1)")
total = n_ok + s3_ok
total_n = n_ok + n_bad + 35
print(f"{total} of {total_n} published values reproduced "
      f"(S1 non-missing cells incl. mortality_y1, plus 35 S3 values); "
      f"{N * len(PARAMS) - n_miss_bad} of {N * len(PARAMS)} S1 missing/present statuses reproduced.")
for b in bad[:10]:
    print("MISMATCH", b)
sys.exit(0 if (not bad and n_miss_bad == 0) else 1)
