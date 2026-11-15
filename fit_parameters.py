"""Recover the parameters of the recipe in replay.py from the published S1 Table and the
seed-42 stream (NumPy only). replay.py has the printed result hard-coded.

What it does, column by column in the order of the file:
  1. mortality_y1 is compared with RandomState(42).binomial(1, 0.25, 252).
  2. Walking along the stream from there, every other column takes 252 consecutive draws: the 189
     rows with mortality_y1 == 0 take the first 189 (in row order), the 63 rows with
     mortality_y1 == 1 the next 63. A few unused draws ("gap", in 53-bit uniform doubles) sit
     in front of each column; the script finds the smallest gap that works.
  3. continuous column: value = |a_class + b * z| with z the standard-normal draws; a_0, a_1 and
     b are fitted by least squares to the rows with z > 0.7 (where the absolute value does not
     matter) and then checked against every non-missing cell of the column.
  4. 0/1 column: value = 1 where the uniform draw exceeds 1 - p (numpy's binomial(1, p) rule), or
     lies below p when p > 0.5. The script reports the interval of p values that reproduces the
     class's cells and the roundest number inside it.
  5. The missing cells are compared with RandomState uniform draws after the last column.
Run: python fit_parameters.py        (about a minute)
"""

import csv
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
rows = list(csv.DictReader(open(next(HERE.glob("PLOS-*.csv")), newline="", encoding="utf-8")))
COLS = list(rows[0].keys())
VAR = [c for c in COLS if c not in ("patient_id", "mortality_y1")]
col = {c: np.array([float(r[c]) if r[c] != "" else np.nan for r in rows]) for c in COLS[1:]}
y = col["mortality_y1"].astype(int)
N, N0, N1 = len(rows), int((y == 0).sum()), int((y == 1).sum())


def is_binary(c):
    return set(np.unique(col[c][~np.isnan(col[c])])) <= {0.0, 1.0}


def roundest(lo, hi):
    """The number with the fewest decimals strictly inside (lo, hi)."""
    for dec in range(0, 7):
        step = 10.0 ** -dec
        k = math.floor(lo / step) + 1
        if k * step < hi - 1e-12:
            return round(k * step, dec)
    return round((lo + hi) / 2, 7)


rs = np.random.RandomState(42)
assert (rs.binomial(1, 0.25, N) == y).all()
print(f"mortality_y1 = RandomState(42).binomial(1, 0.25, {N}): all {N} cells equal")
table = {}
for c in VAR:
    state = rs.get_state()
    found = None
    for gap in range(0, 9):
        rs.set_state(state)
        if gap:
            rs.random_sample(gap)
        if is_binary(c):
            u = rs.random_sample(N)
            out, ok = [], True
            for k, sl in ((0, slice(0, N0)), (1, slice(N0, N))):
                v = col[c][y == k]
                w = u[sl]
                m = ~np.isnan(v)
                ones, zeros = w[m & (v == 1)], w[m & (v == 0)]
                if ones.size == 0 or zeros.size == 0:
                    ok = False
                    break
                if ones.min() > zeros.max():          # ones where u > 1 - p
                    out.append(("hi", 1 - ones.min(), 1 - zeros.max()))
                elif ones.max() < zeros.min():        # ones where u <= p  (p > 0.5)
                    out.append(("lo", ones.max(), zeros.min()))
                else:
                    ok = False
                    break
            if ok:
                found = (gap, "binary", out)
                break
        else:
            z = rs.standard_normal(N)
            par, ok = [], True
            for k, sl in ((0, slice(0, N0)), (1, slice(N0, N))):
                v, zz = col[c][y == k], z[sl]
                m = ~np.isnan(v) & (zz > 0.7)
                A = np.vstack([np.ones(m.sum()), zz[m]]).T
                (a, b), *_ = np.linalg.lstsq(A, v[m], rcond=None)
                par.append((a, b))
                mm = ~np.isnan(v)
                if np.abs(np.abs(a + b * zz[mm]) - v[mm]).max() > 1e-9:
                    ok = False
                    break
            if ok:
                found = (gap, "normal", par)
                break
    gap, kind, par = found
    if kind == "normal":
        (a0, b0), (a1, b1) = par
        table[c] = (gap, kind, a0, a1, 0.5 * (b0 + b1))
        print(f"{c:22s} gap {gap}  |a + b*z|  a_surv={float(a0)!r}  a_non={float(a1)!r}  b={float(0.5*(b0+b1))!r}")
    else:
        ps = []
        for kind2, lo, hi in par:
            ps.append(roundest(lo, hi))
        table[c] = (gap, kind, ps)
        print(f"{c:22s} gap {gap}  0/1: p_surv in ({par[0][1]:.4f}, {par[0][2]:.4f}) -> {ps[0]};"
              f"  p_non in ({par[1][1]:.4f}, {par[1][2]:.4f}) -> {ps[1]}   [{par[0][0]}/{par[1][0]}]")
# missing cells
u = rs.random_sample(len(VAR) * N).reshape(len(VAR), N)   # one row of 252 draws per variable
miss = np.array([np.isnan(col[c]) for c in VAR])
print(f"missing cells: {int(miss.sum())} of {miss.size}; "
      f"largest u among missing {u[miss].max():.5f}, smallest u among present {u[~miss].min():.5f}")
print("=> every missing cell has u < 0.04 and every present cell u >= 0.04:",
      bool(u[miss].max() < 0.04 <= u[~miss].min()))
