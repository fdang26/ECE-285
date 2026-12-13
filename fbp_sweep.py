"""FBP sparse-view / limited-angle figures and null-space sizes (CPU only, about 10 minutes).
Outputs: fig_fbp_sweep.png, fig_nullspace.png, nullspace_table.csv
Usage:   python fbp_sweep.py --n 64
"""
import argparse, csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from ct_utils import build_operator, select_views, fbp, load_slices

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=64)
args = ap.parse_args()
n = args.n

A, theta = build_operator(n)                      # (180, nd, n*n)
nd = A.shape[1]
x_all, src = load_slices(n, count=4)
x = x_all[0]
print("data source:", src, "| n_det =", nd)

def measure(idx):
    return A[idx].reshape(len(idx), nd, n * n) @ x.reshape(-1)   # (M, nd)

# ---------- Figure 1: FBP reconstructions ----------
sparse_M = [8, 16, 32, 64, 180]
lim_ranges = [30, 60, 90, 120, 180]
lim_M = 30
fig, ax = plt.subplots(3, 5, figsize=(14, 8.5))
for j, M in enumerate(sparse_M):
    idx = select_views(theta, M, 180)
    rec = fbp(measure(idx), theta[idx], n)
    ax[0, j].imshow(rec, cmap="gray", vmin=0, vmax=1); ax[0, j].set_title(f"sparse-view: M={M} over 180°")
    ax[1, j].imshow(measure(idx).T, cmap="gray", aspect="auto"); ax[1, j].set_title("sinogram (detector × view)")
for j, R in enumerate(lim_ranges):
    idx = select_views(theta, lim_M, R)
    rec = fbp(measure(idx), theta[idx], n)
    ax[2, j].imshow(rec, cmap="gray", vmin=0, vmax=1); ax[2, j].set_title(f"limited-angle: M={lim_M} over {R}°")
for a in ax.ravel(): a.axis("off")
plt.tight_layout(); plt.savefig("fig_fbp_sweep.png", dpi=150); plt.close()

# ---------- Figure 2: how big is the unmeasured (null) space? ----------
def eff_rank_fraction(idx, tol=1e-3):
    Asub = A[idx].reshape(-1, n * n).astype(np.float64)
    G = Asub.T @ Asub
    ev = np.linalg.eigvalsh(G)
    sv = np.sqrt(np.clip(ev, 0, None))
    r = int((sv > tol * sv.max()).sum())
    return r, Asub.shape[0]

rows = []
for M in [4, 8, 16, 32, 64, 128, 180]:
    r, nrows = eff_rank_fraction(select_views(theta, M, 180))
    rows.append(("sparse-view", M, 180, nrows, r, 1 - r / (n * n)))
for R in [30, 45, 60, 90, 120, 180]:
    r, nrows = eff_rank_fraction(select_views(theta, lim_M, R))
    rows.append(("limited-angle", lim_M, R, nrows, r, 1 - r / (n * n)))
with open("nullspace_table.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["setting", "M", "range_deg", "n_equations", "effective_rank(tol=1e-3)", "null_fraction"])
    w.writerows(rows)
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
s = [r for r in rows if r[0] == "sparse-view"]; l = [r for r in rows if r[0] == "limited-angle"]
ax[0].plot([r[1] for r in s], [r[5] for r in s], "o-"); ax[0].set_xscale("log", base=2)
ax[0].set_xlabel("number of views M (over 180°)"); ax[0].set_ylabel("fraction of image space unmeasured"); ax[0].set_title("sparse-view")
ax[1].plot([r[2] for r in l], [r[5] for r in l], "o-")
ax[1].set_xlabel(f"angular range (deg), M={lim_M} views"); ax[1].set_title("limited-angle")
plt.tight_layout(); plt.savefig("fig_nullspace.png", dpi=150)
for r in rows: print(r)
