"""Turn the evaluation results into tables and figures (numpy + matplotlib only; works on partial results).
Usage:  python summarize.py final_results [another_results_dir ...]
Writes (in the current folder): summary.csv, table_sparse.tex, table_limited.tex, fig_sparse_metrics.png,
fig_limited.png, fig_ood.png, fig_qual.png, fig_uncert.png   (whatever the available data supports)
"""
import csv, glob, os, sys
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

dirs = sys.argv[1:] or ["final_results"]
rows = []
for d in dirs:
    p = os.path.join(d, "results.csv")
    if os.path.exists(p):
        rows += list(csv.DictReader(open(p)))
rows = [r for r in rows if r["stage"] != "tune"]
if not rows:
    sys.exit("no results found in " + str(dirs))

METH = ["fbp", "tv", "dps"]; NAME = {"fbp": "FBP", "tv": "TV", "dps": "DPS"}
groups = defaultdict(lambda: defaultdict(list))
for r in rows:
    k = (r["stage"], r["dataset"], int(r["M"]), int(r["theta"]), r["method"])
    g = groups[k]
    g["psnr"].append(float(r["psnr"])); g["SR"].append(float(r["SR"]))
    g["absFC"].append(abs(float(r["FC"]))); g["err_null"].append(float(r["err_null"])); g["err_range"].append(float(r["err_range"]))

def stat(k, m):
    v = np.array(groups[k][m], float); v = v[~np.isnan(v)]
    if len(v) == 0: return (np.nan, np.nan, 0)
    return (v.mean(), v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else np.nan, len(v))

with open("summary.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["stage", "dataset", "M", "theta", "method", "n_total", "n_finite", "psnr", "psnr_se", "SR", "SR_se", "absFC", "absFC_se", "err_null", "err_null_se", "err_range", "err_range_se"])
    for k in sorted(groups):
        out = [k[0], k[1], k[2], k[3], k[4], len(groups[k]["psnr"]), stat(k, "psnr")[2]]
        for m in ("psnr", "SR", "absFC", "err_null", "err_range"):
            mu, se, _ = stat(k, m); out += [round(mu, 4), round(se, 4)]
        w.writerow(out)
bad = [(k, len(v["psnr"]) - stat(k, "psnr")[2]) for k, v in groups.items() if len(v["psnr"]) != stat(k, "psnr")[2]]
if bad: print("WARNING: non-finite (diverged) samples were EXCLUDED from means in:", bad, "-> report these counts in the paper")
print("wrote summary.csv;", {(k[0], k[1]): len(v["psnr"]) for k, v in groups.items() if k[4] == "dps"})

def fmt(k, m, d=3):
    mu, se, _ = stat(k, m)
    return "--" if np.isnan(mu) else (f"{mu:.{d}f}" if np.isnan(se) else f"{mu:.{d}f}$\\pm${se:.{d}f}")

# ---------- LaTeX tables ----------
def table(stage, dataset, cfgs, fname, caption):
    L = ["\\begin{tabular}{@{}llcccc@{}}", "\\toprule", "setting & method & PSNR (dB) & SR & $|\\mathrm{FC}|$ & $\\|P_n e\\|$\\\\", "\\midrule"]
    for (M, Th, lab) in cfgs:
        for mth in METH:
            k = (stage, dataset, M, Th, mth)
            if k in groups:
                L.append(f"{lab if mth == 'fbp' else ''} & {NAME[mth]} & {fmt(k,'psnr',2)} & {fmt(k,'SR')} & {fmt(k,'absFC')} & {fmt(k,'err_null',2)}\\\\")
        L.append("\\addlinespace")
    L += ["\\bottomrule", "\\end{tabular}"]
    open(fname, "w").write("\n".join(L)); print("wrote", fname)
Ms = sorted({k[2] for k in groups if k[0] == "sparse"})
if Ms: table("sparse", "OrganAMNIST", [(M, 180, f"$M={M}$, $180^\\circ$") for M in Ms], "table_sparse.tex", "")
Ths = sorted({k[3] for k in groups if k[0] == "limited"})
if Ths:
    cfg = [("limited", "OrganAMNIST", 32, t, f"$M=32$, ${t}^\\circ$") for t in Ths] + [("sparse", "OrganAMNIST", 32, 180, "$M=32$, $180^\\circ$")]
    L = ["\\begin{tabular}{@{}llcccc@{}}", "\\toprule", "setting & method & PSNR (dB) & SR & $|\\mathrm{FC}|$ & $\\|P_n e\\|$\\\\", "\\midrule"]
    for (st, ds, M, Th, lab) in cfg:
        for mth in METH:
            k = (st, ds, M, Th, mth)
            if k in groups: L.append(f"{lab if mth == 'fbp' else ''} & {NAME[mth]} & {fmt(k,'psnr',2)} & {fmt(k,'SR')} & {fmt(k,'absFC')} & {fmt(k,'err_null',2)}\\\\")
        L.append("\\addlinespace")
    L += ["\\bottomrule", "\\end{tabular}"]; open("table_limited.tex", "w").write("\n".join(L)); print("wrote table_limited.tex")

# ---------- figures ----------
def errbar(ax, xs, key_fn, m, label, **kw):
    mu = np.array([stat(key_fn(x), m)[0] for x in xs]); se = np.array([stat(key_fn(x), m)[1] for x in xs])
    ax.errorbar(xs, mu, yerr=np.nan_to_num(se), marker="o", capsize=3, label=label, **kw)

if Ms:
    fig, ax = plt.subplots(1, 4, figsize=(15, 3.4))
    for a_, (m, t) in zip(ax, [("psnr", "PSNR (dB)"), ("SR", "signal recovery SR (omission)"), ("absFC", "|false contrast| (hallucination)"), ("err_null", "null-space error $\\|P_n e\\|$")]):
        for mth in METH: errbar(a_, Ms, lambda M, mth=mth: ("sparse", "OrganAMNIST", M, 180, mth), m, NAME[mth])
        a_.set_xscale("log", base=2); a_.set_xlabel("number of views M"); a_.set_title(t, fontsize=10)
    ax[1].axhline(1, color="gray", ls=":"); ax[0].legend()
    plt.tight_layout(); plt.savefig("fig_sparse_metrics.png", dpi=150); plt.close(); print("wrote fig_sparse_metrics.png")

if Ths:
    xs = sorted(Ths) + [180]
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.4))
    def kf(Th, mth): return ("sparse", "OrganAMNIST", 32, 180, mth) if Th == 180 else ("limited", "OrganAMNIST", 32, Th, mth)
    for a_, (m, t) in zip(ax, [("SR", "signal recovery SR"), ("absFC", "|false contrast|"), ("err_null", "null-space error")]):
        for mth in METH: errbar(a_, xs, lambda Th, mth=mth: kf(Th, mth), m, NAME[mth])
        a_.set_xlabel("angular range (deg), M=32 views"); a_.set_title(t, fontsize=10)
    ax[0].legend(); plt.tight_layout(); plt.savefig("fig_limited.png", dpi=150); plt.close(); print("wrote fig_limited.png")

ood_M = sorted({k[2] for k in groups if k[0] == "ood"})
if ood_M:
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.2)); w = 0.35
    for a_, (m, t) in zip(ax, [("psnr", "PSNR (dB)"), ("SR", "SR"), ("absFC", "|FC|")]):
        for j, (st, ds, lab) in enumerate([("sparse", "OrganAMNIST", "in-distribution (axial)"), ("ood", "OrganCMNIST", "out-of-distribution (coronal)")]):
            mu = [stat((st, ds, M, 180, "dps"), m)[0] for M in ood_M]; se = np.nan_to_num([stat((st, ds, M, 180, "dps"), m)[1] for M in ood_M])
            a_.bar(np.arange(len(ood_M)) + j * w, mu, w, yerr=se, capsize=3, label=lab)
        a_.set_xticks(np.arange(len(ood_M)) + w / 2); a_.set_xticklabels([f"M={M}" for M in ood_M]); a_.set_title(t + " (DPS)", fontsize=10)
    ax[0].legend(fontsize=8); plt.tight_layout(); plt.savefig("fig_ood.png", dpi=150); plt.close(); print("wrote fig_ood.png")

# qualitative grid (slice 0): rows = M, columns = truth, FBP, TV, DPS
files = []
for d in dirs:
    for M in Ms:
        f = os.path.join(d, f"recons_sparse_OrganAMNIST_M{M}_T180.npz")
        if os.path.exists(f): files.append((M, f))
if files:
    files = sorted(dict(files).items())
    fig, ax = plt.subplots(len(files), 4, figsize=(8, 2 * len(files)), squeeze=False)
    for i, (M, f) in enumerate(files):
        z = np.load(f)
        for j, (key, t) in enumerate([("truth_plus", "truth (+lesion)"), ("fbp", "FBP"), ("tv", "TV"), ("dps", "DPS")]):
            if key in z.files:
                ax[i, j].imshow(z[key][0], cmap="gray", vmin=0, vmax=1)
            if i == 0: ax[i, j].set_title(t, fontsize=10)
            ax[i, j].axis("off")
        ax[i, 0].text(-0.1, 0.5, f"M={M}", transform=ax[i, 0].transAxes, ha="right", va="center")
    plt.tight_layout(); plt.savefig("fig_qual.png", dpi=150); plt.close(); print("wrote fig_qual.png")

for d in dirs:
    f = os.path.join(d, "uncertainty.npz"); c = os.path.join(d, "uncertainty.csv")
    if os.path.exists(f):
        z = np.load(f); k = min(3, len(z["truth"]))
        fig, ax = plt.subplots(k, 4, figsize=(8, 2 * k), squeeze=False)
        for i in range(k):
            for j, (img, t) in enumerate([(z["truth"][i], "truth"), (z["mean"][i], "DPS mean"), (z["std"][i], "sample std"), (np.abs(z["mean"][i] - z["truth"][i]), "|mean - truth|")]):
                ax[i, j].imshow(img, cmap="gray" if j < 2 else "magma"); ax[i, j].axis("off")
                if i == 0: ax[i, j].set_title(t, fontsize=10)
        plt.tight_layout(); plt.savefig("fig_uncert.png", dpi=150); plt.close(); print("wrote fig_uncert.png")
    if os.path.exists(c):
        v = [float(r["corr_std_abserr"]) for r in csv.DictReader(open(c))]
        print(f"uncertainty: corr(std, |error|) mean {np.mean(v):.3f} over {len(v)} slices (min {np.min(v):.3f}, max {np.max(v):.3f})")
