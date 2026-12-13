"""Evaluation of FBP, TV and DPS on sparse-view and limited-angle CT with inserted lesions (resumable, time-boxed).

Stages (run in this order; choose with --stages):
  tune     pick one DPS step size zeta and the TV weight lambda on the VALIDATION split at M=16 (by PSNR)
  tunem    pick zeta separately for each M in {8,16,32,64} on the VALIDATION split (grid set by --zgrid)
  sparse   M in {8,16,32,64} over 180 deg, FBP vs TV vs DPS, lesion tests + PSNR + null-space error split
  limited  M=32 over {45,90,135} deg (compare with sparse M=32 = 180 deg)
  uncert   M=16, K posterior samples per slice: does the sample spread track the error?
  ood      prior trained on axial slices, tested on coronal slices (OrganCMNIST), M in {16,32}

Everything is appended to <outdir>/results.csv after every chunk, so you can stop it any time and
re-run the same command: finished slices are skipped.   Quick check first:  python final_eval.py --smoke
Per-M zeta is used when <outdir>/tuned_by_M.json exists (stage tunem); otherwise the single zeta from tuned.json.
"""
import argparse, csv, json, os, sys, time, traceback
import numpy as np
import torch
from skimage.metrics import peak_signal_noise_ratio as psnr_fn
from diffusers import DDPMScheduler
from ct_utils import build_operator, select_views, fbp, load_slices
from train_ddpm import make_model

p = argparse.ArgumentParser()
p.add_argument("--n", type=int, default=64)
p.add_argument("--ckpt", default="ddpm_ema.pt")
p.add_argument("--outdir", default="final_results")
p.add_argument("--stages", default="tune,tunem,sparse,limited,uncert,ood")
p.add_argument("--slices", type=int, default=64)        # test slices per configuration
p.add_argument("--chunk", type=int, default=8)          # slices per GPU batch (each makes 2 images: +/- lesion)
p.add_argument("--stride", type=int, default=5)         # 1000/stride DPS steps
p.add_argument("--zgrid", default="0.5,1,2,3,4")        # zeta grid for per-M tuning (stage tunem)
p.add_argument("--sigma", type=float, default=0.01)
p.add_argument("--K", type=int, default=4)              # posterior samples per slice (uncert stage)
p.add_argument("--max-minutes", type=float, default=600)
p.add_argument("--smoke", action="store_true")
a = p.parse_args()
TV_IT = 300
if a.smoke:
    a.slices, a.chunk, a.stride, a.K, TV_IT = 2, 2, 50, 2, 20
    a.outdir += "_smoke"

n, N = a.n, a.n * a.n
torch.manual_seed(0); np.random.seed(0)
os.makedirs(a.outdir, exist_ok=True)
dev = "cuda" if torch.cuda.is_available() else "cpu"
if dev == "cuda":
    try:   # fail fast if this PyTorch build has no kernels for the assigned GPU
        _t = torch.randn(64, 64, device="cuda"); (_t @ _t).sum().item()
    except Exception as e:
        print("CUDA preflight FAILED:", e)
        print("GPU:", torch.cuda.get_device_name(0), "capability", torch.cuda.get_device_capability(0))
        print("This PyTorch build supports:", torch.cuda.get_arch_list())
        print("Install a PyTorch build that includes this GPU's architecture (see README, Setup), then rerun.")
        sys.exit(1)
T0 = time.time()
def time_up(): return (time.time() - T0) / 60 > a.max_minutes

A, theta = build_operator(n)                      # (180, nd, N), scaled by 1/n
nd = A.shape[1]
model = make_model(n).to(dev).eval()
model.load_state_dict(torch.load(a.ckpt, map_location=dev))
model.requires_grad_(False)
sched = DDPMScheduler(num_train_timesteps=1000)
ac = sched.alphas_cumprod.to(dev); T = 1000
print("device:", dev, "| outdir:", a.outdir, "| smoke:", a.smoke, flush=True)

# ---------------- operators and null-space basis (cached per view set) ----------------
_op, _vr = {}, {}
def get_op(M, Th):
    if (M, Th) not in _op:
        idx = select_views(theta, M, Th)
        Anp = np.ascontiguousarray(A[idx].reshape(-1, N))
        _op[(M, Th)] = (idx, Anp, torch.from_numpy(Anp).to(dev))
    return _op[(M, Th)]

def get_vr(M, Th, tol=1e-3):
    if (M, Th) not in _vr:
        At = get_op(M, Th)[2].double()
        ev, V = torch.linalg.eigh(At.T @ At)
        sv = ev.clamp_min(0).sqrt()
        _vr[(M, Th)] = V[:, sv > tol * sv.max()].float().contiguous()
    return _vr[(M, Th)]

# ---------------- reconstruction methods ----------------
def dps_batch(Y, At, zeta, stride):
    B = Y.shape[0]
    x = torch.randn(B, 1, n, n, device=dev)
    ts = list(range(T - 1, -1, -stride))
    for i, t in enumerate(ts):
        t_prev = ts[i + 1] if i + 1 < len(ts) else -1
        x = x.detach().requires_grad_(True)
        eps = model(x, torch.full((B,), t, device=dev, dtype=torch.long)).sample
        ab = ac[t]; ab_prev = ac[t_prev] if t_prev >= 0 else torch.tensor(1.0, device=dev)
        x0 = (x - (1 - ab).sqrt() * eps) / ab.sqrt()
        alpha = ab / ab_prev; beta = 1 - alpha
        mean = (ab_prev.sqrt() * beta / (1 - ab)) * x0 + (alpha.sqrt() * (1 - ab_prev) / (1 - ab)) * x
        sig = (beta * (1 - ab_prev) / (1 - ab)).sqrt()
        x_prev = mean + (sig * torch.randn_like(x) if t_prev >= 0 else 0.0)
        pred = ((x0.clamp(-1, 1) + 1) / 2).reshape(B, -1) @ At.T
        loss = torch.linalg.norm(Y - pred, dim=1).sum()          # samples are independent, so this is per-sample
        g = torch.autograd.grad(loss, x)[0]
        x = (x_prev - zeta * g).detach()
    return ((x.clamp(-1, 1) + 1) / 2).reshape(B, n, n)

def tv_batch(Y, At, lam, init, iters):
    x = init.clone().clamp(0, 1).requires_grad_(True)
    opt = torch.optim.Adam([x], lr=0.02)
    B = x.shape[0]
    for _ in range(iters):
        opt.zero_grad()
        r = x.reshape(B, -1) @ At.T - Y
        dx = x[:, :, 1:] - x[:, :, :-1]; dy = x[:, 1:, :] - x[:, :-1, :]
        tv = torch.sqrt(dx[:, :-1, :] ** 2 + dy[:, :, :-1] ** 2 + 1e-6).sum()
        (0.5 * (r ** 2).sum() + lam * tv).backward()
        opt.step()
        with torch.no_grad(): x.clamp_(0, 1)
    return x.detach()

# ---------------- lesion metrics ----------------
R = max(2, n // 20)
yy, xx = np.mgrid[:n, :n]
def lesion_center(sid):
    r = np.random.default_rng(1000 + sid)
    return tuple(int(v) for v in r.integers(n // 4, 3 * n // 4, size=2))
def add_lesion(x, cy, cx, delta=0.25):
    out = x.copy(); out[((yy - cy) ** 2 + (xx - cx) ** 2) <= R ** 2] += delta
    return np.clip(out, 0, 1)
def contrast(img, cy, cx):
    d2 = (yy - cy) ** 2 + (xx - cx) ** 2
    return img[d2 <= R ** 2].mean() - img[(d2 > (R + 2) ** 2) & (d2 <= (R + 5) ** 2)].mean()

FIELDS = ["stage", "dataset", "M", "theta", "slice", "method", "psnr", "SR", "FC", "err_range", "err_null", "zeta", "lam"]
RES = os.path.join(a.outdir, "results.csv")
def load_done():
    done = set()
    if os.path.exists(RES):
        with open(RES) as f:
            for r in csv.DictReader(f):
                done.add((r["stage"], r["dataset"], int(r["M"]), int(r["theta"]), int(r["slice"]), r["method"]))
    return done
DONE = load_done()
def append_rows(rows):
    new = not os.path.exists(RES)
    with open(RES, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new: w.writeheader()
        w.writerows(rows)
    for r in rows: DONE.add((r["stage"], r["dataset"], r["M"], r["theta"], r["slice"], r["method"]))

def run_chunk(stage, dataset, M, Th, X, ids, zeta, lam, methods):
    idx, Anp, At = get_op(M, Th); Vr = get_vr(M, Th)
    S = len(X)
    cs = [lesion_center(i) for i in ids]
    Xp = np.stack([add_lesion(x, cy, cx) for x, (cy, cx) in zip(X, cs)])
    ALL = np.concatenate([Xp, X]).astype(np.float32)                     # first S: +lesion, last S: no lesion
    rng = np.random.default_rng(7 * M + Th + 100000 * ids[0])
    Y = (ALL.reshape(2 * S, -1) @ Anp.T + a.sigma * rng.standard_normal((2 * S, Anp.shape[0]))).astype(np.float32)
    f = np.stack([np.clip(fbp(Y[b].reshape(M, nd), theta[idx], n), 0, 1) for b in range(2 * S)]).astype(np.float32)
    Yt = torch.from_numpy(Y).to(dev)
    recs = {}
    if "fbp" in methods: recs["fbp"] = f
    if "tv" in methods: recs["tv"] = tv_batch(Yt, At, lam, torch.from_numpy(f).to(dev), TV_IT).cpu().numpy()
    if "dps" in methods: recs["dps"] = dps_batch(Yt, At, zeta, a.stride).cpu().numpy()
    rows = []
    for meth, Rc in recs.items():
        for s in range(S):
            cy, cx = cs[s]; rp, rm = Rc[s], Rc[S + s]
            tsig = contrast(Xp[s], cy, cx) - contrast(X[s], cy, cx)
            SR = (contrast(rp, cy, cx) - contrast(rm, cy, cx)) / tsig if abs(tsig) > 0.02 else float("nan")
            FC = contrast(rm, cy, cx) - contrast(X[s], cy, cx)
            e = torch.from_numpy((rm - X[s]).reshape(-1)).float().to(dev)
            pr = Vr @ (Vr.T @ e)
            rows.append(dict(stage=stage, dataset=dataset, M=M, theta=Th, slice=ids[s], method=meth,
                             psnr=psnr_fn(X[s], np.clip(rm, 0, 1), data_range=1.0), SR=SR, FC=FC,
                             err_range=pr.norm().item(), err_null=(e - pr).norm().item(), zeta=zeta, lam=lam))
    return rows, recs, Xp, cs

def run_config(stage, dataset, split, M, Th, zeta, lam, methods=("fbp", "tv", "dps")):
    X, _ = load_slices(n, a.slices, split, dataset=dataset, strict=True)
    ids = list(range(len(X)))
    for c0 in range(0, len(ids), a.chunk):
        if time_up(): print("time budget reached", flush=True); return False
        cid = ids[c0:c0 + a.chunk]
        todo = [i for i in cid if (stage, dataset, M, Th, i, methods[-1]) not in DONE]
        if not todo: continue
        t = time.time()
        rows, recs, Xp, cs = run_chunk(stage, dataset, M, Th, X[todo], todo, zeta, lam, methods)
        append_rows(rows)
        if c0 == 0:                                                       # save a few reconstructions for figures
            k = min(4, len(todo))
            np.savez_compressed(os.path.join(a.outdir, f"recons_{stage}_{dataset}_M{M}_T{Th}.npz"),
                                truth_plus=Xp[:k], centers=np.array(cs[:k]), **{m: r[:k] for m, r in recs.items()})
        print(f"[{stage}] {dataset} M={M} T={Th} slices {todo[0]}..{todo[-1]}  {time.time()-t:.0f}s  total {(time.time()-T0)/60:.1f} min", flush=True)
    return True

TUNED = os.path.join(a.outdir, "tuned.json")
def get_tuned():
    return json.load(open(TUNED)) if os.path.exists(TUNED) else {"zeta": 1.0, "lam": 3e-4}

def stage_tune():
    if os.path.exists(TUNED): print("tuned.json exists, skipping tune"); return
    X, _ = load_slices(n, 8, "val", strict=True); ids = list(range(len(X)))
    zres, lres = {}, {}
    for z in (0.5, 1.0, 1.5):
        rows, *_ = run_chunk("tune", "OrganAMNIST", 16, 180, X, ids, z, 0.0, ("dps",))
        v = np.array([r["psnr"] for r in rows], float)
        zres[z] = float(v.mean()) if np.all(np.isfinite(v)) else float("-inf")      # diverged -> disqualified
        print("tune zeta", z, "val PSNR", round(zres[z], 2), "| non-finite samples:", int((~np.isfinite(v)).sum()), flush=True)
    for l in (1e-4, 3e-4, 1e-3, 3e-3):
        rows, *_ = run_chunk("tune", "OrganAMNIST", 16, 180, X, ids, 1.0, l, ("tv",))
        v = np.array([r["psnr"] for r in rows], float)
        lres[l] = float(v.mean()) if np.all(np.isfinite(v)) else float("-inf")
        print("tune lambda", l, "val PSNR", round(lres[l], 2), flush=True)
    json.dump({"zeta": max(zres, key=zres.get), "lam": max(lres, key=lres.get), "zeta_psnr": zres, "lam_psnr": lres}, open(TUNED, "w"), indent=1)

TUNEDM = os.path.join(a.outdir, "tuned_by_M.json")
def zeta_for(M):
    tu = get_tuned()
    if os.path.exists(TUNEDM):
        d = json.load(open(TUNEDM))["zeta_by_M"]
        if str(M) in d: return float(d[str(M)])
    return float(tu["zeta"])

def stage_tunem(Ms=(8, 16, 32, 64)):
    """Per-M zeta tuning on 8 VALIDATION slices (never test slices)."""
    if os.path.exists(TUNEDM): print("tuned_by_M.json exists, skipping"); return
    X, _ = load_slices(n, 8, "val", strict=True); ids = list(range(len(X)))
    grid = [float(z) for z in a.zgrid.split(",")]
    best, allres = {}, {}
    for M in Ms:
        res = {}
        for z in grid:
            rows, *_ = run_chunk("tune", "OrganAMNIST", M, 180, X, ids, z, 0.0, ("dps",))
            v = np.array([r["psnr"] for r in rows], float)
            res[z] = float(v.mean()) if np.all(np.isfinite(v)) else float("-inf")
            print(f"tunem M={M} zeta={z} val PSNR {res[z]:.2f} | err_range {np.mean([r['err_range'] for r in rows]):.2f}", flush=True)
        best[str(M)] = max(res, key=res.get); allres[str(M)] = {str(k): v for k, v in res.items()}
        if best[str(M)] in (min(grid), max(grid)): print(f"WARNING: best zeta for M={M} is at the edge of the grid", flush=True)
    json.dump({"zeta_by_M": best, "val_psnr": allres}, open(TUNEDM, "w"), indent=1)

def stage_sparse(dataset="OrganAMNIST", stage="sparse", Ms=(8, 16, 32, 64)):
    tu = get_tuned()
    for M in Ms:
        if not run_config(stage, dataset, "test", M, 180, zeta_for(M), tu["lam"]): return

def stage_limited():
    tu = get_tuned()
    for Th in (45, 90, 135):
        if not run_config("limited", "OrganAMNIST", "test", 32, Th, zeta_for(32), tu["lam"]): return

def stage_ood():
    stage_sparse("OrganCMNIST", "ood", (16, 32))

def stage_uncert(M=16, S=10):
    tu = get_tuned(); K = a.K
    X, _ = load_slices(n, S, "test", strict=True)
    idx, Anp, At = get_op(M, 180)
    rng = np.random.default_rng(321)
    Y = (X.reshape(len(X), -1) @ Anp.T + a.sigma * rng.standard_normal((len(X), Anp.shape[0]))).astype(np.float32)
    Yrep = torch.from_numpy(np.repeat(Y, K, axis=0)).to(dev)             # same measurement, K different random starts
    outs = [dps_batch(Yrep[i:i + 16], At, zeta_for(M), a.stride).cpu().numpy() for i in range(0, len(Yrep), 16)]
    out = np.concatenate(outs).reshape(len(X), K, n, n)
    mean, std = out.mean(1), out.std(1, ddof=1)
    rows = []
    for s in range(len(X)):
        err = np.abs(mean[s] - X[s])
        rows.append(dict(slice=s, corr_std_abserr=float(np.corrcoef(std[s].ravel(), err.ravel())[0, 1]),
                         mean_std=float(std[s].mean()), mean_abserr=float(err.mean())))
    with open(os.path.join(a.outdir, "uncertainty.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    np.savez_compressed(os.path.join(a.outdir, "uncertainty.npz"), truth=X[:4], mean=mean[:4], std=std[:4], samples=out[:4])
    print("uncertainty: mean corr(std, |err|) =", np.mean([r["corr_std_abserr"] for r in rows]), flush=True)

STAGES = {"tune": stage_tune, "tunem": stage_tunem, "sparse": stage_sparse, "limited": stage_limited, "uncert": stage_uncert, "ood": stage_ood}
for st in a.stages.split(","):
    if time_up(): break
    print(f"===== stage: {st} =====", flush=True)
    try:
        STAGES[st]()
    except Exception:
        print(f"!!! stage {st} failed (continuing with the next stage):", flush=True)
        traceback.print_exc()
print("finished. results in", a.outdir, flush=True)
