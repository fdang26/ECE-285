"""Train a small unconditional DDPM on 64x64 CT slices (MedMNIST OrganAMNIST train split).

Usage (what we used for the report):
    python train_ddpm.py --minutes 60 --bs 64 --out ddpm_ema.pt

Training is time-boxed (--minutes). EMA weights are saved to --out every ~5 minutes and at the end.
Re-running with an existing --out file resumes from those weights (the optimizer state is not saved).
`make_model` is also imported by final_eval.py so the architecture is defined in one place.
"""
import argparse, copy, os, time
import numpy as np
import torch
import torch.nn.functional as F
from diffusers import UNet2DModel, DDPMScheduler


def make_model(size=64):
    return UNet2DModel(
        sample_size=size, in_channels=1, out_channels=1, layers_per_block=2,
        block_out_channels=(64, 128, 128, 256),
        down_block_types=("DownBlock2D", "DownBlock2D", "AttnDownBlock2D", "DownBlock2D"),
        up_block_types=("UpBlock2D", "AttnUpBlock2D", "UpBlock2D", "UpBlock2D"),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=20)
    ap.add_argument("--size", type=int, default=64)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--out", default="ddpm_ema.pt")
    ap.add_argument("--amp", type=int, default=1)      # bf16 autocast (much faster on tensor-core GPUs)
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", dev, torch.cuda.get_device_name(0) if dev == "cuda" else "")
    from medmnist import OrganAMNIST
    ds = OrganAMNIST(split="train", download=True, size=a.size)
    imgs = np.asarray(ds.imgs, dtype=np.float32)
    if imgs.ndim == 4:
        imgs = imgs[..., 0]
    X = torch.from_numpy(imgs / 255.0 * 2 - 1).unsqueeze(1).to(dev)     # [-1, 1]
    print("train images:", tuple(X.shape))

    model = make_model(a.size).to(dev)
    ema = copy.deepcopy(model).eval()
    if os.path.exists(a.out):                                           # resume
        sd = torch.load(a.out, map_location=dev); model.load_state_dict(sd); ema.load_state_dict(sd)
        print("resumed from", a.out)
    sched = DDPMScheduler(num_train_timesteps=1000)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr)
    t0, last_save, step = time.time(), time.time(), 0
    while time.time() - t0 < a.minutes * 60:
        idx = torch.randint(0, len(X), (a.bs,), device=dev)
        x0 = X[idx]
        noise = torch.randn_like(x0)
        t = torch.randint(0, 1000, (a.bs,), device=dev)
        xt = sched.add_noise(x0, noise, t)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bool(a.amp) and dev == "cuda"):
            pred = model(xt, t).sample
        loss = F.mse_loss(pred.float(), noise)
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        with torch.no_grad():
            d = min(0.999, (1 + step) / (10 + step))
            for pe, p in zip(ema.parameters(), model.parameters()):
                pe.mul_(d).add_(p.detach(), alpha=1 - d)
        step += 1
        if step % 50 == 0:
            el = time.time() - t0
            print(f"step {step}  loss {loss.item():.4f}  elapsed {el/60:.1f} min  ({step/el:.1f} it/s)", flush=True)
        if time.time() - last_save > 300:
            torch.save(ema.state_dict(), a.out); last_save = time.time()
    torch.save(ema.state_dict(), a.out)
    print("done. steps:", step, "saved:", a.out)
