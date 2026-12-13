"""Shared CT helpers (numpy / scikit-image / medmnist only, no GPU needed).

The forward operator A is built ONCE as a dense matrix by projecting every pixel
with skimage's radon, so it can later be reused as a plain matrix in PyTorch
(which makes DPS gradients trivial, no special CT library needed).
A is stored as (n_angles, n_det, n*n) and scaled by 1/n (pixel size = 1/n).
"""
import os
import numpy as np
from skimage.transform import radon, iradon


def build_operator(n=64, n_angles=180, cache_dir="."):
    theta = np.linspace(0.0, 180.0, n_angles, endpoint=False)
    path = os.path.join(cache_dir, f"A_n{n}_a{n_angles}.npy")
    if os.path.exists(path):
        return np.load(path), theta
    nd = radon(np.zeros((n, n)), theta=theta[:1], circle=False).shape[0]
    A = np.zeros((n_angles, nd, n * n), dtype=np.float32)
    img = np.zeros((n, n))
    for j in range(n * n):
        img.flat[j] = 1.0
        A[:, :, j] = radon(img, theta=theta, circle=False).T      # (n_angles, nd)
        img.flat[j] = 0.0
        if j % 500 == 0:
            print(f"building operator: pixel {j}/{n*n}", flush=True)
    A /= n
    np.save(path, A)
    return A, theta


def select_views(theta_grid, M, theta_range=180.0):
    """Pick M equally spaced views from the grid angles lying in [0, theta_range)."""
    cand = np.where(theta_grid < theta_range - 1e-9)[0]
    idx = cand[(np.arange(M) * len(cand)) // M]
    return idx


def fbp(y, theta_sub, n):
    """y: (M, n_det) measurements made with the 1/n-scaled operator."""
    sino = (np.asarray(y).T * n).astype(np.float64)
    return iradon(sino, theta=theta_sub, filter_name="ramp", output_size=n, circle=False)


def load_slices(n=64, count=8, split="test", dataset="OrganAMNIST", seed=0, offset=0, strict=False):
    """Real CT slices from MedMNIST (OrganAMNIST = axial CT crops derived from LiTS).
    Slices are a fixed permutation (seed), so asking for more slices extends the same list.
    strict=True raises if MedMNIST is unavailable instead of falling back to a phantom."""
    try:
        import medmnist
        ds = getattr(medmnist, dataset)(split=split, download=True, size=n)
        imgs = np.asarray(ds.imgs, dtype=np.float32) / 255.0
        if imgs.ndim == 4:
            imgs = imgs[..., 0]
        perm = np.random.default_rng(seed).permutation(len(imgs))
        return imgs[perm[offset:offset + count]], "medmnist"
    except Exception as e:  # noqa
        if strict:
            raise
        print("WARNING: MedMNIST unavailable (", repr(e)[:80], ") -> using synthetic phantom")
        from skimage.data import shepp_logan_phantom
        from skimage.transform import resize
        base = resize(shepp_logan_phantom(), (n, n), anti_aliasing=True).astype(np.float32)
        rng = np.random.default_rng(0)
        out = []
        yy, xx = np.mgrid[:n, :n]
        for _ in range(count):
            im = base.copy()
            for _ in range(3):
                cy, cx = rng.integers(n // 4, 3 * n // 4, size=2)
                im += 0.15 * (((yy - cy) ** 2 + (xx - cx) ** 2) < (n / 16) ** 2)
            out.append(np.clip(im, 0, 1))
        return np.stack(out), "phantom"
