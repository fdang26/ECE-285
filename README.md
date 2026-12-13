# When Does a Diffusion Prior Hallucinate? Lesion-Based Tests of Sparse-View and Limited-Angle CT Reconstruction

Final project for ECE 285 (Deep Generative Models), UC San Diego, by Foster Dang.

We reconstruct 64 x 64 CT slices from few projections with three methods and ask when a diffusion prior fabricates or erases structure:

- **FBP**: filtered back-projection (ramp filter), the classical baseline.
- **TV**: total-variation regularized least squares, a classical prior that needs no training data.
- **DPS**: diffusion posterior sampling with an unconditional DDPM trained on OrganAMNIST slices.

Every test has exact ground truth because a small synthetic lesion (a disk of radius 3 pixels, amplitude 0.25) is inserted into held-out slices. We report signal recovery (omission), false contrast (hallucination), PSNR, and the reconstruction error split into the measured and unmeasured subspaces of the forward operator. This is a research-course project on simulated data. It is not a clinical tool.

## Main findings (see the report for the full tables)

Results below are the main run (Run 2), 200 test slices per setting, sparse-view scans over 180 degrees. SR is signal recovery (1 means the lesion is recovered, higher is better) and |FC| is the mean absolute false contrast (lower is better).

| M | method | PSNR (dB) | SR | \|FC\| |
|---|---|---|---|---|
| 8 | FBP | 12.47 | 0.76 | 0.061 |
|  | TV | 22.02 | 0.48 | 0.031 |
|  | DPS | 16.36 | 0.07 | 0.065 |
| 16 | FBP | 16.10 | 0.80 | 0.020 |
|  | TV | 24.33 | 0.78 | 0.012 |
|  | DPS | 16.27 | 0.06 | 0.063 |
| 32 | FBP | 20.84 | 0.83 | 0.012 |
|  | TV | 25.56 | 0.86 | 0.009 |
|  | DPS | 16.18 | 0.02 | 0.065 |
| 64 | FBP | 24.81 | 0.83 | 0.008 |
|  | TV | 26.11 | 0.89 | 0.006 |
|  | DPS | 16.53 | 0.03 | 0.055 |

Values are from `results/summary_run2_main.csv`. The report's tables are computed from the unrounded values, so a last digit can differ.

- TV had the best PSNR at every number of views M and recovered the lesion well for M >= 16.
- In our setup DPS fit the measurements poorly (its error in the measured subspace stays near 10 for all M, versus 3.7 for FBP and 3.2 for TV at M = 64), recovered almost none of the lesion, and kept a constant false-contrast level. These results describe this particular prior (a small U-Net trained for one hour) and a 200-step sampler, not diffusion priors in general.
- With one fixed DPS step size tuned at M = 16 (Run 1), DPS got worse as views were added. Tuning the step size separately for each M (Runs 2 and 3) removed that degradation but not the data-fit gap.
- At equal view count (M = 32), limited-angle scans were much harder than sparse-view scans for FBP and TV, mostly through error in the unmeasured subspace.

## Repository layout

| File | Purpose |
|---|---|
| `ct_utils.py` | Builds the forward operator as a dense matrix (cached as `A_n64_a180.npy`, about 270 MB), view selection, FBP, and MedMNIST slice loading |
| `fbp_sweep.py` | CPU-only FBP sweep and null-space sizes (effective rank of the operator) |
| `train_ddpm.py` | Trains the unconditional DDPM (diffusers `UNet2DModel`) |
| `final_eval.py` | Staged, resumable evaluation of FBP, TV and DPS (tuning, sparse-view, limited-angle, uncertainty, out-of-distribution) |
| `summarize.py` | Turns `results.csv` files into `summary.csv`, LaTeX tables and figures |
| `results/` | Summary CSVs for the three runs and the per-M step sizes chosen in Run 3 |

## Setup

Python 3 with the packages in `requirements.txt`. MedMNIST data downloads automatically on first use (see the MedMNIST documentation for dataset terms).

```bash
pip install numpy scikit-image matplotlib medmnist "diffusers==0.31.0" "huggingface-hub>=0.23.2,<1.0"
pip install torch      # see the GPU note below
```

**GPU note.** The PyTorch build must include kernels for your GPU's architecture. `final_eval.py` runs a tiny GPU check at startup and exits with a message if the build does not support the card. We hit this on a Pascal GPU (GTX 1080 Ti) with a CUDA 12.8 build. According to PyTorch's notes, Pascal support was dropped from the CUDA 12.8 and 12.9 builds, so older cards may need a CUDA 12.6 build (`--index-url https://download.pytorch.org/whl/cu126`). Check `python -c "import torch; print(torch.cuda.get_arch_list())"` for your card's architecture. We did not test the CUDA 12.6 route ourselves, because we were reassigned to a newer GPU.

## Reproducing the results

Run everything from this folder. All stages seed the random number generators, but GPU sampling is not bitwise deterministic: re-running DPS changes its metrics slightly (our two DPS runs with identical step sizes agreed within 0.12 dB PSNR). FBP and TV are deterministic.

1. **Null-space analysis and FBP figures (CPU, about 10 minutes):**
   `python fbp_sweep.py --n 64`
2. **Train the diffusion prior (GPU):** we used a 60-minute budget (19,834 steps at about 5.5 steps per second, batch size 64, bf16 autocast).
   `python train_ddpm.py --minutes 60 --bs 64 --out ddpm_ema.pt`
3. **Quick check of the whole pipeline (about 1 minute):**
   `python final_eval.py --smoke`
4. **Run 1: one fixed step size tuned at M = 16** (about 25 minutes on an RTX A5000). Our original Run 1 was produced with an earlier revision that did not yet have the per-M tuning stage; this command skips that stage and should give the same setup:
   `python final_eval.py --slices 200 --stages tune,sparse,limited,uncert,ood --outdir final_results`
5. **Run 2: step size tuned separately for each M** (main result; about 70 minutes). Copy `tuned.json` first so TV uses the same weight as Run 1:
   `mkdir -p final_results_v2 && cp final_results/tuned.json final_results_v2/`
   `python final_eval.py --slices 200 --outdir final_results_v2`
6. **Run 3: replicate with a wider step-size grid** (about 40 minutes):
   `mkdir -p final_results_v3 && cp final_results/tuned.json final_results_v3/`
   `python final_eval.py --slices 200 --zgrid 0.05,0.1,0.2,0.3,0.5,1.0 --outdir final_results_v3`
7. **Tables and figures:**
   `python summarize.py final_results_v2`
   This writes `summary.csv`, `table_sparse.tex`, `table_limited.tex` and the figures into the current folder, so copy them elsewhere before summarizing another run.

`final_eval.py` is resumable: stop it at any time and rerun the same command, and finished slices are skipped. Useful flags: `--stages`, `--slices`, `--chunk` (lower it if the GPU runs out of memory), `--stride` (DPS uses 1000/stride steps, default stride 5 gives 200 steps), `--max-minutes`.

## Protocol details

- **Forward model:** parallel-beam Radon transform of a 64 x 64 image, 180 angles of 1 degree, 91 detector bins, noise standard deviation 0.01. Sparse-view scans use M equally spaced angles over 180 degrees. Limited-angle scans use M equally spaced angles over a smaller range.
- **Data:** MedMNIST OrganAMNIST (axial CT crops) at 64 x 64, with the dataset's own train/validation/test splits. Out-of-distribution test: OrganCMNIST (coronal), same prior.
- **Tuning:** the DPS step size and the TV weight are tuned on 8 validation slices, never on test slices. This is a small tuning set and the sampler is stochastic, so the chosen values are approximate.
- **Metrics:** contrast is the mean inside the disk minus the mean in a surrounding ring. SR compares the recovered contrast with and without the lesion. FC is the contrast the method creates where there is no lesion. SR is undefined when the true contrast difference is below 0.02, and those slices are excluded.
- **TV solver:** a smoothed isotropic TV, 300 Adam steps starting from the FBP image. It is a simple solver, not a tuned one.

## Limitations

2D parallel-beam simulation at 64 x 64; a small prior trained for about an hour and judged only visually; synthetic bright disks instead of real pathology; simple contrast metrics instead of a model observer; step sizes tuned on 8 validation slices; 10 slices and 4 samples for the uncertainty test; DPS enforces data consistency only softly. See the report for more.

## References

1. M. Y. Cheung et al. When are diffusion priors helpful in sparse reconstruction? A study with sparse-view CT. arXiv:2502.02771, 2025.
2. Y. Song, L. Shen, L. Xing, S. Ermon. Solving inverse problems in medical imaging with score-based generative models. ICLR 2022 (arXiv:2111.08005).
3. H. Chung, J. Kim, M. T. Mccann, M. L. Klasky, J. C. Ye. Diffusion posterior sampling for general noisy inverse problems. ICLR 2023 (arXiv:2209.14687).
4. J. Shi, D. M. Pelt, K. J. Batenburg. DM4CT: Benchmarking diffusion models for computed tomography reconstruction. ICLR 2026 (arXiv:2602.18589).
5. S. Bhadra, V. A. Kelkar, F. J. Brooks, M. A. Anastasio. On hallucinations in tomographic image reconstruction. IEEE Trans. Med. Imaging 40(11):3249-3260, 2021 (arXiv:2012.00646).
6. J. Ho, A. Jain, P. Abbeel. Denoising diffusion probabilistic models. NeurIPS 33, 2020.
7. J. Yang et al. MedMNIST v2: A large-scale lightweight benchmark for 2D and 3D biomedical image classification. Scientific Data, 2023 (arXiv:2110.14795).
8. P. Bilic et al. The Liver Tumor Segmentation Benchmark (LiTS). Medical Image Analysis 84:102680, 2023 (arXiv:1901.04056).
