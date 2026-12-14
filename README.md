# MeanFlow in PyTorch

A from-scratch PyTorch implementation of **"Mean Flows for One-step Generative Modeling"**
(Geng, Deng, Bai, Kolter, He, arXiv:2505.13447, 2025).

MeanFlow learns the *average* velocity u(z, r, t) of the noise-to-data flow instead of the
instantaneous velocity v(z, t) that Flow Matching learns, which allows generation in a single network
call: `x = eps - u(eps, r=0, t=1)`.

## Files

| file | contents |
| --- | --- |
| `meanflow.py` | the method: (r, t) sampler, MeanFlow loss with `torch.func.jvp`, CFG target (Eq. 19/21), adaptive loss weight, 1-step / few-step sampler |
| `models.py` | DiT with adaLN-Zero and two-time conditioning (paper's backbone), small MLP for 2D data |
| `train_toy.py` | 2D checkerboard: Flow Matching vs MeanFlow at 1/2/4 steps (CPU, minutes) |
| `train_image.py` | MNIST / CIFAR-10 training (class-conditional with 1-NFE CFG, or unconditional) |
| `sample_fid.py` | generate images from a checkpoint, FID against CIFAR-10 via `torch-fidelity` |
| `test_meanflow.py` | correctness checks (JVP vs finite differences, sampler, CFG path) |
| `MeanFlow_colab.ipynb` | run everything on a free Colab GPU |

## Setup

```bash
pip install torch torchvision matplotlib        # + torch-fidelity for FID
python test_meanflow.py                         # should print "all tests passed"
```

## Experiments

```bash
# 1) 2D toy (CPU, ~15 min): reproduces Tab. 1a in miniature
python train_toy.py --steps 6000 --ratios 0.0,0.25,1.0 --out results/toy

# 2) MNIST, class-conditional with one-step CFG (GPU: ~30-60 min)
python train_image.py --dataset mnist --model small --steps 30000 --batch 128 \
    --cfg-omega 1.0 --cfg-kappa 0.5 --out results/mnist_small

# 3) CIFAR-10, class-conditional (GPU: several hours; more steps = better)
python train_image.py --dataset cifar10 --model small --steps 100000 --batch 128 \
    --cfg-omega 1.0 --cfg-kappa 0.5 --out results/cifar_small
python sample_fid.py --ckpt results/cifar_small/ckpt.pt --n 10000 --steps 1 --fid
python sample_fid.py --ckpt results/cifar_small/ckpt.pt --n 10000 --steps 2 --fid

# ablation: same run with ratio 0 is plain Flow Matching (1-step samples should be blurry)
python train_image.py --dataset cifar10 --model small --steps 100000 --ratio 0.0 --out results/cifar_fm
```

Sample grids (`samples_<step>_1nfe.png`, `..._2nfe.png`) are saved every `--sample-every` steps. For
class-conditional models each column is one class.

## Results

**2D checkerboard (toy, CPU).** Sliced Wasserstein distance to the data (lower is better), `results/toy/`:

| model | 1 step | 2 steps | 4 steps |
| --- | --- | --- | --- |
| Flow Matching (r = t always) | 0.936 | 0.435 | 0.216 |
| MeanFlow (25% r != t) | **0.030** | 0.032 | 0.022 |
| MeanFlow (100% r != t) | 0.038 | 0.032 | 0.026 |

With one step, Flow Matching collapses to a blurry average while MeanFlow already matches the data, as in the paper.

![toy checkerboard](results/toy/toy_checkerboard.png)

**MNIST (class-conditional, one-step CFG).** Trained 10k steps on a Colab T4 GPU (batch 32, since batch 128 ran
out of memory; about 80 minutes). Each column is one class. With a single network call (1-NFE) the samples are
already clear, recognisable digits of the requested class. Grids at 5k and 10k steps (1-NFE and 2-NFE) and the
training log are in `results/mnist_colab/`.

| 1 step (1-NFE), 10k steps | 2 steps (2-NFE), 10k steps |
| --- | --- |
| ![MNIST 1-step](results/mnist_colab/samples_0010000_1nfe.png) | ![MNIST 2-step](results/mnist_colab/samples_0010000_2nfe.png) |

A smaller CPU sanity run (6k steps, tiny DiT) is in `results/mnist_cpu_demo/`.

**CIFAR-10 (class-conditional, one-step CFG).** Trained 10k steps on a Colab T4 GPU (batch 32, about 80 minutes;
a planned 15k-step run was cut short by Colab's GPU limit, so the step-10k checkpoint is used). Each column is one
class (airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck). After this very short run the 1-step
samples are blurry but already show recognisable class structure: sky and water scenes, vehicles, and animals on
grass. This is a tiny fraction of the paper's CIFAR-10 training (a larger U-Net trained far longer), so image quality
is far below the paper's, and FID has not been computed. Grids at 5k and 10k steps and the log are in
`results/cifar_colab/`.

| 1 step (1-NFE), 10k steps | 2 steps (2-NFE), 10k steps |
| --- | --- |
| ![CIFAR-10 1-step](results/cifar_colab/samples_0010000_1nfe.png) | ![CIFAR-10 2-step](results/cifar_colab/samples_0010000_2nfe.png) |

Model checkpoints (`*.pt`) are not included in the repository.

## Mapping to the paper

| paper | code |
| --- | --- |
| Eq. 6 MeanFlow identity, Eq. 10/11 target | `MeanFlow.loss`: `u_tgt = v_tilde - (t - r) * dudt`, detached |
| Eq. 8 total derivative = JVP with tangent (v, 0, 1) | `jvp(fn, (z, r, t), (v_tilde, 0, 1))` |
| Alg. 2 / Eq. 12 sampling | `MeanFlow.sample` |
| Eq. 19 / 21 CFG target (omega, kappa) | `--cfg-omega`, `--cfg-kappa`; effective scale = omega / (1 - kappa) |
| Sec. 4.3 adaptive weight w = 1/(‖Δ‖²+c)^p | `--p` (`adaptive_p`) |
| Tab. 1a ratio of r != t | `--ratio` (0 = Flow Matching) |
| Tab. 1c (t, t-r) conditioning | `--time-cond` |
| Tab. 1d logit-normal sampler | `--sampler lognorm --mu -0.4 --sigma 1.0` |

## Differences from the paper

- The paper trains DiT-B/2 to XL/2 on ImageNet 256 latents for 240+ epochs on TPUs. Here the same method
  runs at small scale (MNIST / CIFAR-10 in pixel space, smaller DiTs) so it fits a single GPU and a deadline.
- For CIFAR-10 the paper uses a 55M-parameter U-Net; this code uses a DiT for both datasets.
- Time embedding: t is multiplied by `--time-scale` before the sinusoidal features. DiT's usual 1000 made the
  JVP target noisy and training unstable in our toy tests, so the default is 1.
- Toy 2D runs use plain L2 (`--p 0`); with only 2 dimensions the p=1 adaptive weight trained worse.
