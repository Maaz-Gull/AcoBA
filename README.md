# A Safeguarded Conjugate-Gradient-Based Adam Optimizer with Adaptive Step Sizes

Official PyTorch implementation of the paper

> **A Safeguarded Conjugate-Gradient-Based Adam Optimizer with Adaptive Step Sizes**
> Maaz ur Rehman, Shuaibu Muhammad Audu, Hayoung Choi
> Nonlinear Dynamics & Mathematical Application Center, Department of Mathematics, Kyungpook National University

ACoBA (adaptive conjugate-gradient-based Adam) extends conjugate-gradient-based Adam (CoBA; [Kobayashi & Iiduka, 2020](https://arxiv.org/abs/2003.00231)) in three directions:

1. **Averaged CG update parameter.** The conjugate gradient update parameter (HS, FR, PRP, DY or HZ) is computed from an exponential moving average of the stochastic gradients, which reduces the noise in its inputs. The parameter is clipped to `[0, Γ]` as a safeguard against near-zero denominators.
2. **Adaptive step size.** A hypergradient multiplier `η_t` can raise or lower the step size.
3. **Efficient implementation.** All parameters live in one flat buffer, and no value is copied from the GPU to the host during a step.

ACoBA has an `O(√(T log T))` regret bound for online convex problems and finds approximate stationary points of smooth nonconvex problems at the rate `O(log T/√T)`, without assuming that the update parameter is bounded.

## Installation

```bash
git clone https://github.com/Maaz-Gull/ACoBA.git
cd ACoBA
pip install -r requirements.txt      # or: pip install -e .
```

Requires Python ≥ 3.9 and PyTorch ≥ 2.0. A GPU is optional.

## Quick start

```python
from coba import ACoBA

model = MyModel().to(device)                       # move the model first
optimizer = ACoBA(model.parameters(), lr=1e-3, cg_rule="HZ")

for x, y in loader:
    optimizer.zero_grad()                          # use optimizer.zero_grad(), not model.zero_grad()
    loss_fn(model(x), y).backward()
    optimizer.step()
```

The original CoBA algorithm is also included (`from coba import CoBA`), implemented line by line as in Algorithm 1 of Kobayashi & Iiduka (2020).

### Main hyperparameters of ACoBA

| Argument | Default | Meaning |
|---|---|---|
| `cg_rule` | `"HZ"` | `"HS"`, `"FR"`, `"PRP"`, `"DY"` or `"HZ"` |
| `M`, `a` | `0.5`, `0.5` | conjugate coefficient `c_t = M / t^a` (theory: `MΓ ≤ 1/2`) |
| `gamma_max` | `1.0` | upper clipping bound `Γ` of the update parameter |
| `beta_g` | `0.9` | averaging factor of the gradients used for the update parameter |
| `kappa`, `kappa_power` | `1.0`, `0.6` | gain `κ / t^p` of the step-size multiplier |
| `eta_bounds` | `(0.1, 10)` | range of the step-size multiplier `η_t` |
| `second_moment` | `"d"` | build `v_t` from the CG direction `d_t` (`"g"`: from the gradient) |
| `lr_schedule` | `"const"` | `"sqrt"` gives `α/√t` as in the theory |

## Repository structure

```
coba/                     optimizers and utilities
  cg_params.py            the five CG update parameters (HS, FR, PRP, DY, HZ)
  coba.py                 CoBA (Kobayashi & Iiduka, 2020), Algorithm 1
  acoba.py                ACoBA (this paper), Algorithm 1
  models.py               LSTM classifier, CIFAR ResNet, ResNet-34
  data.py                 CIFAR-10, row-sequential MNIST and IMDb loaders
experiments/
  train.py                training script used for every DNN experiment
  exp0_convex_regret.py   online convex problem (Section 7.2, Figure 2)
  exp1_direction_fidelity.py  fidelity of CG parameters (Section 7.1, Table 2, Figure 1)
  exp4_timing.py          cost of one optimizer step (Section 7.8, Tables 8-9)
  run_main.sh             LSTM and CIFAR-10 grids and ablation (Sections 7.3-7.4)
  run_extra.sh            cosine-schedule baselines (Section 7.5, Table 6)
  make_figures.py         figures and LaTeX tables of the paper
  make_gpu_tables.py      CPU-versus-GPU replication tables (Section 7.6, Table 7)
  make_paper_figures.py   figures for the full-scale (paper-scale) runs
scripts/prepare_data.py   downloads CIFAR-10 and MNIST
tests/
  test_optimizers.py      unit tests (e.g. CoBA with M = 0 equals AMSGrad)
  prop1_check.py          Monte Carlo check of Proposition 1
  lemma3_check.py         random stress test of Lemma 3
  theorem_check.py        numerical check of Lemmas 1-3 and Theorem 1
  nonconvex_check.py      numerical check of Lemma 4 and the descent step of Theorem 2
notebooks/
  CoBA_step_by_step.ipynb tutorial: CoBA and ACoBA step by step
  ACoBA_Jupyter.ipynb     complete pipeline for a local Jupyter (self-contained)
  ACoBA_Colab.ipynb       complete pipeline for Google Colab (self-contained)
  ACoBA_PaperScale.ipynb  IMDb + ResNet-34 at the scale of Kobayashi & Iiduka (2020)
results_data.zip          raw results of the CPU runs (results/) and the GPU replication (results_gpu/)
```

## Reproducing the paper

```bash
python scripts/prepare_data.py            # CIFAR-10 and MNIST -> data/
python tests/test_optimizers.py           # all tests should print PASS

python experiments/exp0_convex_regret.py         # Figure 2
python experiments/exp1_direction_fidelity.py    # Table 2, Figure 1
bash   experiments/run_main.sh                   # Tables 3-5, Figures 3-5
bash   experiments/run_extra.sh                  # Table 6
python experiments/exp4_timing.py --device cpu   # Table 8 (use --device cuda for Table 9)
python experiments/make_figures.py               # writes paper/figures and paper/tables
```

The raw results used in the paper are in `results_data.zip`, which contains `results/` (CPU) and `results_gpu/` (GPU). Extract it in the repository root; the figures and tables can then be regenerated without training:

```bash
unzip results_data.zip
python experiments/make_figures.py
python experiments/make_gpu_tables.py
```

The main experiments use row-sequential MNIST (LSTM) and a 10,000-image subset of CIFAR-10 (ResNet-8), 20 epochs, and two or three seeds; see Section 7 of the paper. The full-scale setting of Kobayashi & Iiduka (2020), IMDb with an LSTM (100 epochs) and CIFAR-10 with ResNet-34 (200 epochs), can be run with `notebooks/ACoBA_PaperScale.ipynb` or directly:

```bash
python experiments/train.py --task imdb  --imdb_path data/aclImdb --opt ACoBA-HZ --lr 1e-2 --epochs 100
python experiments/train.py --task cifar --arch resnet34          --opt ACoBA-HZ --lr 1e-3 --epochs 200
```

Optimizer names for `--opt` are `AdaGrad`, `RMSProp`, `Adam`, `AMSGrad`, `CoBA-<rule>` and `ACoBA-<rule>`, where `<rule>` is `HS`, `FR`, `PRP`, `DY` or `HZ`. Add `-cos` (for example `AMSGrad-cos`) for cosine annealing.

## Verifying the theory

```bash
python tests/prop1_check.py      # Proposition 1: noise in raw and averaged CG inputs
python tests/lemma3_check.py     # Lemma 3: non-monotone step sizes
python tests/theorem_check.py    # Lemmas 1-3, the one-step inequality and Theorem 1
python tests/nonconvex_check.py  # Lemma 4 and the one-step inequality of Theorem 2 (nonconvex)
```

## Citation

If you use this code, please cite:

```bibtex
@article{rehman2026acoba,
  title   = {A Safeguarded Conjugate-Gradient-Based {Adam} Optimizer with Adaptive Step Sizes},
  author  = {Rehman, Maaz ur and Audu, Shuaibu Muhammad and Choi, Hayoung},
  year    = {2026},
  note    = {Preprint},
  url     = {https://github.com/Maaz-Gull/ACoBA}
}
```

and the original CoBA paper:

```bibtex
@article{kobayashi2020coba,
  title   = {Conjugate-gradient-based {Adam} for stochastic optimization and its application to deep learning},
  author  = {Kobayashi, Yu and Iiduka, Hideaki},
  journal = {arXiv preprint arXiv:2003.00231},
  year    = {2020}
}
```

## License

This project is released under the MIT License; see [LICENSE](LICENSE).
