# ACAF

**Anchor-Constrained Adaptive Fine-Tuning for Universal Machine-Learning Interatomic Potentials**

[![License: MIT](https://img.shields.io/badge/License-MIT-teal.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](pyproject.toml)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c.svg)](https://pytorch.org/)

`acaf` is a first-order, label-free functional-space constraint library for few-shot and sequential fine-tuning of energy-conserving machine-learning interatomic potentials (MLIPs). It suppresses prediction drift on unlabeled bulk reference structures (*anchors*) **without** mixed coordinate–parameter second derivatives on anchor forces.

- **`ACAF-OL`** (*open-loop*): builds a block-normalized energy/force sensitivity sketch $`Q = [Q_E; Q_F] \in \mathbb{R}^{k \times d}`$ using reuse-baseline one-sided finite differences ($`h = 10^{-3}`$ Å) and applies a compact FP64 Woodbury proximal update **after** AdamW coordinate-wise rescaling.
- **`ACAF-CL`** (*closed-loop*): tracks cumulative normalized probe residuals with a zero-cost linear predictor between steps and periodically resets them against exact first-order anchor evaluations (every $`P_{\mathrm{res}}`$ steps).
- **`ACAF-RD`** (*residual-directed refreshing*): periodically realigns energy and force probes to live anchor drift residuals alongside fresh orthogonal random probes, reducing unobserved drift over long-horizon and multi-crystal sequential fits.

---

## Method Overview

Given an AdamW proposal $`u_t \in \mathbb{R}^d`$ from the target loss and the cumulative normalized anchor residual $`\tilde{r}_{t-1} = \tilde{z}(\phi_{t-1}) - \tilde{z}(\phi_0)`$, ACAF solves the post-AdamW proximal problem

```math
\Delta_t = \arg\min_{v \in \mathbb{R}^d} \left[ \frac{1}{2}\lVert v - u_t \rVert_2^2 + \frac{\gamma}{2}\lVert Q v + \beta\,\tilde{r}_{t-1} \rVert_2^2 \right]
```

in closed form via a $`k \times k`$ double-precision Cholesky–Woodbury solve ($`k \ll d`$):

```math
\left(\gamma^{-1} I_k + Q Q^\top\right) y_t = Q u_t + \beta\,\tilde{r}_{t-1}, \qquad \Delta_t = u_t - Q^\top y_t, \qquad \phi_t = \phi_{t-1} + \Delta_t.
```

Between periodic exact anchor evaluations, the tracked residual propagates linearly as $`\tilde{r}_t \leftarrow \tilde{r}_{t-1} + Q \Delta_t`$. At a sync or refresh step, first-order anchor energies and forces ($`F = -\nabla_R E`$ with `create_graph=False`) refresh $`\tilde{r}_{t-1}`$ and, under `ACAF-RD`, align $`k_E`$ block energy probes and $`M`$ single-structure force probes to the live drift residuals together with $`M`$ orthogonalized random force probes.

---

## Repository Structure

```text
.
├── src/acaf/
│   ├── adapters.py            # LoRA / layer-freeze adapter helpers and parameter flattening
│   ├── anchors.py             # Baseline anchor probe management and batch evaluators
│   ├── afss.py                # Reuse-baseline FD sketching, closed-loop sync, and ACAF-RD refresh
│   ├── baselines.py           # Distillation, A-GEM, and pre-Adam projection baseline utilities
│   ├── data_utils.py          # Frame reading and IsolatedAtom filtering utilities
│   ├── jacobian.py            # JacobianResult container and baseline Jacobian construction
│   ├── monitor.py             # Drift monitoring helpers
│   ├── optimizer.py           # ACAFOptimizer and FP64 Woodbury/Cholesky solver
│   ├── telemetry.py           # Forward/backward/autograd cost accounting
│   └── backbones/             # Differentiable wrappers (MACE, SevenNet, MatterSim, ORB-v3, NequIP, Allegro, MatGL, DPA4)
├── scripts/
│   ├── phase4_common.py           # Shared schedule constants and statistical helpers
│   ├── run_afss_sprint.py         # Shared loss, evaluation, and sketching helpers
│   ├── run_clean_timing_v2.py     # Shared timing crystal list and GPU warm-up helpers
│   ├── run_phase2.py              # Single-crystal adaptation driver
│   ├── run_phase2_cross_backbone.py # Shared SevenNet-0 evaluator and adapter helpers
│   ├── run_phase2_physics.py      # Shared ASE MD and phonon evaluation helpers
│   ├── run_phase4_2a_500.py       # Long-horizon 500-step adaptation driver
│   ├── run_phase4_2b_mace.py      # MACE single-crystal / cross-backbone driver
│   ├── run_phase4_2b_sevennet.py  # SevenNet-0 adaptation driver
│   ├── run_phase4_2c_sequential.py # Five-crystal sequential adaptation driver
│   ├── run_phase4_2d_timing.py    # Single-GPU timing and peak-memory driver
│   ├── run_phase4_stage3_gpu.py   # Shared MACE model training helper for MD/phonons
│   └── run_md10ps.py              # 10 ps NVE/NVT ASE molecular dynamics driver
├── tests/                     # Unit tests for math, sketching, closed-loop control, and data utilities
└── docs/
    └── BACKBONES_AND_ENVS.md  # Multi-backbone environment compatibility and wrapper notes
```

> **Note:** This repository provides the source code, training/evaluation drivers, and unit tests only. Benchmark result archives, split manifests, and pretrained weights are not redistributed here (see [Pretrained Models & Upstream Datasets](#pretrained-models--upstream-datasets)).

---

## Installation

We recommend [`uv`](https://docs.astral.sh/uv/) for environment management:

```bash
git clone https://github.com/zhouzhq2021/acaf-afss.git
cd acaf-afss
uv venv .venv
uv pip install --python .venv/bin/python -e ".[ml,test]"
```

For backbone-specific extras (`mace`, `sevenn`, `mattersim`, `orb`, `nequip`, `matgl`, `dpa`), version pins, and required PyTorch environment flags, see [`docs/BACKBONES_AND_ENVS.md`](docs/BACKBONES_AND_ENVS.md).

```bash
export TORCHDYNAMO_DISABLE=1
export TORCH_COMPILE_DISABLE=1
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
```

---

## Quickstart (Python API)

```python
from acaf.adapters import flatten_params
from acaf.afss import AFSSConfig, AFSSProbes, compute_afss_jacobian
from acaf.optimizer import ACAFConfig, ACAFOptimizer

# 1. Build unlabeled anchor probes (reuse-baseline FD, F-StructBlock layout)
afss_cfg = AFSSConfig(strategy="f_structblock", k_energy=8, k_force=128, fd_step=1e-3, n_blocks=8)
probes = AFSSProbes.from_mace_frames(anchor_frames, evaluator, config=afss_cfg)

# 2. Wrap trainable parameters with the post-AdamW Woodbury proximal optimizer
phi_0 = flatten_params(trainable_params).detach().clone()
opt_cfg = ACAFConfig(
    gamma_tilde=200.0,
    mode="restore",           # "incremental" for ACAF-OL, "restore" for ACAF-CL / ACAF-RD
    restore_beta=0.50,
    max_restore_ratio=None,
    already_normalized=True,
)
optimizer = ACAFOptimizer(trainable_params, phi_0, lr=5e-4, config=opt_cfg)

# 3. Initial sketch build and residual sync (after optional 0.1 * lr warm-start step)
jac = compute_afss_jacobian(probes, trainable_params)
r0 = probes.evaluate_exact_normalized_residual()
optimizer.set_jacobian(jac, true_residual=r0)

# 4. Training loop
for step in range(2, num_steps + 1):
    if (step - 1) in refresh_steps:
        e_cur, f_cur = probes.evaluate_current_exact_ef()
        probes.update_residual_directed_probes(e_cur, f_cur, rand_mode="single_orth", rand_seed=step)
        jac = compute_afss_jacobian(probes, trainable_params)
        r_sync = probes.evaluate_exact_normalized_residual(e_cur_pa=e_cur, f_cur=f_cur)
        optimizer.set_jacobian(jac, true_residual=r_sync)
    elif (step - 1) % 50 == 0:
        r_sync = probes.evaluate_exact_normalized_residual()
        optimizer.set_jacobian(jac, true_residual=r_sync)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
```

---

## Training & Evaluation Scripts

The `scripts/` directory provides ready-to-run CLI drivers accepting `--manifest`, `--out-dir`, `--seeds`, and `--shard-idx`/`--num-shards`:

| Script | Purpose |
|---|---|
| `scripts/run_phase2.py` | Single-crystal adaptation across methods and label budgets (`K`) |
| `scripts/run_phase4_2a_500.py` | Long-horizon 500-step adaptation schedules (`OL`, `CL`, `Rot`, `RD`) |
| `scripts/run_phase4_2b_mace.py` | MACE (`MACE-MH-1`, `MACE-MP-0b3`) closed-loop and DFT-source driver |
| `scripts/run_phase4_2b_sevennet.py` | `SevenNet-0` cross-backbone adaptation driver |
| `scripts/run_phase4_2c_sequential.py` | Five-crystal sequential adaptation driver (forward and fixed-split modes) |
| `scripts/run_phase4_2d_timing.py` | Single-GPU wall-clock breakdown and peak VRAM profiling |
| `scripts/run_md10ps.py` | 10 ps NVE/NVT ASE molecular dynamics stability check |
| `scripts/phase4_common.py`, `run_afss_sprint.py`, `run_clean_timing_v2.py`, `run_phase2_cross_backbone.py`, `run_phase2_physics.py`, `run_phase4_stage3_gpu.py` | Shared helper modules imported by the drivers above |

---

## Unit Tests

Run the CPU verification suite (`<15 s`; tests requiring external datasets skip automatically if those files are absent):

```bash
PYTHONPATH=src .venv/bin/python -m pytest -v tests/
```

The test suite checks:
- Exact KKT stationarity of the FP64 Woodbury proximal solve: $`(I + \gamma Q^\top Q)\Delta_t = u_t - \gamma \beta Q^\top \tilde{r}_{t-1}`$
- Row-space damping monotonicity, null-space preservation, and post-AdamW vs. pre-AdamW projection
- Machine-precision equivalence between `restore_beta = 0` and open-loop `ACAF-OL`
- Reuse-baseline finite-difference accuracy against analytic Morse Jacobians
- Zero `create_graph=True` calls during exact anchor residual evaluation
- Residual-norm capture and exact orthogonality of residual-directed refreshed probes

---

## Pretrained Models & Upstream Datasets

Obtain pretrained potentials and upstream crystal datasets from their original sources:

- **MACE foundations (`MACE-MH-1`, `MACE-MP-0b3`):** https://github.com/ACEsuit/mace-foundations
- **SevenNet (`SevenNet-0`):** https://github.com/MDIL-SNU/SevenNet
- **Equitrain phonon benchmark:** https://bamescience.github.io/equitrain/phonon-finetuning-paper/
- **MPtrj reference structures:** https://chgnet.lbl.gov/

---

## License

Released under the [MIT License](LICENSE). Third-party datasets and pretrained checkpoints remain subject to their respective original licenses.
