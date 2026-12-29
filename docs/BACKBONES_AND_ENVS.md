# Backbone Environments & Differentiable Wrappers

Reference guide for setting up pretrained MLIP environments and using the differentiable wrappers under `src/acaf/backbones/`.

## 1. Tested Environments

Because several atomistic foundation model ecosystems pin incompatible versions of PyTorch, `e3nn`, or `ase`, we recommend separate virtual environments per backbone family:

| Environment | Python | PyTorch / CUDA | Key Packages | Backbones |
|---|---|---|---|---|
| `.venv` | 3.12 | 2.14+cu130 | `mace-torch=0.3.16`, `e3nn=0.4.4`, `ase=3.29.0`, `phonopy=4.8.6`, `pytest` | Dev, unit tests, MACE |
| `.venv-mace` | 3.11 | 2.5+cu124 | `mace-torch=0.3.16`, `e3nn=0.4.4`, `ase=3.29.0` | MACE-MH-1, MACE-MP-0b3 |
| `.venv-gnn` | 3.11 | 2.5+cu124 | `sevenn=0.13.0`, `mattersim=1.2.3`, `e3nn` | SevenNet-MF, MatterSim-5M |
| `.venv-orb` | 3.11 | 2.6+cu124 | `orb-models=0.5.5`, `e3nn=0.5.6`, `ase=3.29.0` | ORB-v3 |
| `.venv-nequip` | 3.10 | 2.9+cu128 | `nequip=0.16.2`, `e3nn=0.5.9`, `ase=3.27.0` | NequIP-OAM-L, Allegro-OAM-L |
| `.venv-matgl` | 3.12 | 2.11+cu128 | `matgl=4.1.4`, `e3nn=0.6.0`, `ase=3.29.0` | CHGNet-MatPES, M3GNet-MatPES |
| `.venv-dpa` | 3.12 | 2.11+cu128 | `deepmd-kit>=3.2`, `e3nn=0.6.0`, `ase=3.29.0` | DPA4-Air, DPA4-Max |

### Required Runtime Flags

For consistent checkpoint loading and autograd behavior across PyTorch 2.5–2.14, export:

```bash
export TORCHDYNAMO_DISABLE=1
export TORCH_COMPILE_DISABLE=1
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
```

`src/acaf/backbones/registry.py` locates backbone interpreters via the `.venv-<env>/bin/python` convention and honors `ACAF_PYTHON_<ENV>` overrides (for example, `ACAF_PYTHON_MACE`).

## 2. Differentiable Wrapper Notes (`src/acaf/backbones/`)

All non-MACE wrappers expose a uniform differentiable interface (`graphs`, `collate`, `pos`, `node_batch`, `energy_and_features`, `edge_vectors`) so atomic forces can be computed as $`F = -\nabla_R E`$ without ASE calculators detaching the autograd graph:

- **MACE (`mace.modules.lora`)**: `inject_lora(model, rank=..., alpha=..., wrap_equivariant=True, wrap_dense=True)` wraps equivariant and dense layers; `mace_features.py` extracts invariant `0e` node features.
- **SevenNet-MF**: Recomputes differentiable edge vectors with `EdgePreprocess` before the forward pass and pins the target modality in the wrapper.
- **NequIP / Allegro**: ASE calculators and top-level force outputs consume the autograd graph internally, so `NequipBB` and `AllegroBB` call `model.model.func` directly.
- **DPA4**: `DPA4AirBB` calls `model.forward_common(..., atomic_output_only=True)` with `coord.requires_grad_(True)` and uses H-indexed atomic types (`Z - 1`).
- **CHGNet / M3GNet (MatGL)**: `backbone_matgl.py` replicates `Potential`'s exact `data_std * E + data_mean + element_refs` scaling so predicted energies and forces match the calculator scale.
- **ORB-v3**: Note that last-layer node latents are not rotation invariant; force/energy probes should account for this when constructing anchor features.

## 3. Pretrained Weights

Pretrained checkpoints are **not** redistributed with this repository. Obtain them directly from their official upstream repositories (such as [MACE](https://github.com/ACEsuit/mace-foundations) and [SevenNet](https://github.com/MDIL-SNU/SevenNet)) and respect each model's original license.
