# RED-HDP-HMM

**Recurrent Explicit-Duration Hierarchical Dirichlet Process Hidden Markov Models** — Bayesian
nonparametric sequential models whose state **durations depend on the observations**, together
with the weak-limit (approximate, parallel) Gibbs samplers used to fit them.

This is the reference implementation accompanying our ICML 2026 paper:

> **RED-HDP-HMM: Observation-Dependent Durations for Bayesian Nonparametric Sequential Models**
> Mikołaj Słupiński and Piotr Lipiński (University of Wrocław).
> International Conference on Machine Learning (ICML), 2026.
> Poster: https://icml.cc/virtual/2026/poster/64513

## Attribution

This repository **builds on and reuses code from
[`zhd96/ds-hdp-hmm`](https://github.com/zhd96/ds-hdp-hmm)** (Zhou, Gao, and Paninski,
*"Disentangled Sticky Hierarchical Dirichlet Process Hidden Markov Model"*, ECML-PKDD 2020,
https://arxiv.org/abs/2004.03019). The base **HDP-HMM / S-HDP-HMM / DS-HDP-HMM** weak-limit
samplers, the shared utilities, and the example-runner scaffolding originate in that project.
The **recurrent**, **explicit-duration (RED)**, and **HSMM duration** extensions — and the
observation-dependent duration model that is the subject of the paper — are contributed here.
Please cite both works if you use this code (see [Citation](#citation)).

## Models

Each model has its own directory under `examples/`; all share the samplers in `code/`. Every
runner uses **autoregressive (AR) emissions** and a **weak-limit (approximate, parallel) Gibbs
sampler**.

| `examples/` directory | Model | Sampler module in `code/` |
| --- | --- | --- |
| `hdp-hmm/` | HDP-HMM (baseline) | `gibbs_approx_parallel_efox.py` |
| `s-hdp-hmm/` | Sticky HDP-HMM | `gibbs_approx_parallel_efox.py` |
| `ds-hdp-hmm/` | Disentangled Sticky HDP-HMM | `gibbs_approx_parallel.py` |
| `recurrent-ds-hdp-hmm/` | Recurrent DS-HDP-HMM | `gibbs_approx_parallel_recurrent.py` |
| `recurrent-ed-ds-hdp-hmm/` | **RED-HDP-HMM** (loopy, explicit duration) | `gibbs_approx_parallel_recurrent_explicit_duration.py` |
| `recurrent-nonloopy-ed-ds-hdp-hmm/` | **RED-HDP-HMM** (non-loopy) | `gibbs_approx_parallel_recurrent_nonloopy_explicit_duration.py` |
| `noepsilon-recurrent-ed-ds-hdp-hmm/` | **RED-HDP-HMM** (loopy, no-ε) | `gibbs_approx_parallel_noepsilon_recurrent_explicit_duration.py` |
| `noepsilon-recurrent-nonloopy-ed-ds-hdp-hmm/` | **RED-HDP-HMM** (non-loopy, no-ε) | `gibbs_approx_parallel_noepsilon_recurrent_nonloopy_explicit_duration.py` |
| `nb-hdp-hsmm/` | Negative-Binomial-duration HDP-HSMM (baseline) | `gibbs_approx_parallel_recurrent_nb_duration.py` |
| `poisson-hdp-hsmm/` | Poisson-duration HDP-HSMM (baseline) | `gibbs_approx_parallel_recurrent_poisson_duration.py` |

HDP-HMM and S-HDP-HMM share the `_efox` weak-limit sampler and differ only in their stickiness
hyperparameters. See [`DURATION_MODELS_COMPARISON.md`](DURATION_MODELS_COMPARISON.md) for how to
choose among the explicit-duration (HSMM) models, and the `README.md` inside `examples/nb-hdp-hsmm/`
and `examples/poisson-hdp-hsmm/` for the duration-model details.

## Installation

Python ≥ 3.9. Install the dependencies with pip:

```bash
pip install -r requirements.txt
```

or create a conda environment:

```bash
conda env create -f environment.yml
conda activate red-hdp-hmm
```

Dependencies: `numpy`, `scipy`, `matplotlib`, `icecream`, `polyagamma`, `pathos`.

## Usage

Run a model from **inside its example directory** (the scripts locate the library and datasets
via the relative paths `../../code/` and `../../data/`). For example, to fit the recurrent
DS-HDP-HMM on the bundled `toy0` dataset:

```bash
cd examples/recurrent-ds-hdp-hmm
python run_full_bayesian_approx_parallel_gibbs_ar_keyword_args.py \
    --file_name toy0 \
    --iters 1000 \
    --n_cores 4 \
    --L 20 \
    --rlt_path ./output/
```

Each directory contains two runners:

- `run_full_bayesian_approx_parallel_gibbs_ar_keyword_args.py` — **fit** the model.
- `run_full_bayesian_approx_and_prediction_parallel_gibbs_ar_keyword_args.py` — fit **and**
  produce held-out predictions (the HSMM baselines ship the fit runner only, without the
  `keyword_args` suffix).

### Common arguments

| Argument | Meaning |
| --- | --- |
| `--file_name` | Dataset name **without** the `.npz` extension; loaded from `../../data/`. |
| `--iters` | Number of Gibbs iterations. |
| `--n_cores` | Parallel worker processes (`1` = serial). |
| `--seed` | Random seed. |
| `--L` | Weak-limit truncation level (rule of thumb: ≈ 2× the expected number of states). |
| `--rlt_path` | Output directory for the JSON config and result pickle. |
| `--affine`, `--M0`, `--V0`, `--S0` | Matrix-normal-inverse-Wishart priors for the AR emissions. |
| `--init_way` | Initialisation: `prior` or `hmm`. |

Explicit-duration (HSMM) runners add `--D_max` (maximum duration) plus the duration-prior
hyperparameters — `--nb_r_fixed`, `--nb_a_0`, `--nb_b_0` (NB) or `--poisson_a_0`, `--poisson_b_0`
(Poisson).

> **Note:** `--rlt_path` is used as a filename **prefix**, so it must end with a trailing slash
> (e.g. `./output/`, not `./output`) for results to land inside the directory.

Results are written to `--rlt_path` as a `.json` file (the run configuration) and a `.pickle`
file (state sequences, durations, transition/emission parameters, hyperparameter samples, and
held-out log-likelihoods).

## Data

Sample datasets live in `data/` and are loaded by name (each `.npz` provides at least a
`yt_train` array; AR/prediction runners also use `yt_test`):

- **Synthetic** — `toy0`–`toy2`, `nascar`, `new_nascar`(`_long`, `_super_long`),
  `square_recurrent2`, `fix_8states_*` (with matching `test_*` splits).
- **Bee dance** (`bee_seq_data`) — AR observations, sequences 4–6 from Oh et al. (2008).
- **Neural / behavioral** — `i01_maze15_2d_data_100ms_sample_trials` (hippocampal recordings,
  Pastalkova et al.), `behavenet`(`_standardized`), and `moseq_small*` (mouse behavior).
- **Human Activity Recognition** — `har_small` (a subset). The full `har_full.npz` (~60 MB) is
  **not** bundled; obtain the complete data from the
  [UCI HAR dataset](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones).

## Repository layout

```
code/       weak-limit AR Gibbs samplers + shared utilities (util.py, mcmc_diagnostics.py)
data/       sample datasets (.npz / .npy)
examples/   one directory per model, each with its runner script(s)
DURATION_MODELS_COMPARISON.md   guide to the explicit-duration (HSMM) models
```

## Citation

```bibtex
@inproceedings{slupinski2026red,
  title     = {{RED-HDP-HMM}: Observation-Dependent Durations for Bayesian Nonparametric Sequential Models},
  author    = {S{\l}upi{\'n}ski, Miko{\l}aj and Lipi{\'n}ski, Piotr},
  booktitle = {Proceedings of the 43rd International Conference on Machine Learning (ICML)},
  year      = {2026},
  url       = {https://icml.cc/virtual/2026/poster/64513}
}

@inproceedings{zhou2020disentangled,
  title     = {Disentangled Sticky Hierarchical Dirichlet Process Hidden Markov Model},
  author    = {Zhou, Ding and Gao, Yuanjun and Paninski, Liam},
  booktitle = {Machine Learning and Knowledge Discovery in Databases (ECML-PKDD)},
  year      = {2020},
  url       = {https://arxiv.org/abs/2004.03019}
}
```

## License

Released under the MIT License — see [LICENSE](LICENSE). Note that portions of `code/` and
`examples/` derive from the (unlicensed) [`zhd96/ds-hdp-hmm`](https://github.com/zhd96/ds-hdp-hmm)
project; the MIT grant here covers the recurrent / RED / HSMM additions contributed by this work.
