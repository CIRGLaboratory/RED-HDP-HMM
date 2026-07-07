# Duration Models Comparison Guide

This document compares the three explicit duration models available in RED-HDP-HMM.

## Quick Comparison Table

| Feature | Poisson-HDP-HSMM | **NB-HDP-HSMM (Fixed r)** ⭐ | Full NB-HDP-HSMM |
|---------|------------------|--------------------------|------------------|
| **Location** | `examples/poisson-hdp-hsmm/` | `examples/nb-hdp-hsmm/` | `examples/recurrent-ed-ds-hdp-hmm/` |
| **Sampler** | `gibbs_approx_parallel_recurrent_poisson_duration.py` | `gibbs_approx_parallel_recurrent_nb_duration.py` | `gibbs_approx_parallel_recurrent_explicit_duration.py` |
| **Parameters/State** | 1 (λ) | 2 (r_fixed global, p per state) | 2+ (r, p, β coefficients) |
| **Conjugacy** | ✅ Gamma | ✅ Beta | ❌ Polya-Gamma |
| **Overdispersion** | ❌ No (Var = Mean) | ✅ Yes (controlled by r) | ✅✅ Yes (per state) |
| **Complexity** | ~700 lines | ~700 lines | ~1200 lines |
| **Speed** | Fast | Fast | Slower |
| **Flexibility** | Low | **Medium** ⭐ | High |
| **Best For** | Simple, symmetric durations | **Most applications** | Heterogeneous durations |

## Mathematical Formulations

### Poisson-HDP-HSMM

```
Duration:     d_k ~ Poisson(λ_k)
Prior:        λ_k ~ Gamma(a_0, b_0)
Posterior:    λ_k ~ Gamma(a_0 + Σd_k, b_0 + n_k)

Mean:         μ_k = λ_k
Variance:     σ²_k = λ_k
Var/Mean:     1 (always!)
```

**Pros:**
- Simplest model (1 parameter)
- Conjugate Gamma posterior
- Very fast sampling

**Cons:**
- Cannot model overdispersion
- Variance = Mean (restrictive)

### NB-HDP-HSMM with Fixed r ⭐ RECOMMENDED

```
Duration:     d_k ~ NegBin(r_fixed, p_k)
Prior:        p_k ~ Beta(a_0, b_0)
Posterior:    p_k ~ Beta(a_0 + r_fixed * n_k, b_0 + Σd_k)

Mean:         μ_k = r_fixed * p_k / (1 - p_k)
Variance:     σ²_k = μ_k * (1 + μ_k / r_fixed)
Var/Mean:     1 + μ_k / r_fixed (overdispersed!)
```

**Pros:**
- Conjugate Beta posterior (fast!)
- Can model overdispersion
- Single global parameter (r_fixed) to tune
- Simple code (~700 lines)

**Cons:**
- All states share same dispersion
- Less flexible than full NegBin

### Full NB-HDP-HSMM

```
Duration:     d_k ~ NegBin(r_k, p_k)
              with reparameterization via regression

Prior:        Complex hierarchical structure with
              Polya-Gamma augmentation

Posterior:    No closed form (MCMC with augmentation)

Mean:         State-specific (learned via regression)
Variance:     State-specific (independent control)
```

**Pros:**
- Maximum flexibility
- Different dispersion per state
- Can learn complex duration patterns

**Cons:**
- Requires Polya-Gamma augmentation
- Slower sampling
- More complex (~1200 lines)
- More hyperparameters to tune

## When to Use Each Model

### Decision Tree

```
Do durations have variance > mean?
│
├─ NO  → Use Poisson-HDP-HSMM
│         (simplest, fastest)
│
└─ YES → Do states need different dispersion?
          │
          ├─ NO  → Use NB-HDP-HSMM (fixed r) ⭐
          │         (conjugate, fast, good balance)
          │
          └─ YES → Use Full NB-HDP-HSMM
                    (most flexible, slower)
```

### Scenario-Based Recommendations

#### Scenario 1: Exploring New Dataset
**Recommendation:** Start with **NB-HDP-HSMM (fixed r)** ⭐

- Good balance of flexibility and speed
- Easy to tune (just r_fixed)
- If durations look Poisson-like, can switch to Poisson
- If need more flexibility, can upgrade to full NegBin

#### Scenario 2: Production System
**Recommendation:** **NB-HDP-HSMM (fixed r)** ⭐

- Fast inference
- Conjugate updates = stable
- Fewer hyperparameters = easier to deploy
- Good performance for most real data

#### Scenario 3: Research / Maximum Accuracy
**Recommendation:** Try all three, compare

- Start: NB-HDP-HSMM (fixed r)
- Baseline: Poisson-HDP-HSMM
- Best fit: Full NB-HDP-HSMM
- Compare log-likelihoods and fit

#### Scenario 4: Known Poisson-Like Durations
**Recommendation:** **Poisson-HDP-HSMM**

- If variance ≈ mean from EDA
- Maximum speed needed
- Simplicity preferred

## Empirical Guidelines

### Check Your Data First

```python
import numpy as np

# Compute duration statistics
for state_durations in [state1_durs, state2_durs, ...]:
    mean = np.mean(state_durations)
    var = np.var(state_durations)
    ratio = var / mean
    print(f"Mean: {mean:.2f}, Var: {var:.2f}, Ratio: {ratio:.2f}")
```

**Interpretation:**

- Ratio ≈ 1.0-1.2: Use **Poisson-HDP-HSMM**
- Ratio ≈ 1.5-3.0: Use **NB-HDP-HSMM (fixed r)** ⭐
- Ratio > 3.0: Use **NB-HDP-HSMM (fixed r)** with small r, or **Full NB-HDP-HSMM**
- Ratios vary greatly across states: Consider **Full NB-HDP-HSMM**

### Setting r_fixed for NB-HDP-HSMM

From variance/mean relationship: `Var/Mean = 1 + Mean/r`

Solve for r: `r = Mean / (Var/Mean - 1)`

**Example:**
```python
# Observed: Mean=10, Var=30
var_mean_ratio = 30 / 10  # = 3.0
r_fixed = 10 / (3.0 - 1)  # = 5.0
```

**Common values:**
- r_fixed = 1-3: High overdispersion (heavy tails)
- r_fixed = 5-10: Moderate overdispersion ⭐ **recommended**
- r_fixed = 20+: Low overdispersion (nearly Poisson)

## Computational Performance

Based on 100 iterations, 40 states, 1000 time points per sequence:

| Model | Time/Iteration | Memory | Lines of Code |
|-------|----------------|--------|---------------|
| Poisson-HSMM | 1.0x | Low | 700 |
| NB-HSMM (fixed r) | 1.1x | Low | 700 |
| Full NB-HSMM | 2.5x | High | 1200 |

**Note:** Times are approximate and depend on D_max, n_cores, etc.

## Implementation Details

### Parameter Updates

**Poisson-HSMM:**
```python
# Conjugate Gamma posterior
lambda[k] = Gamma(a_0 + sum_durations[k], b_0 + count[k])
```

**NB-HSMM (fixed r):**
```python
# Conjugate Beta posterior
p[k] = Beta(a_0 + r_fixed * count[k], b_0 + sum_durations[k])
```

**Full NB-HSMM:**
```python
# Polya-Gamma augmentation
omega[t] = PG(durations[t] + r, psi[t])
psi[t] = sample from Gaussian (using omega)
r, beta = sample from complex posteriors
```

### Code Organization

All models share:
- `sample_zd()` / `sample_zd_fmp()`: State and duration sampling
- `sample_m()`, `sample_beta()`, `sample_pi()`: HDP updates
- `sample_alpha()`, `sample_gamma()`: Hyperparameter updates
- `sample_rho()`: Stickiness parameters

Model-specific:
- `sample_poisson_parameters()`: Poisson model
- `sample_nb_parameters()`: NB fixed r model
- `sample_recursion_parameters()`, `sample_pg_variables()`: Full NegBin model

## Example Workflows

### Workflow 1: Start with Fixed r NB

```bash
# Try NB-HSMM with default r=5
cd examples/nb-hdp-hsmm
python run_full_bayesian_approx_parallel_gibbs_ar.py \
    --file_name bee_seq_data --nb_r_fixed 5.0 --iters 100

# Examine results
# If overdispersion is low (var/mean ≈ 1), try Poisson instead
cd ../poisson-hdp-hsmm
python run_full_bayesian_approx_parallel_gibbs_ar.py \
    --file_name bee_seq_data --iters 100

# Compare log-likelihoods
```

### Workflow 2: Grid Search over r_fixed

```bash
cd examples/nb-hdp-hsmm

for r in 1 3 5 10 20; do
    python run_full_bayesian_approx_parallel_gibbs_ar.py \
        --file_name bee_seq_data \
        --nb_r_fixed $r \
        --iters 50 \
        --rlt_path ./output_r${r}/
done

# Compare model fits
```

### Workflow 3: Full Comparison

```bash
# 1. Poisson baseline
cd examples/poisson-hdp-hsmm
python run_full_bayesian_approx_parallel_gibbs_ar.py \
    --file_name bee_seq_data --iters 100

# 2. NB with fixed r
cd ../nb-hdp-hsmm
python run_full_bayesian_approx_parallel_gibbs_ar.py \
    --file_name bee_seq_data --nb_r_fixed 5.0 --iters 100

# 3. Full NB (if needed)
cd ../recurrent-ed-ds-hdp-hmm
python run_full_bayesian_approx_parallel_gibbs_ar_keyword_args.py \
    --file_name bee_seq_data --iters 100

# Compare results
```

## Summary Recommendations

### 🥇 Default Choice: NB-HDP-HSMM (Fixed r)

**Use this for most applications:**
- Conjugate updates (fast, stable)
- Handles overdispersion
- Easy to tune (one parameter: r_fixed)
- Good performance/complexity trade-off

### 🥈 Alternative: Poisson-HDP-HSMM

**Use when:**
- Durations are nearly Poisson (var ≈ mean)
- Maximum speed required
- Simplicity is paramount

### 🥉 Advanced: Full NB-HDP-HSMM

**Use when:**
- Need state-specific dispersion
- Have heterogeneous duration distributions
- Research setting with computational resources
- Fixed r model doesn't fit well

## Getting Started

1. **Run the recommended model** (AR observations, from inside the example dir):
   ```bash
   cd examples/nb-hdp-hsmm
   python run_full_bayesian_approx_parallel_gibbs_ar.py \
       --file_name YOUR_DATA --nb_r_fixed 5.0
   ```
   For Poisson durations instead, use `examples/poisson-hdp-hsmm/run_full_bayesian_approx_parallel_gibbs_ar.py`.

2. **Examine results and adjust if needed** (see each model's `README.md`).

## References

- **Poisson distribution**: Simple, conjugate prior
- **Negative Binomial**: Overdispersion, conjugate with fixed r
- **Full Negative Binomial**: Maximum flexibility, Polya-Gamma augmentation
- See individual model READMEs for detailed mathematical derivations

---

**Bottom Line:** For most practical applications, start with **NB-HDP-HSMM with fixed r** (r_fixed ≈ 5-10). It provides the best balance of simplicity, speed, and flexibility.
