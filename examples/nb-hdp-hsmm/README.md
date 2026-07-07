# NB-HDP-HSMM (Negative Binomial with Fixed r)

This directory contains example scripts for the **Negative Binomial Hierarchical Dirichlet Process Hidden Semi-Markov Model with Fixed r Parameter (NB-HDP-HSMM)**.

## Model Overview

The NB-HDP-HSMM uses a **Negative Binomial distribution with fixed r** for explicit state duration modeling. This provides a **sweet spot** between the simple Poisson model and the full negative binomial model.

### Key Features

1. **Explicit State Durations with Overdispersion**:
   - Duration in state k: `d_k ~ NegBin(r_fixed, p_k)`
   - r_fixed: **Fixed** dispersion parameter (same for all states)
   - p_k: State-specific success probability
   - Prior: `p_k ~ Beta(a_0, b_0)`
   - Posterior: `p_k | data ~ Beta(a_0 + r_fixed * n_k, b_0 + Σd_k)` (**conjugate!**)

2. **Advantages over Full NegBin**:
   - ✅ Conjugate Beta posterior (no Polya-Gamma augmentation!)
   - ✅ Closed-form updates: O(1) per state
   - ✅ Much simpler code (~700 lines vs ~1200)
   - ✅ Faster sampling

3. **Advantages over Poisson**:
   - ✅ Can model overdispersed durations (variance > mean)
   - ✅ Controlled by single r_fixed parameter
   - ✅ More flexible for heavy-tailed durations

4. **Trade-off**:
   - ⚠️ All states share same dispersion (r_fixed)
   - ⚠️ Less flexible than full NegBin (different r per state)
   - ✅ But much simpler and still very expressive!

## Model Specification

### Duration Distribution

```
Duration:     d_k ~ NegBin(r_fixed, p_k)
Prior:        p_k ~ Beta(a_0, b_0)
Posterior:    p_k ~ Beta(a_0 + r_fixed * n_k, b_0 + Σd_k)

Mean:         μ_k = r_fixed * p_k / (1 - p_k)
Variance:     σ²_k = μ_k * (1 + μ_k / r_fixed)
Var/Mean:     1 + μ_k / r_fixed  (overdispersion!)
```

### Understanding r_fixed

The parameter r_fixed controls **overdispersion** (how much variance exceeds the mean):

- **Small r_fixed** (e.g., 1-3): High overdispersion, heavy tails
  - Variance/Mean ≈ 1 + mean/r
  - Good for highly variable durations

- **Medium r_fixed** (e.g., 5-10): Moderate overdispersion
  - Balanced flexibility
  - **Recommended starting point**

- **Large r_fixed** (e.g., 50+): Low overdispersion
  - Approaches Poisson distribution
  - Similar to Poisson(λ)

### Full Generative Model

```
State transitions:
  π_k ~ Dir(α_0 β)
  β ~ Dir(γ_0/L, ..., γ_0/L)

State durations (KEY CONTRIBUTION):
  p_k ~ Beta(a_0, b_0)                 # State-specific
  d_t | z_t=k ~ NegBin(r_fixed, p_k)   # r_fixed is shared!

Observations:
  y_t | z_t=k ~ F(θ_k)                 # Poisson or AR

Hyperpriors:
  α_0, γ_0, (ρ_0, ρ_1) as in HDP-HMM
```

## Comparison Table

| Model | Parameters | Conjugacy | Overdispersion | Complexity |
|-------|-----------|-----------|----------------|------------|
| **Poisson-HSMM** | λ_k (1/state) | ✅ Gamma | ❌ No (Var=Mean) | ~700 lines |
| **NB-HSMM (this)** | r_fixed (global), p_k (per state) | ✅ Beta | ✅ Yes (controlled by r) | ~700 lines |
| **Full NB-HSMM** | r_k, p_k (2/state) | ❌ Polya-Gamma | ✅ Yes (per state) | ~1200 lines |

### When to Use Each

**Use Poisson-HSMM if**:
- Durations have variance ≈ mean
- Simplicity is paramount
- Durations are roughly symmetric

**Use NB-HSMM (this model) if**:
- Durations are overdispersed (variance > mean)
- Want conjugate updates (fast!)
- Okay with shared dispersion across states
- **Sweet spot for most applications** ⭐

**Use Full NB-HSMM if**:
- Need different dispersion per state
- Have very heterogeneous duration distributions
- Computational cost is acceptable

## Usage

### For Auto-Regressive (AR) Observations

```bash
python run_full_bayesian_approx_parallel_gibbs_ar.py \
    --seed 1 \
    --iters 100 \
    --file_name bee_seq_data \
    --L 40 \
    --D_max 100 \
    --nb_r_fixed 5.0 \
    --nb_a_0 1.0 \
    --nb_b_0 1.0 \
    --n_cores 4
```

## Parameters

### Duration Parameters (Key!)

- `nb_r_fixed`: **Fixed** dispersion parameter (default: 5.0)
  - Smaller = more overdispersion (variance >> mean)
  - Larger = less overdispersion (closer to Poisson)
  - **Recommendation**: Start with 5.0, adjust based on data

- `nb_a_0`: Beta prior shape 1 for p (default: 1.0)
- `nb_b_0`: Beta prior shape 2 for p (default: 1.0)
  - Uniform prior: a_0 = b_0 = 1
  - Prior mean of p: a_0 / (a_0 + b_0)

### Model Parameters

- `L`: Truncation level (default: 40 for AR, 20 for Poisson)
- `D_max`: Maximum duration to consider (default: 100)
- `iters`: Number of Gibbs iterations (default: 30)
- `n_cores`: Number of parallel cores (default: 2)

### HDP Hyperparameters

- `alpha0_a_pri`, `alpha0_b_pri`: Gamma prior for α_0
- `gamma0_a_pri`, `gamma0_b_pri`: Gamma prior for γ_0
- `p`: Stickiness transformation parameter (default: 3)

### AR Observation Parameters

- `M0`: AR coefficient prior mean (default: 0.0)
- `V0`: AR coefficient prior variance (default: 1.0)
- `S0`: AR noise scaling (default: 0.75)
- `affine`: Include affine term (default: True)

## Output

Results are saved as pickle files containing:
- `zt`: State sequences
- `dt`: Duration sequences
- `nb_params`: Duration model parameters
  - `r_fixed`: Fixed dispersion (unchanged)
  - `p`: Success probabilities (L-dimensional array)
- `lik_params`: Observation model parameters
- `pi_bar`, `pi_init`: Transition probabilities
- `hyper`: Hyperparameter samples
- `K`: Number of active states

## Understanding Duration Parameters

### Computing Statistics

Given fitted parameters for state k:

```python
r_fixed = nb_params['r_fixed']  # e.g., 5.0
p_k = nb_params['p'][k]         # e.g., 0.3

# Mean duration
mean_k = r_fixed * p_k / (1 - p_k)  # e.g., 5 * 0.3 / 0.7 ≈ 2.14

# Variance
var_k = mean_k * (1 + mean_k / r_fixed)  # e.g., 2.14 * (1 + 2.14/5) ≈ 3.06

# Overdispersion ratio
ratio = var_k / mean_k  # e.g., 3.06 / 2.14 ≈ 1.43
```

### Example: Effect of r_fixed

For mean duration = 10:

| r_fixed | Variance | Var/Mean | Interpretation |
|---------|----------|----------|----------------|
| 1 | 110 | 11.0 | Highly overdispersed |
| 5 | 30 | 3.0 | Moderately overdispersed |
| 10 | 20 | 2.0 | Mildly overdispersed |
| 50 | 12 | 1.2 | Nearly Poisson |
| ∞ | 10 | 1.0 | Poisson limit |

## Implementation Details

### Sampler: `gibbs_approx_parallel_recurrent_nb_duration.py`

Key functions:
- `init_gibbs_full_bayesian()`: Initialize all parameters
- `sample_zd_fmp()`: Sample states and durations (parallel)
- `sample_nb_parameters()`: **Update p using conjugate Beta posterior**
  - No Polya-Gamma augmentation needed!
  - Closed-form: p_k ~ Beta(a_0 + r * n_k, b_0 + Σd_k)
- `sample_m()`, `sample_beta()`, `sample_pi()`: Update HDP parameters
- `sample_rho()`: Update stickiness parameters

### Conjugate Update (Key Advantage!)

```python
def sample_nb_parameters(zt_ls, dt_ls, nb_params, L):
    r_fixed = nb_params['r_fixed']
    a_0, b_0 = nb_params['a_0'], nb_params['b_0']

    for k in range(L):
        # Count statistics
        n_k = number of durations in state k
        sum_d_k = sum of durations in state k

        # Conjugate Beta posterior (CLOSED FORM!)
        a_post = a_0 + r_fixed * n_k
        b_post = b_0 + sum_d_k

        # Sample (no MCMC needed!)
        p[k] = Beta(a_post, b_post)

    return p
```

**No Polya-Gamma augmentation = much simpler than full NegBin!**

## Choosing r_fixed

### Method 1: Based on Expected Overdispersion

If you know durations have variance ≈ c * mean:
- c ≈ 1: Use Poisson (no overdispersion)
- c ≈ 2: Use r_fixed ≈ mean duration
- c ≈ 3-5: Use r_fixed ≈ mean duration / 2
- c > 5: Use r_fixed ≈ 1-3 (high overdispersion)

### Method 2: Empirical

1. Run with r_fixed = 5 (reasonable default)
2. Examine fitted mean durations and empirical variances
3. Compute avg(variance / mean) across states
4. If ratio << 2: increase r_fixed
5. If ratio >> 3: decrease r_fixed

### Method 3: Grid Search

Try r_fixed ∈ {1, 3, 5, 10, 20} and compare:
- Model fit (log-likelihood)
- Duration distribution match
- Computational time

## Troubleshooting

### Issue: Mean durations are unrealistic

- Check prior: Beta(a_0, b_0) should not be too informative
- Try a_0 = b_0 = 1 (uniform prior)
- Check if D_max is large enough

### Issue: All states have similar durations

- Might need different r per state (use full NegBin model)
- Or try different priors: smaller a_0, b_0

### Issue: High variance, poor fit

- Decrease r_fixed for more overdispersion
- Or switch to full NegBin model

### Issue: Sampler is slow

- Increase n_cores for parallelization
- Decrease D_max if durations are short
- This model should be faster than full NegBin!

## Mathematical Derivation

### Conjugate Posterior

Likelihood for n observations {d_1, ..., d_n} from state k:

```
L(p_k | {d_i}) = ∏ NegBin(d_i | r, p_k)
               ∝ p_k^(r*n) * (1-p_k)^(Σd_i)
```

Prior:
```
π(p_k) = Beta(p_k | a_0, b_0) ∝ p_k^(a_0-1) * (1-p_k)^(b_0-1)
```

Posterior (by conjugacy):
```
π(p_k | {d_i}) ∝ p_k^(a_0 + r*n - 1) * (1-p_k)^(b_0 + Σd_i - 1)
                = Beta(p_k | a_0 + r*n, b_0 + Σd_i)
```

**This is why fixed r gives conjugacy!**

## References

- **Negative Binomial Distribution**: Properties and applications in duration modeling
- **HDP-HMM**: Teh, Y. W., Jordan, M. I., et al. (2006)
- **HSMM**: Yu, S. Z. (2010). Hidden semi-Markov models
- **DS-HDP-HMM**: Zhou, D., et al. (2020)

## Example Output Interpretation

```python
# Load results
import pickle
with open('output/results.pickle', 'rb') as f:
    res = pickle.load(f)

nb_params = res['nb_params']
K = res['K']

print(f"Fixed dispersion: r = {nb_params['r_fixed']}")
for k in range(K):
    p_k = nb_params['p'][k]
    mean_k = nb_params['r_fixed'] * p_k / (1 - p_k)
    var_k = mean_k * (1 + mean_k / nb_params['r_fixed'])
    print(f"State {k}: p={p_k:.3f}, mean={mean_k:.2f}, var={var_k:.2f}, var/mean={var_k/mean_k:.2f}")
```

## Summary

**NB-HDP-HSMM with fixed r** provides:
- ✅ Overdispersion modeling (better than Poisson)
- ✅ Conjugate updates (better than full NegBin)
- ✅ Fast sampling (~700 lines, no Polya-Gamma)
- ✅ Single global parameter (r_fixed) to tune

**Best choice for most practical applications requiring duration modeling with overdispersion!**
