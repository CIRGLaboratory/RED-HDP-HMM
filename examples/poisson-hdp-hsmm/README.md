# Poisson-HDP-HSMM

This directory contains example scripts for the **Poisson Hierarchical Dirichlet Process Hidden Semi-Markov Model (Poisson-HDP-HSMM)**.

## Model Overview

The Poisson-HDP-HSMM extends the standard HDP-HMM by explicitly modeling state durations using a **Poisson distribution**, providing a simpler alternative to the negative binomial duration model.

### Key Features

1. **Explicit State Durations**: Models how long the system stays in each state
   - Duration in state k: `d_k ~ Poisson(λ_k)`
   - Prior: `λ_k ~ Gamma(a_0, b_0)`
   - Posterior: `λ_k | data ~ Gamma(a_0 + Σd_k, b_0 + n_k)` (conjugate!)

2. **Simpler than Negative Binomial**:
   - Single parameter (λ) vs. two parameters (r, p)
   - No Polya-Gamma augmentation needed
   - Closed-form conjugate posterior updates
   - Faster sampling

3. **Flexible Observations**:
   - Poisson observations (count data)
   - Auto-regressive (AR) observations (continuous sequences)

4. **Bayesian Nonparametric**:
   - Automatically discovers number of states
   - Hierarchical Dirichlet Process prior
   - Sticky transitions (disentangled formulation)

## Model Specification

### Full Model

```
State sequence:       z_t ∈ {1, ..., K}
Duration:             d_t ~ Poisson(λ_{z_t})
Observations:         y_t | z_t ~ F(θ_{z_t})

Transition priors:
  π_k ~ Dir(α_0 β)                    # State transitions
  β ~ Dir(γ_0/L, ..., γ_0/L)          # Base measure

Duration priors:
  λ_k ~ Gamma(a_0, b_0)                # Poisson rate parameters

Hyperpriors:
  α_0 ~ Gamma(a_α, b_α)
  γ_0 ~ Gamma(a_γ, b_γ)
  (ρ_0, ρ_1) ~ [grid-based posterior]  # Stickiness parameters
```

### Advantages over Negative Binomial

| Feature | Negative Binomial | Poisson (This Model) |
|---------|------------------|---------------------|
| Parameters | r (size), p (prob) | λ (rate) |
| Augmentation | Polya-Gamma variables | None needed |
| Posterior | No closed form | Conjugate Gamma |
| Sampling Speed | Slower | Faster |
| Code Complexity | ~1200 lines | ~700 lines |

## Usage

### For Auto-Regressive (AR) Observations

```bash
python run_full_bayesian_approx_parallel_gibbs_ar.py \
    --seed 1 \
    --iters 100 \
    --file_name bee_seq_data \
    --L 40 \
    --D_max 100 \
    --poisson_a_0 2.0 \
    --poisson_b_0 0.5 \
    --n_cores 4
```

## Parameters

### Duration Parameters
- `poisson_a_0`: Gamma prior shape parameter for λ (default: 2.0)
- `poisson_b_0`: Gamma prior rate parameter for λ (default: 0.5)
  - Prior mean: `a_0/b_0` (default: 4.0 time steps)
  - Prior variance: `a_0/b_0²` (default: 8.0)

### Model Parameters
- `L`: Truncation level (upper bound on number of states, default: 40)
- `D_max`: Maximum duration to consider (default: 100)
- `iters`: Number of Gibbs iterations (default: 30)
- `n_cores`: Number of parallel cores (default: 2)

### HDP Hyperparameters
- `alpha0_a_pri`, `alpha0_b_pri`: Gamma prior for concentration parameter α_0
- `gamma0_a_pri`, `gamma0_b_pri`: Gamma prior for concentration parameter γ_0
- `p`: Stickiness transformation parameter (default: 3)

### AR Observation Parameters (for AR mode)
- `M0`: AR coefficient prior mean (default: 0.0)
- `V0`: AR coefficient prior variance (default: 1.0)
- `S0`: AR noise scaling (default: 0.75)
- `affine`: Include affine term in AR model (default: True)

## Output

Results are saved as pickle files containing:
- `zt`: State sequences
- `dt`: Duration sequences
- `poisson_params`: Duration model parameters (λ values)
- `lik_params`: Observation model parameters
- `pi_bar`, `pi_init`: Transition probabilities
- `hyper`: Hyperparameter samples
- `K`: Number of active states

## Example: Interpreting Duration Parameters

If `poisson_params['lambda'][k] = 5.0` for state k, then:
- Average duration in state k: 5 time steps
- Probability of duration = 3: `Poisson(3; λ=5) ≈ 0.14`
- Probability of duration = 5: `Poisson(5; λ=5) ≈ 0.18`
- Probability of duration ≥ 10: `1 - CDF(9; λ=5) ≈ 0.03`

## Implementation Details

### Sampler: `gibbs_approx_parallel_recurrent_poisson_duration.py`

Key functions:
- `init_gibbs_full_bayesian()`: Initialize all parameters
- `sample_zd_fmp()`: Sample states and durations (parallel)
- `sample_poisson_parameters()`: Update λ using conjugate Gamma posterior
- `sample_m()`, `sample_beta()`, `sample_pi()`: Update HDP parameters
- `sample_rho()`: Update stickiness parameters

### Computational Complexity

Per iteration:
- State/duration sampling: O(T × L × D_max) per sequence
- Duration parameter update: O(L) with conjugacy
- HDP parameter updates: O(L²)

With parallelization across sequences, scales well to large datasets.

## Comparison with Other Models

### vs. Standard HDP-HMM
- ✅ Explicit duration modeling (vs. geometric durations)
- ✅ More realistic for data with non-geometric persistence

### vs. Negative Binomial HDP-HSMM
- ✅ Simpler, faster sampling
- ✅ Fewer parameters
- ⚠️ Less flexible (only one parameter for mean/variance)
- ⚠️ May underfit highly variable durations

### When to Use Poisson Durations
- Durations are roughly symmetric around the mean
- Computational efficiency is important
- Data has moderate duration variability
- You want a simpler model to start with

### When to Use Negative Binomial
- Durations are highly variable or overdispersed
- Need separate control of mean and variance
- Willing to sacrifice speed for flexibility

## References

Based on:
- **DS-HDP-HMM**: Zhou, D., Gao, Y., Paninski, L. "Disentangled sticky hierarchical Dirichlet process hidden Markov model." ECML 2020.
- **HDP-HMM**: Teh, Y. W., Jordan, M. I., Beal, M. J., & Blei, D. M. (2006). Hierarchical Dirichlet processes.
- **HSMM**: Yu, S. Z. (2010). Hidden semi-Markov models.

## Directory Structure

```
poisson-hdp-hsmm/
├── README.md                                          # This file
└── run_full_bayesian_approx_parallel_gibbs_ar.py      # AR observations
```

## Troubleshooting

### Issue: K (number of states) is too large
- Decrease `L` (truncation level)
- Increase `gamma0_b_pri` (penalize more states)
- Increase `alpha0_b_pri` (encourage reuse of states)

### Issue: Durations are all very short
- Increase prior mean: larger `poisson_a_0` / `poisson_b_0`
- Check if `D_max` is large enough
- Verify stickiness parameters are being updated

### Issue: Slow sampling
- Decrease `D_max` if durations are short
- Increase `n_cores` for parallelization
- Use fewer iterations initially to test

## Contact

For questions about this implementation, please open an issue on the RED-HDP-HMM repository.
