## Example script for running NB-HDP-HSMM with AR observations
## Negative Binomial with FIXED r parameter (simpler than full model)
##
## Usage:
## python run_full_bayesian_approx_parallel_gibbs_ar.py --seed 1 --iters 30 --file_name bee_seq_data --L 40

import argparse
import os
import time
import numpy as np
import sys
import pickle
import json
import datetime

sys.path.append('../../code/')
from gibbs_approx_parallel_recurrent_nb_duration import *
from mcmc_diagnostics import timing_snapshot
from util import *

default_config = {
    "seed": 1,
    "p": 3,
    "n0": 2,
    "alpha0_a_pri": 1,
    "alpha0_b_pri": 0.01,
    "gamma0_a_pri": 2,
    "gamma0_b_pri": 1,
    "v0_num_grid": 30,
    "v1_num_grid": 30,
    "iters": 30,  ## number of iterations
    "n_cores": 2,
    "init_way": "prior",
    "file_name": "bee_seq_data",  ## file name of data
    "rlt_path": "./output/",  ## path to save results
    "L": 40,  ## truncation level
    'M0': 0.,  ## AR prior mean
    'V0': 1.,  ## AR prior variance
    'S0': 0.75,  ## AR noise scaling
    'affine': True,  ## include affine term
    "nb_r_fixed": 5.0,  ## FIXED r parameter (controls overdispersion, same for all states)
    "nb_a_0": 1.0,  ## Beta prior shape 1 for p
    "nb_b_0": 1.0,  ## Beta prior shape 2 for p
    "D_max": 100,  ## maximum duration
}


def setup_parser():
    parser = argparse.ArgumentParser()
    for k, v in default_config.items():
        type_v = type(v)
        if type_v == type(None):
            type_v = str
        parser.add_argument(f'--{k}', default=v, type=type_v)
    return parser


parser = setup_parser()
args = parser.parse_args()

ct = datetime.datetime.now()
run_start_time = time.perf_counter()

seed_vec = [111, 222, 333, 444, 555, 666, 777, 888, 999, 1000]
seed = int((int(args.seed) - 1) % 10)
np.random.seed(seed_vec[seed])

## Set parameters
p = args.p
v0_range = [0.01, 0.99]
v1_range = [0.01, 2]
alpha0_a_pri = args.alpha0_a_pri
alpha0_b_pri = args.alpha0_b_pri
gamma0_a_pri = args.gamma0_a_pri
gamma0_b_pri = args.gamma0_b_pri
v0_num_grid = args.v0_num_grid
v1_num_grid = args.v1_num_grid
iters = args.iters
n_cores = args.n_cores
init_way = args.init_way
file_name = args.file_name
rlt_path = args.rlt_path
os.makedirs(rlt_path, exist_ok=True)
L = args.L
D_max = args.D_max

# Load data
dat = np.load('../../data/' + file_name + '.npz', allow_pickle=True)
yt_all_ls = dat['yt_train']
yt_test_ls = dat['yt_test']
del dat

D = yt_all_ls[0].shape[-1] if len(yt_all_ls[0].shape) > 1 else 1

# NegBin duration parameters (r is FIXED, only p varies per state)
nb_params = {
    "r_fixed": args.nb_r_fixed,  # Fixed dispersion (same for all states)
    "a_0": args.nb_a_0,  # Beta prior for p
    "b_0": args.nb_b_0,
}

m_multi = yt_all_ls[0].shape[-1]
m_multi1 = m_multi if not args.affine else m_multi + 1
S0 = np.cov((np.concatenate(yt_all_ls, axis=0)[:-1] - np.concatenate(yt_all_ls, axis=0)[1:]).T) * args.S0

prior_params = {
    'M0': np.zeros((m_multi, m_multi1)) + args.M0,
    'V0': np.identity(m_multi1) * args.V0,
    'S0': S0,
    'n0': m_multi1 + args.n0
}

mode = 'ar'

# Save configuration
with open(rlt_path + file_name + '_nb_hdp_hsmm_' + f"{str(ct).replace(' ', '_').replace(':', '_')}_" + str(
        seed) + '.json', "w") as ofile:
    json.dump(vars(args), ofile)

# Initialize sampler
print(f"Initializing NB-HDP-HSMM (fixed r={args.nb_r_fixed})...")
if init_way == 'prior':
    param_dic = init_gibbs_full_bayesian(
        p=p, v0_range=v0_range, v1_range=v1_range,
        alpha0_a_pri=alpha0_a_pri, alpha0_b_pri=alpha0_b_pri,
        gamma0_a_pri=gamma0_a_pri, gamma0_b_pri=gamma0_b_pri,
        prior_params=prior_params, nb_params=nb_params,
        L=L, mode=mode, yt_ls=yt_all_ls, affine=args.affine
    )

    rho0 = param_dic["rho0"]
    rho1 = param_dic["rho1"]
    alpha0 = param_dic["alpha0"]
    alpha0_init = param_dic["alpha0_init"]
    gamma0 = param_dic["gamma0"]
    init_suff_stats = param_dic["init_suff_stats"]
    L = param_dic["L"]
    beta_vec = param_dic["beta_vec"]
    pi_bar = param_dic["pi_bar"]
    pi_init = param_dic["pi_init"]
    lik_params = param_dic["lik_params"]
    nb_params = param_dic["nb_params"]

print(f"Starting NB-HDP-HSMM inference with {iters} iterations...")
print(f"Data: {file_name}, L={L}, D_max={D_max}")
print(f"Duration: NegBin(r_fixed={nb_params['r_fixed']}, p_k ~ Beta({nb_params['a_0']}, {nb_params['b_0']}))")
print(f"  Mean duration in state k: r * p_k / (1 - p_k)")
print(f"  Variance/Mean ratio: 1 + mean/r (overdispersion controlled by r)")

# Gibbs sampling iterations
for it in range(iters):
    # Sample states and durations
    zt, dt, n_mat, dur_sum_vec, dur_cnt_vec, n_ft, K, uniq, suff_stats = sample_zd_fmp(
        yt_all_ls, pi_bar, pi_init, L, D_max, lik_params,
        nb_params, mode, init_suff_stats, n_cores, affine=args.affine
    )

    # Sample NegBin duration parameters (conjugate Beta posterior!)
    nb_params = sample_nb_parameters(zt, dt, nb_params, L)

    ## Sample HDP prior parameters
    m_mat, m_init = sample_m(n_mat, n_ft, beta_vec, alpha0, alpha0_init)
    beta_vec = sample_beta(m_mat, m_init, gamma0)
    pi_bar, pi_init = sample_pi(n_mat, n_ft, alpha0, alpha0_init, beta_vec)

    ## Sample observation likelihood parameters
    lik_params = sample_lik_params(suff_stats, mode, args.affine)

    ## Sample hyperparameters
    alpha0, alpha0_init = sample_alpha(m_mat, n_mat, alpha0, m_init, n_ft, alpha0_init, alpha0_a_pri, alpha0_b_pri)
    gamma0 = sample_gamma(K, m_mat, m_init, gamma0, gamma0_a_pri, gamma0_b_pri)
    rho0, rho1, posterior_grid = sample_rho(v0_range, v1_range, v0_num_grid, v1_num_grid, dur_sum_vec, dur_cnt_vec, p)

    if it % 10 == 0:
        # Compute mean durations for active states
        mean_dur = [nb_params['r_fixed'] * nb_params['p'][k] / (1 - nb_params['p'][k] + 1e-10)
                    for k in range(min(3, K))]
        print(f"Iter {it}/{iters}: K={K} states, mean_dur={[f'{d:.1f}' for d in mean_dur]}, p={nb_params['p'][:3]}")

    # Save checkpoint
    if it % 50 == 0 or it == iters - 1:
        with open(
                rlt_path + file_name + '_nb_hdp_hsmm_' + f"{str(ct).replace(' ', '_').replace(':', '_')}_" + str(
                    seed) + '.pickle', "wb") as ofile:
            res = {
                "zt": [zt],
                "dt": [dt],
                "hyper": [np.array([alpha0, gamma0, rho0, rho1, alpha0_init])],
                "it": it,
                "uniq": [uniq],
                "lik_params": [lik_params],
                "pi_init": pi_init,
                "n_mat": n_mat,
                "dur_sum_vec": dur_sum_vec,
                "dur_cnt_vec": dur_cnt_vec,
                "n_ft": n_ft,
                "K": K,
                "suff_stats": suff_stats,
                "nb_params": nb_params,
                "m_mat": m_mat,
                "m_init": m_init,
                "beta_vec": beta_vec,
                "pi_bar": pi_bar,
                "post": [posterior_grid],
                "timing": timing_snapshot(
                    run_start_time,
                    completed_iteration=it,
                    total_iterations=iters,
                    n_cores=n_cores,
                    wall_start=ct,
                ),
            }
            pickle.dump(res, ofile)

print(f"\nInference complete! Results saved to {rlt_path}")
print(f"Final: K={K} active states")
print(f"Success probabilities (p): {nb_params['p'][:K]}")
mean_durations = [nb_params['r_fixed'] * nb_params['p'][k] / (1 - nb_params['p'][k] + 1e-10) for k in range(K)]
print(f"Mean durations: {mean_durations}")
