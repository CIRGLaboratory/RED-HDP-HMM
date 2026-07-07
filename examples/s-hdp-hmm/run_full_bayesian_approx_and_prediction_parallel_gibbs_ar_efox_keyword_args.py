## how to run this file
## nohup python -W ignore run_full_bayesian_approx_parallel_gibbs_ar_efox.py 1 30 2 'prior' bee_seq_data ./ 40 &
## see the comments below for the meaning of these command line parameters (sys.argv)

## load packages
import argparse
import os

import numpy as np
import matplotlib.pyplot as plt
import scipy.stats as ss
import sys
import pickle
import datetime
import json

sys.path.append('../../code/')
from gibbs_approx_parallel_efox import *
from util import *

seed_vec = [111, 222, 333, 444, 555, 666, 777, 888, 999, 1000];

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
    "tran_mu0": 0.,
    "tran_sigma0": 0.1,
    "iters": 30,  ## number of iterations
    "n_cores": 2,
    ## number of cores for parallel. if not parallel, just set n_cores=1, but note that the yt_all_ls, and yt_test_ls should still be 3d array with the first dimension as 1
    "init_way": "prior",  ## initialization way: from 'prior' or from 'hmm' (parametric hmm result)
    "file_name": "bee_seq_data",  ## file name of data
    "rlt_path": "./output_new/",  ## path to save results
    "L": 40,
    'M0': 0.,
    'V0': 1.,
    'S0': 0.75,
    'affine': True,
    "c_pri": 1,
    "d_pri": 1,
    "final_pred_rep": 10,
    "dumped_model": ""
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
seed = int((int(args.seed) - 1) % 10);  ## random seed
np.random.seed(seed_vec[seed])  ## fix randomness

## set params
c_pri = args.c_pri;
d_pri = args.d_pri;
alpha0_a_pri = args.alpha0_a_pri;
alpha0_b_pri = args.alpha0_b_pri;
gamma0_a_pri = args.gamma0_a_pri;
gamma0_b_pri = args.gamma0_b_pri;

iters = args.iters;  ## number of iterations
n_cores = args.n_cores;  ## number of cores for parallel. if not parallel, just set n_cores=1, but note that the yt_all_ls, and yt_test_ls should still be 3d array with the first dimension as 1
init_way = args.init_way;  ## initialization way: from 'prior' or from 'hmm' (parametric hmm result)
file_name = args.file_name;  ## file name of data
rlt_path = args.rlt_path;  ## path to save results
os.makedirs(rlt_path, exist_ok=True)

L = args.L;  ## in general, set it to be twice the number of states is already good enough

dat = np.load('../../data/' + file_name + '.npz', allow_pickle=True);
yt_all_ls = dat[
    'yt_train'];  ## 3d numpy array: nTrials x nTime-points-per-trial x ndim. note that nTime-points-per-trial can be different for each trial, but ndim has to be the same
yt_test_ls = dat['yt_test'];
del dat

m_multi = yt_all_ls[0].shape[-1];
m_multi1 = m_multi if not args.affine else m_multi+1
S0 = np.cov((np.concatenate(yt_all_ls, axis=0)[:-1] - np.concatenate(yt_all_ls, axis=0)[1:]).T) * args.S0
# if args.affine:
#     S0_ = np.eye(m_multi1) * args.S0
#     S0_[:m_multi, :m_multi] = S0
#     S0 = S0_
prior_params = {'M0': np.zeros((m_multi, m_multi1)) + args.M0, 'V0': np.identity(m_multi1) * args.V0,
                'S0': S0,
                'n0': m_multi1 + args.n0};  ## mniw prior parameters for ar observations, can adjust it based on data
mode = 'ar';

### start gibbs
# zt_sample = [];
# hyperparam_sample = [];
loglik_test_sample = [];
# pi_mat_sample = [];
# pi_init_sample = [];
# uniq_sample = [];
# lik_params_sample = [];
# predictions_sample = []
with open(rlt_path + file_name + '_full_bayesian_approx_rlt_' + f"{str(ct).replace(' ', '_').replace(':', '_')}_" + str(seed) + '.json',
          "w") as ofile:
    json.dump(vars(args), ofile)

if init_way == 'prior':
    rho0, alpha0, alpha0_init, gamma0, init_suff_stats, L, beta_vec, pi_bar, pi_init, lik_params = init_gibbs_full_bayesian(
        alpha0_a_pri, alpha0_b_pri, gamma0_a_pri, gamma0_b_pri, c_pri, d_pri, prior_params, L, mode, args.affine);

it0 = 0
if len(args.dumped_model) != 0:
    with open(args.dumped_model, "rb") as ifile:
        loaded_model = pickle.load(ifile)
    zt = loaded_model["zt"][-1]
    alpha0, gamma0, rho0, alpha0_init = loaded_model["hyper"][-1]
    it = it0 = loaded_model["it"] + 1
    uniq = loaded_model["uniq"][-1]
    lik_params = loaded_model["lik_params"][-1]
    pi_init = loaded_model["pi_init"]
    n_mat = loaded_model["n_mat"]
    n_ft = loaded_model["n_ft"]
    K = loaded_model["K"]
    suff_stats = loaded_model["suff_stats"]
    # "kappa_vec": kappa_vec_ls,
    m_mat = loaded_model["m_mat"]
    w_vec = loaded_model["w_vec"]
    m_mat_bar = loaded_model["m_mat_bar"]
    m_init = loaded_model["m_init"]
    beta_vec = loaded_model["beta_vec"]
    pi_bar = loaded_model["pi_bar"]
    loglik_test_sample = loaded_model["loglik"]
    stick_ratio = loaded_model["stick_ratio"]

for it in range(iters):
    zt, n_mat, n_ft, K, uniq, suff_stats = sample_zw_fmp(yt_all_ls, pi_bar, pi_init, L, lik_params, mode,
                                                         init_suff_stats, n_cores, affine = args.affine);
    ## sample hdp prior parameters
    m_mat, m_init, w_vec, m_mat_bar = sample_m_w_mbar(n_mat, n_ft, beta_vec, alpha0, alpha0_init, rho0);
    beta_vec = sample_beta(m_mat_bar, m_init, gamma0);
    pi_bar, pi_init = sample_pi(n_mat, n_ft, alpha0, alpha0_init, rho0, beta_vec);

    ## sample observation likelihood parameters
    lik_params = sample_lik_params(suff_stats, mode, affine = args.affine);

    ## sample hyperparams
    concentration, alpha0_init = sample_concentration(m_mat, n_mat, alpha0, rho0, m_init, n_ft, alpha0_init,
                                                      alpha0_a_pri, alpha0_b_pri);
    gamma0 = sample_gamma(K, m_mat_bar, m_init, gamma0, gamma0_a_pri, gamma0_b_pri);
    stick_ratio = sample_stick_ratio(w_vec, m_mat, c_pri, d_pri);
    rho0, alpha0 = transform(concentration, stick_ratio);

    ## compute loglik
    if it % 10 == 0:
        loglik_test = compute_log_marginal_lik_ar_fmp(L, pi_bar, pi_init, suff_stats, yt_test_ls, n_cores, args.affine);
        loglik_test_sample.append(loglik_test);
        # pi_mat_sample.append(copy.deepcopy(pi_bar));
        # pi_init_sample.append(copy.deepcopy(pi_init));
        # uniq_sample.append(copy.deepcopy(uniq));
        #
        # zt_sample.append(copy.deepcopy(zt));
        # hyperparam_sample.append(np.array([alpha0, gamma0, rho0, alpha0_init]));
        # lik_params_sample.append(copy.deepcopy(lik_params));
    if it % 100 == 0:
        # if it % 500 == 0:
        #     predictions = {}
        #     yt_pred_base = yt_test_ls[0][:500]
        #     for n_step in [1, 10, 20]:
        #         predictions[n_step] = []
        #         for pref_len in range(100, len(yt_pred_base)-n_step):
        #             zt, n_mat, n_ft, K, uniq, suff_stats = sample_zw_fmp([yt_pred_base[:pref_len]], pi_bar, pi_init, L, lik_params,
        #                                                                  mode,
        #                                                                  init_suff_stats, n_cores=1, affine=args.affine);
        #             zs_pred, ys_pred = sample_new_obs(zt[0][-1], yt_pred_base[pref_len-1], pi_bar, lik_params['a_mat_post'], lik_params['sigma_mat_post'], n_step)
        #             predictions[n_step].append((zs_pred, ys_pred))
        #     predictions_sample.append(predictions)
        with open(
                rlt_path + file_name + '_full_bayesian_approx_rlt_' + f"{str(ct).replace(' ', '_').replace(':', '_')}_" + str(
                    seed) + '.pickle',
                "wb") as ofile:
            # res = {
            #     "zt": zt_sample,
            #     "hyper": hyperparam_sample,
            #     "uniq": uniq_sample,
            #     "lik_params": lik_params_sample,
            #     "pi_init": pi_init,
            #     "n_mat": n_mat,
            #     "n_ft": n_ft,
            #     "K": K,
            #     "suff_stats": suff_stats,
            #     # "kappa_vec": kappa_vec_ls,
            #     "m_mat": m_mat,
            #     "m_init": m_init,
            #     "beta_vec": beta_vec,
            #     "pi_bar": pi_bar,
            #     "loglik": loglik_test_sample,
            #     "pi_mat": pi_mat_sample,
            #     "it": it,
            #     "predictions": predictions_sample
            # }
            res = {
                "zt": [zt],
                "hyper": [np.array([alpha0, gamma0, rho0, alpha0_init])],
                "it": it,
                "uniq": [uniq],
                "lik_params": [lik_params],
                "pi_init": pi_init,
                "n_mat": n_mat,
                "n_ft": n_ft,
                "K": K,
                "suff_stats": suff_stats,
                # "kappa_vec": kappa_vec_ls,
                "m_mat": m_mat,
                "w_vec": w_vec,
                "m_mat_bar": m_mat_bar,
                "m_init": m_init,
                "beta_vec": beta_vec,
                "pi_bar": pi_bar,
                "loglik": loglik_test_sample,
                "pi_mat": [pi_bar],
                "stick_ratio": stick_ratio,
                # "predictions_final": predictions_final
            }
            pickle.dump(res, ofile)
## permute result

## save results
# seed = int((int(sys.argv[1])-1)%10);
# np.savez(rlt_path + file_name + '_full_bayesian_approx_rlt_' + str(seed) + '.npz', zt=zt_sample,
#          hyper=hyperparam_sample, loglik=loglik_test_sample, pi_mat=pi_mat_sample, pi_init=pi_init_sample,
#          uniq=uniq_sample, lik_params=lik_params_sample);

predictions_final = []
for i in range(args.final_pred_rep):
    predictions = {}
    yt_pred_base = yt_test_ls[0][:2000]
    for n_step in [1, 10, 100]:
        predictions[n_step] = []
        for pref_len in range(100, len(yt_pred_base) - n_step):
            zt_pred, n_mat_pred, n_ft_pred, K_pred, uniq_pred, suff_stats_pred = sample_zw_fmp([yt_pred_base[:pref_len]], pi_bar, pi_init, L,
                                                                 lik_params,
                                                                 mode,
                                                                 init_suff_stats, n_cores=1, affine=args.affine);
            zs_pred, ys_pred = sample_new_obs(zt_pred[0][-1], yt_pred_base[pref_len - 1], pi_bar, lik_params['a_mat_post'], lik_params['sigma_mat_post'],
                                              n_step)
            predictions[n_step].append((zs_pred, ys_pred))
    predictions_final.append(predictions)
with open(rlt_path + file_name + '_full_bayesian_approx_rlt_' + f"{str(ct).replace(' ', '_').replace(':', '_')}_" + str(
        seed) + '.pickle',
          "wb") as ofile:
    # res = {
    #     "zt": zt_sample,
    #     "hyper": hyperparam_sample,
    #     "uniq": uniq_sample,
    #     "lik_params": lik_params_sample,
    #     "pi_init": pi_init,
    #     "n_mat": n_mat,
    #     "n_ft": n_ft,
    #     "K": K,
    #     "suff_stats": suff_stats,
    #     # "kappa_vec": kappa_vec_ls,
    #     "m_mat": m_mat,
    #     "m_init": m_init,
    #     "beta_vec": beta_vec,
    #     "pi_bar": pi_bar,
    #     "loglik": loglik_test_sample,
    #     "it": iters,
    #     "pi_mat": pi_mat_sample,
    #     # "predictions": predictions_sample,
    #     "predictions_final": predictions_final
    # }
    res = {
        "zt": [zt],
        "hyper": [np.array([alpha0, gamma0, rho0, alpha0_init])],
        "it": it,
        "uniq": [uniq],
        "lik_params": [lik_params],
        "pi_init": pi_init,
        "n_mat": n_mat,
        "n_ft": n_ft,
        "K": K,
        "suff_stats": suff_stats,
        # "kappa_vec": kappa_vec_ls,
        "m_mat": m_mat,
        "w_vec": w_vec,
        "m_mat_bar": m_mat_bar,
        "m_init": m_init,
        "beta_vec": beta_vec,
        "pi_bar": pi_bar,
        "loglik": loglik_test_sample,
        "pi_mat": [pi_bar],
        "stick_ratio": stick_ratio,
        "predictions_final": predictions_final
    }
    pickle.dump(res, ofile)
