## how to run this file
## nohup python -W ignore run_full_bayesian_approx_parallel_gibbs_ar.py 1 30 2 'prior' bee_seq_data ./ 40 &
## see the comments below for the meaning of these command line parameters (sys.argv)

## load packages
import argparse
import os

import numpy as np
import matplotlib.pyplot as plt
import scipy.stats as ss
import sys
import pickle

from icecream import ic

sys.path.append('../../code/')
from gibbs_approx_parallel_recurrent import *
from util import *
import json
import datetime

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
    "tran_sigma0": 0.00001,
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

seed_vec = [111, 222, 333, 444, 555, 666, 777, 888, 999, 1000];

seed = int((int(args.seed) - 1) % 10);  ## random seed
np.random.seed(seed_vec[seed])  ## fix randomness

## set params
p = args.p;
v0_range = [0.01, 0.99];
v1_range = [0.01, 2];  ## [0.001, 10] if p=2
alpha0_a_pri = args.alpha0_a_pri;
alpha0_b_pri = args.alpha0_b_pri;
gamma0_a_pri = args.gamma0_a_pri;
gamma0_b_pri = args.gamma0_b_pri;
v0_num_grid = args.v0_num_grid;
v1_num_grid = args.v1_num_grid;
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
D = yt_all_ls[0].shape[-1] if len(yt_all_ls[0].shape) > 1 else 1
if args.affine:
    D += 1
tran_mu0 = np.zeros((D, 1)) + args.tran_mu0
tran_sigma0 = args.tran_sigma0 if len(yt_all_ls[0].shape) <= 1 else np.eye(D) * args.tran_sigma0
if isinstance(tran_sigma0, float):
    tran_sigma0 = np.ones((1, 1)) * tran_sigma0
if len(tran_sigma0.shape) < 2:
    tran_sigma0 = tran_sigma0.reshape((1, 1))
if len(tran_mu0.shape) < 2:
    tran_mu0 = tran_mu0.reshape((1, 1))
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
# wt_sample = [];
# kappa_vec_sample = [];
# hyperparam_sample = [];
# post_sample = [];
loglik_test_sample = [];
# pi_mat_sample = [];
# pi_init_sample = [];
# uniq_sample = [];
# lik_params_sample = [];
# predictions_sample = [];
with open(rlt_path + file_name + '_full_bayesian_approx_rlt_' + f"{str(ct).replace(' ', '_').replace(':', '_')}_" + str(seed) + '.json',
          "w") as ofile:
    json.dump(vars(args), ofile)

if init_way == 'prior':
    param_dic = init_gibbs_full_bayesian(p=p, v0_range=v0_range, v1_range=v1_range, alpha0_a_pri=alpha0_a_pri,
                                         alpha0_b_pri=alpha0_b_pri, gamma0_a_pri=gamma0_a_pri,
                                         gamma0_b_pri=gamma0_b_pri,
                                         prior_params=prior_params, L=L, mode=mode, tran_mu0=tran_mu0,
                                         tran_sigma0=tran_sigma0, yt_ls=yt_all_ls, affine=args.affine);
    rho0, rho1, alpha0, alpha0_init, gamma0, init_suff_stats, L, beta_vec, kappa_vec_ls, pi_bar, pi_init, lik_params, R, etat_ls = \
        param_dic["rho0"], param_dic["rho1"], param_dic["alpha0"], param_dic["alpha0_init"], param_dic["gamma0"], \
            param_dic[
                "init_suff_stats"], param_dic["L"], param_dic["beta_vec"], param_dic["kappa_vec_ls"], param_dic[
            "pi_bar"], \
            param_dic["pi_init"], param_dic["lik_params"], param_dic["R"], param_dic["etat_ls"]
it0 = 0
if len(args.dumped_model) != 0:
    with open(args.dumped_model, "rb") as ifile:
        loaded_model = pickle.load(ifile)
    zt = loaded_model["zt"][-1]
    wt = loaded_model["wt"][-1]
    kappa_vec_ls = loaded_model["kappa"][-1]
    alpha0, gamma0, rho0,rho1, alpha0_init = loaded_model["hyper"][-1]
    it = it0 = loaded_model["it"] + 1
    uniq = loaded_model["uniq"][-1]
    lik_params = loaded_model["lik_params"][-1]
    pi_init = loaded_model["pi_init"]
    n_mat = loaded_model["n_mat"]
    num_1_vec = loaded_model["num_1_vec"]
    num_0_vec = loaded_model["num_0_vec"]
    n_ft = loaded_model["n_ft"]
    K = loaded_model["K"]
    suff_stats = loaded_model["suff_stats"]
    R = loaded_model["R"]
    etat_ls = loaded_model["etat"]
    # "kappa_vec": kappa_vec_ls,
    m_mat = loaded_model["m_mat"]
    m_init = loaded_model["m_init"]
    beta_vec = loaded_model["beta_vec"]
    pi_bar = loaded_model["pi_bar"]
    loglik_test_sample = loaded_model["loglik"]
    posterior_grid = loaded_model["post"][-1]
    pi_all_ls = loaded_model["pi_mat"][-1]
for it in range(it0, iters):
    zt, wt, n_mat, num_1_vec, num_0_vec, n_ft, K, uniq, suff_stats = sample_zw_fmp(yt_all_ls, pi_bar, kappa_vec_ls,
                                                                                   pi_init, L, lik_params, mode,
                                                                                   init_suff_stats, n_cores, affine=args.affine);
    vt_ls = get_vt_fmp(R, yt_all_ls, n_cores)
    R = sample_recursion_parameters(zt, yt_all_ls, wt, etat_ls, tran_mu0, tran_sigma0, L)
    assert R.shape[0] == etat_ls[0].shape[1], (R.shape, etat_ls[0].shape)
    vt_ls = get_vt_fmp(R, yt_all_ls, n_cores)
    etat_ls = sample_pg_variables(vt_ls)
    ## sample hdp prior parameters
    kappa_vec_ls = sample_kappa_fmp(num_1_vec, num_0_vec, rho0, rho1, L, vt_ls, n_cores);
    m_mat, m_init = sample_m(n_mat, n_ft, beta_vec, alpha0, alpha0_init);
    beta_vec = sample_beta(m_mat, m_init, gamma0);
    pi_bar, pi_init = sample_pi(n_mat, n_ft, alpha0, alpha0_init, beta_vec);

    ## sample observation likelihood parameters
    lik_params = sample_lik_params(suff_stats, mode, args.affine);

    ## sample hyperparams
    alpha0, alpha0_init = sample_alpha(m_mat, n_mat, alpha0, m_init, n_ft, alpha0_init, alpha0_a_pri, alpha0_b_pri);
    gamma0 = sample_gamma(K, m_mat, m_init, gamma0, gamma0_a_pri, gamma0_b_pri);
    rho0, rho1, posterior_grid = sample_rho(v0_range, v1_range, v0_num_grid, v1_num_grid, num_1_vec, num_0_vec, p);

    ## compute loglik
    if it % 10 == 0:
        vt_test_ls = get_vt_fmp(R, yt_test_ls, n_cores)
        kappa_vec_test_ls = [kappa_vec_ls[0]] + [np.exp(vt[:-1] - np.log(1 + np.exp(vt[:-1]))) for vt in vt_test_ls]
        pi_all_ls = [(np.diag(kappa_vec) + np.matmul(np.diag(1 - kappa_vec), pi_bar)) for kappa_vec in kappa_vec_test_ls]
        loglik_test = compute_log_marginal_lik_ar_recurrent_fmp(L, pi_all_ls, pi_init, suff_stats, yt_test_ls, n_cores, args.affine);
        loglik_test_sample.append(loglik_test);
        # post_sample.append(posterior_grid);
        # pi_mat_sample.append(copy.deepcopy(pi_all));
        # pi_init_sample.append(copy.deepcopy(pi_init));
        # n_mat_samples.append(copy.deepcopy(n_mat))
        # num_1_vec_samples.append(copy.deepcopy(num_1_vec))
        # num_0_vec_samples.append(copy.deepcopy(num_0_vec))
        # n_ft_samples.append(copy.deepcopy(n_ft))
        # K_samples.append(copy.deepcopy(K))
        # suff_stats_samples.append(copy.deepcopy(suff_stats))
        # R_samples.append(copy.deepcopy(R))
        # etat_samples.append(copy.deepcopy(etat_ls))
        # kappa_vec_samples.append(copy.deepcopy(kappa_vec_ls))
        # m_mat_samples.append(copy.deepcopy(m_mat))
        # m_init_samples.append(copy.deepcopy(m_init))
        # beta_vec_samples.append(copy.deepcopy(beta_vec))
        # pi_bar_samples.append(copy.deepcopy(pi_bar))
        # uniq_sample.append(copy.deepcopy(uniq));
        # zt_sample.append(copy.deepcopy(zt));
        # wt_sample.append(copy.deepcopy(wt));
        # kappa_vec_sample.append(kappa_vec_ls.copy());
        # hyperparam_sample.append(np.array([alpha0, gamma0, rho0, rho1, alpha0_init]));
        # lik_params_sample.append(copy.deepcopy(lik_params));
    if it % 100 == 0:
        # if it % 500 == 0:
        #     predictions = {}
        #     yt_pred_base = yt_test_ls[0][:500]
        #     vt_pred_ls = get_vt([yt_pred_base], R)
        #     kappa_pred_ls = [np.zeros((yt_pred_base.shape[0], kappa_vec_ls[0].shape[-1]))]
        #     kappa_pred_ls[0][0] = kappa_vec_ls[0][0]
        #     vt = vt_pred_ls[0]
        #     ic(vt)
        #     ic(kappa_pred_ls)
        #     kappa_pred_ls[0][1:] = np.exp(vt[:-1] - np.log(1 + np.exp(vt[:-1])))
        #     for n_step in [1, 10, 20]:
        #         predictions[n_step] = []
        #         for pref_len in range(100, len(yt_pred_base)-n_step):
        #
        #             zt, wt, n_mat, num_1_vec, num_0_vec, n_ft, K, uniq, suff_stats = sample_zw_fmp([yt_pred_base[:pref_len]], pi_bar, [kappa_pred_ls[0][:pref_len]],
        #                                                                                pi_init, L, lik_params, mode,
        #                                                                                init_suff_stats, n_cores=1, affine=args.affine);
        #             zs_pred, ys_pred, ws_pred = sample_new_obs(zt[0][-1], yt_pred_base[pref_len-1], pi_bar, R, lik_params['a_mat_post'], lik_params['sigma_mat_post'], n_step)
        #             predictions[n_step].append((zs_pred, ys_pred))
        #     predictions_sample.append(predictions)
        with open(
                rlt_path + file_name + '_full_bayesian_approx_rlt_' + f"{str(ct).replace(' ', '_').replace(':', '_')}_" + str(
                        seed) + f"_{args.tran_sigma0}" + '.pickle',
                "wb") as ofile:
            res = {
                # "zt": zt_sample,
                # "wt": wt_sample,
                # "kappa": kappa_vec_sample,
                # "hyper": hyperparam_sample,
                "zt": [zt],
                "wt": [wt],
                "kappa": [kappa_vec_ls],
                "hyper": [np.array([alpha0, gamma0, rho0, rho1, alpha0_init])],
                "it": it,
                # "uniq": uniq_sample,
                # "lik_params": lik_params_sample,
                "uniq": [uniq],
                "lik_params": [lik_params],
                "pi_init": pi_init,
                "n_mat": n_mat,
                "num_1_vec": num_1_vec,
                "num_0_vec": num_0_vec,
                "n_ft": n_ft,
                "K": K,
                "suff_stats": suff_stats,
                "R": R,
                "etat": etat_ls,
                # "kappa_vec": kappa_vec_ls,
                "m_mat": m_mat,
                "m_init": m_init,
                "beta_vec": beta_vec,
                "pi_bar": pi_bar,
                "loglik": loglik_test_sample,
                "post": [posterior_grid],
                "pi_mat": [pi_all_ls],
                # "predictions": predictions_sample
            }
            pickle.dump(res, ofile)

## permute result

## save results
# seed = int((int(sys.argv[1])-1)%10);
predictions_final = []
for i in range(args.final_pred_rep):
    predictions = {}
    yt_pred_base = yt_test_ls[0][:2000]
    vt_pred_ls = get_vt_fmp(R, [yt_pred_base], n_cores)
    kappa_pred_ls = [np.zeros((yt_pred_base.shape[0], kappa_vec_ls[0].shape[-1]))]
    kappa_pred_ls[0][0] = kappa_vec_ls[0][0]
    vt = vt_pred_ls[0]
    kappa_pred_ls[0][1:] = np.exp(vt[:-1] - np.log(1 + np.exp(vt[:-1])))
    for n_step in [1, 10, 100]:
        predictions[n_step] = []
        for pref_len in range(100, len(yt_pred_base) - n_step):
            zt_pred, wt_pred, n_mat_pred, num_1_vec_pred, num_0_vec_pred, n_ft_pred, K_pred, uniq_pred, suff_stats_pred = sample_zw_fmp([yt_pred_base[:pref_len]],
                                                                                           pi_bar, [kappa_pred_ls[0][
                                                                                                    :pref_len]],
                                                                                           pi_init, L, lik_params, mode,
                                                                                           init_suff_stats, n_cores=1,
                                                                                           affine=args.affine);
            zs_pred, ys_pred, ws_pred = sample_new_obs(zt_pred[0][-1], yt_pred_base[pref_len - 1], pi_bar, R,
                                                       lik_params['a_mat_post'], lik_params['sigma_mat_post'], n_step)
            predictions[n_step].append((zs_pred, ys_pred))
    predictions_final.append(predictions)
with open(rlt_path + file_name + '_full_bayesian_approx_rlt_' + f"{str(ct).replace(' ', '_').replace(':', '_')}_" + str(seed) + f"_{args.tran_sigma0}" + '.pickle',
          "wb") as ofile:
    res = {
        # "zt": zt_sample,
        # "wt": wt_sample,
        # "kappa": kappa_vec_sample,
        # "hyper": hyperparam_sample,
        "zt": [zt],
        "wt": [wt],
        "kappa": [kappa_vec_ls],
        "hyper": [np.array([alpha0, gamma0, rho0, rho1, alpha0_init])],
        "it": it,
        # "uniq": uniq_sample,
        # "lik_params": lik_params_sample,
        "uniq": [uniq],
        "lik_params": [lik_params],
        "pi_init": pi_init,
        "n_mat": n_mat,
        "num_1_vec": num_1_vec,
        "num_0_vec": num_0_vec,
        "n_ft": n_ft,
        "K": K,
        "suff_stats": suff_stats,
        "R": R,
        "etat": etat_ls,
        # "kappa_vec": kappa_vec_ls,
        "m_mat": m_mat,
        "m_init": m_init,
        "beta_vec": beta_vec,
        "pi_bar": pi_bar,
        "loglik": loglik_test_sample,
        "post": [posterior_grid],
        "pi_mat": [pi_all_ls],
        "predictions_final": predictions_final
    }
    pickle.dump(res, ofile)
