## This file is the code for weak-limit sampler with Poisson or AR observation for DS-HDP-HMM

import copy
from functools import partial

import numpy as np
import scipy.special as ssp
import scipy.stats as ss
from icecream import ic
from numpy.random import normal, dirichlet, beta, gamma, multinomial, binomial, uniform, \
    negative_binomial, geometric
# from multiprocessing import Pool
from pathos.multiprocessing import ProcessingPool as Pool
from polyagamma import random_polyagamma
from scipy.special import logsumexp

from util import sigmoid, sample_multivariate_normal, invert

eps = 1e-6;


def transform_var_poly(v0, v1, p):
    if p == 'inf':  # exponential decay
        rho0 = -v0 * np.log(v1);
    else:
        rho0 = v0 / (np.power(v1, p));
    rho1 = (1 - v0) * rho0 / v0;

    return rho0, rho1


def sample_aux_rho(pi, L, z, d):
    valid_indices = np.ones(len(z), dtype=bool)
    valid_indices[1:] = d[:-1] == 1
    z_ = z[valid_indices]
    res = np.zeros((len(z_), L))
    pi = np.minimum(pi, 0.999)
    pi = np.maximum(pi, 0.001)
    for i, el in enumerate(z_):
        try:
            res[i, el] = geometric(1 - pi[el, el])
        except ValueError as e:
            print(pi[el, el])
            raise e
    return res


def init_suff_stats_func(prior_params, L, mode):
    if mode == 'poisson':
        suff_stats = {'ysum': [], 'ycnt': []};
        if 'lam_b_pri' not in prior_params.keys():
            prior_params['lam_b_pri'] = gamma(prior_params['lam_b_hyper_pri_shape'],
                                              1 / (prior_params['lam_b_hyper_pri_rate']), size=prior_params['m_multi']);

        suff_stats['ysum'] = np.tile(prior_params['lam_a_pri'], [L, prior_params['m_multi']]);
        suff_stats['ycnt'] = np.tile(prior_params['lam_b_pri'], [L, 1]);

    if mode == 'ar':
        suff_stats = {'s_ybar_ybar_inv': [], 's_y_y_plus_s0': [], 's_y_ybar': [], 's_y_cond_ybar_plus_s0': [],
                      'dff': [], 'V0_inv': []};
        V0_inv = invert(prior_params['V0']);
        suff_stats['s_ybar_ybar_inv'] = np.tile(prior_params['V0'], [L, 1, 1]);
        suff_stats['s_y_y_plus_s0'] = np.tile(
            prior_params['S0'] + np.matmul(np.matmul(prior_params['M0'], V0_inv), prior_params['M0'].T), [L, 1, 1]);
        suff_stats['s_y_ybar'] = np.tile(np.matmul(prior_params['M0'], V0_inv), [L, 1, 1]);
        suff_stats['s_y_cond_ybar_plus_s0'] = np.tile(prior_params['S0'], [L, 1, 1]);
        suff_stats['dff'] = np.tile(prior_params['n0'], L);
        suff_stats['V0_inv'] = V0_inv;

    return suff_stats


def update_suff_stats_base(yt, zt, L, suff_stats_base, mode, affine):
    m_multi = yt.shape[1];
    m_multi1 = m_multi if not affine else m_multi + 1
    if mode == 'poisson':
        if not bool(suff_stats_base):
            suff_stats_base = {'ysum': np.zeros((L, m_multi)), 'ycnt': np.zeros(L)};
        for ii in range(L):
            ind = np.where(zt == ii)[0];
            if len(ind) > 0:
                suff_stats_base['ysum'][ii] += yt[ind].sum(axis=0);
                suff_stats_base['ycnt'][ii] += len(ind);

    if mode == 'ar':
        if not bool(suff_stats_base):
            suff_stats_base = {'ybar_ybar': np.zeros((L, m_multi1, m_multi1)), 'y_y': np.zeros((L, m_multi, m_multi)),
                               'y_ybar': np.zeros((L, m_multi, m_multi1)), 'ycnt': np.zeros(L)};
        for ii in range(L):
            ind = np.where(zt[1:] == ii)[0];
            if len(ind) > 0:
                yt_bar_ele = yt[ind];
                if affine:
                    yt_bar_ele = np.concatenate([yt_bar_ele, np.ones((yt_bar_ele.shape[0], 1))], axis=1)
                yt_ele = yt[ind + 1];
                ybar_ybar = np.matmul(yt_bar_ele.T, yt_bar_ele);
                y_y = np.matmul(yt_ele.T, yt_ele);
                y_ybar = np.matmul(yt_ele.T, yt_bar_ele);

                suff_stats_base['ybar_ybar'][ii] += ybar_ybar;
                suff_stats_base['y_y'][ii] += y_y;
                suff_stats_base['y_ybar'][ii] += y_ybar;
                suff_stats_base['ycnt'][ii] += len(ind);
    return suff_stats_base


def sample_lik_params(suff_stats, mode, affine):
    if mode == 'poisson':
        lam_post = gamma(suff_stats['ysum'], 1 / suff_stats['ycnt']);
        lik_params = {'lam_post': lam_post};
    if mode == 'ar':
        L = suff_stats['dff'].shape[0];
        sigma_mat_post = np.array(
            [ss.invwishart.rvs(df=suff_stats['dff'][ik], scale=suff_stats['s_y_cond_ybar_plus_s0'][ik]) for ik in
             range(L)]);  # L-d-d mat
        m_multi = sigma_mat_post.shape[-1];
        m_multi1 = m_multi if not affine else m_multi + 1
        a_mat_post = np.zeros((L, m_multi, m_multi1));
        mun = np.matmul(suff_stats['s_y_ybar'], suff_stats['s_ybar_ybar_inv']).reshape(L, -1, order="F");  # L-d-d mat
        for ik in range(L):
            covn = np.kron(suff_stats['s_ybar_ybar_inv'][ik], sigma_mat_post[ik]);
            covn = ((covn + covn.T) / 2) + (np.identity(m_multi * m_multi1) * 1e-8);
            sample = np.matmul(np.linalg.cholesky(covn), np.random.randn(m_multi * m_multi1)) + mun[ik];
            a_mat_post[ik] = sample.reshape(m_multi, m_multi1, order="F");  ## sample dxd length vector
        lik_params = {'a_mat_post': a_mat_post, 'sigma_mat_post': sigma_mat_post};

    return lik_params


def compute_lik(yt, lik_params, mode, affine):
    if mode == 'poisson':
        lik_mat = np.sum(ss.poisson.logpmf(yt, np.expand_dims(lik_params['lam_post'], axis=1)), axis=-1);
        lik_mat = np.exp(lik_mat).T;  # T-L mat
    if mode == 'ar':
        yt_prev = yt[:-1]
        if affine:
            yt_prev = np.concatenate((yt_prev, np.ones((yt_prev.shape[0], 1))), axis=1)
        mun = np.matmul(lik_params['a_mat_post'], yt_prev.T);  # L-d-(T-1) mat
        mun = np.transpose(mun, [0, 2, 1]);  # L-(T-1)-d mat
        L = mun.shape[0];
        T = mun.shape[1] + 1;
        lik_mat = np.zeros((T, L));
        for ik in range(L):
            for it in range(T - 1):
                lik_mat[it + 1, ik] = ss.multivariate_normal.pdf(yt[it + 1], mean=mun[ik, it],
                                                                 cov=lik_params['sigma_mat_post'][ik]);
    return lik_mat


def init_suff_stats_base(L, mode, yt_ls, affine):
    # start = time.time();
    # print(start);
    suff_stats_base = {};
    for yt in yt_ls:
        suff_stats_base = update_suff_stats_base(yt[:, :-1], yt[:, -1], L, suff_stats_base, mode, affine=affine);
    # print(time.time()-start);
    return suff_stats_base


def update_suff_stats(init_suff_stats, suff_stats_base, mode, L):
    if mode == 'poisson':
        suff_stats = copy.deepcopy(init_suff_stats);
        suff_stats['ysum'] += suff_stats_base['ysum'];
        suff_stats['ycnt'] = (suff_stats['ycnt'].T + suff_stats_base['ycnt']).T;
    if mode == 'ar':
        suff_stats = copy.deepcopy(init_suff_stats);
        for ii in range(L):
            suff_stats['s_ybar_ybar_inv'][ii] = invert(
                suff_stats_base['ybar_ybar'][ii] + init_suff_stats['V0_inv']);
            suff_stats['s_y_y_plus_s0'][ii] += suff_stats_base['y_y'][ii];
            suff_stats['s_y_ybar'][ii] += suff_stats_base['y_ybar'][ii];
            suff_stats['s_y_cond_ybar_plus_s0'][ii] = suff_stats['s_y_y_plus_s0'][ii] - np.matmul(
                np.matmul(suff_stats['s_y_ybar'][ii], suff_stats['s_ybar_ybar_inv'][ii]), suff_stats['s_y_ybar'][ii].T);
            suff_stats['dff'][ii] += suff_stats_base['ycnt'][ii];
    return suff_stats


def init_gibbs_from_input_fmp(p, v0_range, v1_range, alpha0_a_pri, alpha0_b_pri, gamma0_a_pri, gamma0_b_pri,
                              prior_params, L, yt_all_ls, zt_input_all_ls, pi_bar, pi_init, mode, n_cores,
                              neg_bin_params, affine):
    alpha0 = gamma(alpha0_a_pri, 1 / alpha0_b_pri);
    gamma0 = gamma(gamma0_a_pri, 1 / gamma0_b_pri);
    alpha0_init = gamma(alpha0_a_pri, 1 / alpha0_b_pri);

    prob_vec = np.ones(L) * (gamma0 / L);
    prob_vec[prob_vec < 0.01] = 0.01;
    beta_vec = dirichlet(prob_vec, size=1)[0];

    v0 = uniform(0, 1, size=1);
    v1 = uniform(0, v1_range[1], size=1);
    rho0, rho1 = transform_var_poly(v0, v1, p);

    kappa_vec_ls = [np.clip(np.stack([beta(rho0, rho1, size=L) for t in range(len(yt))], axis=0), 0, 0.8) for yt in
                    yt_all_ls];
    if pi_bar is None:  ## otherwise initialize from input
        prob_vec = alpha0 * beta_vec;
        prob_vec[prob_vec < 0.01] = 0.01;
        pi_bar = dirichlet(prob_vec, size=L);

    if pi_init is None:
        prob_vec = alpha0_init * beta_vec;
        prob_vec[prob_vec < 0.01] = 0.01;
        pi_init = dirichlet(prob_vec, size=1)[0];

    ## initialization for the parameters
    init_suff_stats = init_suff_stats_func(prior_params, L, mode);
    chunks = np.array_split(np.vstack((yt_all_ls.T, zt_input_all_ls.T)).T, n_cores);
    # chunks = [(np.vstack((yt_all_ls.T,zt_input_all_ls.T)).T)[i::n_cores] for i in range(n_cores)];
    func = partial(init_suff_stats_base, L, mode, affine);
    with Pool(processes=n_cores) as pool:
        results = pool.map(func, chunks);
    # pool.close();
    # pool.join();

    suff_stats_base = copy.deepcopy(results[0]);
    ll = len(results);
    for it in range(ll):
        for key in suff_stats_base.keys():
            suff_stats_base[key] += results[it][key];
            ## update suff stats
    suff_stats = update_suff_stats(init_suff_stats, suff_stats_base, mode, L);
    lik_params = sample_lik_params(suff_stats, mode, affine);
    etat_ls = [random_polyagamma(z=1, size=L * len(yt)).reshape((len(yt), L)) for yt in yt_all_ls]
    # for etat in etat_ls:
    #
    neg_bin_params = init_recursion_parameters(yt_ls=yt_all_ls, mu0=tran_mu0, Sigma0=tran_sigma0, L=L)
    res = {
        "rho0": rho0,
        "rho1": rho1,
        "alpha0": alpha0,
        "alpha0_init": alpha0_init,
        "gamma0": gamma0,
        "init_suff_stats": init_suff_stats,
        "L": L,
        "beta_vec": beta_vec,
        "kappa_vec_ls": kappa_vec_ls,
        "pi_bar": pi_bar,
        "pi_init": pi_init,
        "lik_params": lik_params,
        "etat_ls": etat_ls,
        "neg_bin_params": neg_bin_params
    }
    return res


def init_gibbs_full_bayesian(p, v0_range, v1_range, alpha0_a_pri, alpha0_b_pri, gamma0_a_pri, gamma0_b_pri,
                             prior_params, L, mode, neg_bin_params, yt_ls, affine):
    alpha0 = gamma(alpha0_a_pri, 1 / alpha0_b_pri);
    gamma0 = gamma(gamma0_a_pri, 1 / gamma0_b_pri);
    alpha0_init = gamma(alpha0_a_pri, 1 / alpha0_b_pri);

    prob_vec = np.ones(L) * (gamma0 / L);
    prob_vec[prob_vec < 0.01] = 0.01;
    beta_vec = dirichlet(prob_vec, size=1)[0];

    v0 = uniform(0, 1, size=1);
    v1 = uniform(0, v1_range[1], size=1);
    rho0, rho1 = transform_var_poly(v0, v1, p);
    kappa_vec_ls = [np.clip(np.stack([beta(rho0, rho1, size=L) for t in range(len(yt))], axis=0), 0, 0.8) for yt in
                    yt_ls];
    prob_vec = alpha0 * beta_vec;
    prob_vec[prob_vec < 0.01] = 0.01;
    pi_bar = dirichlet(prob_vec, size=L);
    prob_vec = alpha0_init * beta_vec;
    prob_vec[prob_vec < 0.01] = 0.01;
    pi_init = dirichlet(prob_vec, size=1)[0];

    ## initialization for the parameters
    init_suff_stats = init_suff_stats_func(prior_params, L, mode);
    lik_params = sample_lik_params(init_suff_stats, mode, affine);
    psit_ls = [normal(size=L * (len(yt)), scale=0.00001).reshape((len(yt), L)) for yt in yt_ls]
    omegat_ls = [random_polyagamma(z=1, size=L * (len(yt))).reshape((len(yt), L)) for yt in yt_ls]
    neg_bin_params = init_neg_bin_parameters(neg_bin_params=neg_bin_params, L=L)
    res = {
        "rho0": rho0,
        "rho1": rho1,
        "alpha0": alpha0,
        "alpha0_init": alpha0_init,
        "gamma0": gamma0,
        "init_suff_stats": init_suff_stats,
        "L": L,
        "beta_vec": beta_vec,
        "kappa_vec_ls": kappa_vec_ls,
        "pi_bar": pi_bar,
        "pi_init": pi_init,
        "lik_params": lik_params,
        "psit_ls": psit_ls,
        "omegat_ls": omegat_ls,
        "neg_bin_params": neg_bin_params,

    }
    return res


def count_dt(zt, dt, L, num_1_vec, num_0_vec):
    ## count wt
    for j in range(L):
        ind_lists = np.where((dt[:-1] == 1) & (zt[1:] == j))[0];
        if len(ind_lists) > 0:
            num_1 = dt[ind_lists + 1].sum();
            num_0 = len(ind_lists);
            num_1_vec[j] += num_1;
            num_0_vec[j] += num_0;

    return num_1_vec, num_0_vec


def sample_zd(pi_bar, pi_init, L, D_max, lik_params, neg_bin_params, mode, affine, yt_ls_psi_vec_ls):
    yt_ls, psi_vec_ls = yt_ls_psi_vec_ls
    # TODO: Posprawdzac indeksy, bo może być off by one
    # start = time.time();
    # print(start);

    ## shared variables
    n_mat = np.zeros((L, L));
    suff_stats_base = {};
    n_ft = np.zeros(L);
    num_1_vec = np.zeros(L);
    num_0_vec = np.zeros(L);
    uniq = np.array([]);
    zt_all = [];
    dt_all = [];
    for yt, psi_vec in zip(yt_ls, psi_vec_ls):
        T = len(yt)
        # pi_all = np.stack(
        #     [(np.diag(kappa_vec[t]) + np.matmul(np.diag(1 - kappa_vec[t]), pi_bar)) for t in range(kappa_vec.shape[0])])

        if mode == 'ar':
            ft = 1;
            iterator = range(2, T);  ## fix zt[1]=0; because zt[0] doesn't count
        else:
            ft = 0;
            iterator = range(1, T);  ## fix zt[0]=0;

        ## compute likelihood
        lik_mat = compute_lik(yt, lik_params, mode, affine=affine);
        # print(lik_mat);

        ## compute forward recaler
        # c_vec = np.ones(T);
        durations = np.repeat(np.arange(D_max)[np.newaxis, :], L, axis=0)
        p_vec = sigmoid(psi_vec)
        r_vec = neg_bin_params["r"]
        dur_logpmf = ss.nbinom.logpmf(durations, n=np.repeat(r_vec.reshape((-1, 1)), D_max, axis=1),
                                      p=np.repeat((1 - p_vec[ft]).reshape((-1, 1)), D_max, axis=1))
        assert dur_logpmf.shape == (L, D_max)
        pi = np.zeros((T, L, L, D_max))
        pi[ft] = pi[ft] + np.exp(np.log(pi_init)[np.newaxis, :, np.newaxis] + dur_logpmf[np.newaxis, np.newaxis])
        # a_mat = np.exp(pi[0, 0] + np.log(lik_mat[ft])[:, np.newaxis])
        # assert a_mat.shape == (L, D_max)
        # c_vec[ft] = np.sum(a_mat);
        # a_mat = np.exp(np.log(a_mat) - np.log(c_vec[ft]));
        for t in iterator:
            dur_logpmf = ss.nbinom.logpmf(durations, n=np.repeat(r_vec.reshape((-1, 1)), D_max, axis=1),
                                          p=np.repeat((1 - p_vec[t]).reshape((-1, 1)), D_max, axis=1))
            assert dur_logpmf.shape == (L, D_max)
            # a_mat1 = np.zeros_like(a_mat)
            # a_mat1[:, :-1] = a_mat[:, 1:]
            pi[t] = pi[t] + np.exp(
                dur_logpmf[np.newaxis] + np.log(pi_bar)[:, :, np.newaxis])
            # a_mat1 += np.sum(np.exp(np.log(a_mat[:, 0])[np.newaxis, :, np.newaxis] + np.log(pi[t])), axis=0)
            # a_mat = np.exp(np.log(a_mat1) + np.log(lik_mat[t])[:, np.newaxis]);  # TODO: logsumexp
            # if np.all(a_mat == 0):
            #     a_mat += 1.e-15
            # c_vec[t] = np.sum(a_mat);
            # a_mat = np.exp(np.log(a_mat) - np.log(c_vec[t]));

        ## compute backward messages
        message_mat = np.zeros((T, L, D_max));
        message_mat[T - 1, :, :] = 1  ##m_T+1,T
        for it in range(T - 2, -1, -1):
            message_mat[it, :, 1:] = message_mat[it + 1, :, :-1];
            message_mat[it, :, 0] += np.sum(
                np.exp(np.log(message_mat[it + 1, np.newaxis, :, :]) + np.log(pi[it + 1])),
                axis=(1, 2));
            message_mat[it] = np.exp(np.log(message_mat[it]) + np.log(lik_mat[it + 1])[:, np.newaxis])
            # message_mat[it] = np.exp(np.log(message_mat[it]) - np.log(c_vec[it + 1]));
            #

        ## compute forward pass
        zt = np.zeros(T, dtype='int');
        dt = np.ones_like(zt)

        ## sample the first time point:
        post_cases = np.exp(np.log(message_mat[ft]) + np.log(lik_mat[ft])[:, np.newaxis] + np.log(pi_init)[:,
                                                                                           np.newaxis]);
        post_cases = np.exp(np.log(post_cases) - np.log(post_cases.sum()));
        try:
            # Flatten the probability array
            flat_post_cases = post_cases.flatten()
            # flat_post_cases /= flat_post_cases.sum()
            # Sample a flat index based on the probabilities
            flat_index = np.random.choice(len(flat_post_cases), p=flat_post_cases)
            zt[ft], dt[ft] = np.unravel_index(flat_index, post_cases.shape)
            dt[ft] += 1
        except:
            flat_post_cases = post_cases.flatten()
            # flat_post_cases /= flat_post_cases.sum()

            # Sample a flat index based on the probabilities
            flat_index = np.random.choice(len(flat_post_cases), p=np.ones_like(flat_post_cases) / len(flat_post_cases))
            zt[ft], dt[ft] = np.unravel_index(flat_index, post_cases.shape)
            dt[ft] += 1
        for t in iterator:
            j = zt[t - 1];
            dj = dt[t - 1]
            if dj > 1:
                zt[t] = j
                dt[t] = dj - 1
                continue
            prob_mat = np.exp(np.log(message_mat[t]) + np.log(lik_mat[t])[:, np.newaxis]);

            post_cases = np.sum(np.exp(
                np.log(message_mat[t, np.newaxis]) + np.log(lik_mat[t])[np.newaxis:, np.newaxis] + np.log(pi[t])),
                axis=0);
            post_cases = np.exp(np.log(post_cases) - np.log(post_cases.sum()));
            try:
                # Flatten the probability array
                flat_post_cases = post_cases.flatten()
                # flat_post_cases /= flat_post_cases.sum()

                # Sample a flat index based on the probabilities
                flat_index = np.random.choice(len(flat_post_cases), p=flat_post_cases)
                zt[t], dt[t] = np.unravel_index(flat_index, post_cases.shape)
                dt[t] += 1
            except:
                flat_post_cases = post_cases.flatten()
                # flat_post_cases /= flat_post_cases.sum()

                # Sample a flat index based on the probabilities
                flat_index = np.random.choice(len(flat_post_cases),
                                              p=np.ones_like(flat_post_cases) / len(flat_post_cases))
                zt[t], dt[t] = np.unravel_index(flat_index, post_cases.shape)
                dt[t] += 1
            n_mat[j, zt[t]] += 1;

        ## record zt and wt
        zt_all.append(zt);
        dt_all.append(dt);
        ## update sufficient stats for likelihood
        suff_stats_base = update_suff_stats_base(yt, zt, L, suff_stats_base, mode, affine=affine);
        ## record state of ft
        n_ft[zt[ft]] += 1;
        ## count wt
        if mode == 'ar':
            uniq = np.union1d(np.unique(zt[1:]), uniq);
            num_1_vec, num_0_vec = count_dt(zt[1:], dt[1:], L, num_1_vec, num_0_vec);
        else:
            uniq = np.union1d(np.unique(zt), uniq);
            num_1_vec, num_0_vec = count_dt(zt, dt, L, num_1_vec, num_0_vec);

        # print(time.time()-start);
    return {'n_mat': n_mat, 'n_ft': n_ft, 'num_1_vec': num_1_vec, 'num_0_vec': num_0_vec,
            'suff_stats_base': suff_stats_base, 'uniq': uniq, 'zt': zt_all, 'dt': dt_all}


def update_all_stats(results, init_suff_stats, mode, L):
    ## n_mat, num_1_vec, num_0_vec, n_ft, K, uniq, suff_stats
    ll = len(results);
    n_mat = copy.deepcopy(results[0]['n_mat']);
    num_1_vec = copy.deepcopy(results[0]['num_1_vec']);
    num_0_vec = copy.deepcopy(results[0]['num_0_vec']);
    n_ft = copy.deepcopy(results[0]['n_ft']);
    uniq = copy.deepcopy(results[0]['uniq']);
    suff_stats_base = copy.deepcopy(results[0]['suff_stats_base']);
    zt = copy.deepcopy(results[0]['zt']);
    # print(zt);
    dt = copy.deepcopy(results[0]['dt']);

    for it in range(1, ll):
        zt += results[it]['zt'];
        dt += results[it]['dt'];
        n_mat += results[it]['n_mat'];
        num_1_vec += results[it]['num_1_vec'];
        num_0_vec += results[it]['num_0_vec'];
        n_ft += results[it]['n_ft'];
        uniq = np.union1d(uniq, results[it]['uniq']);
        for key in suff_stats_base.keys():
            suff_stats_base[key] += results[it]['suff_stats_base'][key];

    K = len(uniq);
    ## update suff stats
    suff_stats = update_suff_stats(init_suff_stats, suff_stats_base, mode, L);
    return zt, dt, n_mat, num_1_vec, num_0_vec, n_ft, K, uniq, suff_stats


## https://stackoverflow.com/questions/25553919/passing-multiple-parameters-to-pool-map-function-in-python/25553970
def sample_zd_fmp(yt_all_ls, pi_bar, psit_ls, pi_init, L, D_max, lik_params, neg_bin_params, mode, init_suff_stats,
                  n_cores, affine, message_sampling = "old", ut_all_ls=None):
    n_cores = np.minimum(n_cores, len(yt_all_ls))
    chunks = np.array_split(yt_all_ls, n_cores);
    if not isinstance(psit_ls, np.ndarray):
        psit_ls = np.array(psit_ls, dtype=object);
    psi_chunks = np.array_split(psit_ls, n_cores)
    if message_sampling == "beam":
        if not isinstance(ut_all_ls, np.ndarray):
            ut_all_ls = np.array(ut_all_ls, dtype=object);
        ut_chunks = np.array_split(ut_all_ls, n_cores)
        func = partial(beam_sample_zd, pi_bar, pi_init, L, D_max, lik_params, neg_bin_params, mode, affine);
        zipped_chunks = zip(chunks, psi_chunks, ut_chunks)
    elif message_sampling == "new":
        func = partial(sample_zd_new, pi_bar, pi_init, L, D_max, lik_params, neg_bin_params, mode, affine);
        zipped_chunks = zip(chunks, psi_chunks)
    else:
        func = partial(sample_zd, pi_bar, pi_init, L, D_max, lik_params, neg_bin_params, mode, affine);
        zipped_chunks = zip(chunks, psi_chunks)
    with Pool(processes=n_cores) as pool:
        # pool = Pool(processes=n_cores);
        results = pool.map(func, zipped_chunks)

    zt, wt, n_mat, num_1_vec, num_0_vec, n_ft, K, uniq, suff_stats = update_all_stats(results, init_suff_stats, mode,
                                                                                      L);
    return zt, wt, n_mat, num_1_vec, num_0_vec, n_ft, K, uniq, suff_stats


def init_neg_bin_parameters(neg_bin_params, L):
    res = copy.copy(neg_bin_params)
    K = L
    D = neg_bin_params["D"]
    res["mu"] = [0. for _ in range(K)]
    affine = neg_bin_params["affine"]
    if affine:
        D = D + 1
    res["sigma_beta"] = [np.eye(D) for k in range(K)]
    res["mu_beta"] = [np.zeros(D) for k in range(K)]
    res["r"] = np.ones(K) * 1
    res["mu"] = [0. for _ in range(K)]
    res["sigma"] = [1. for _ in range(K)]
    res["a_0"] = neg_bin_params["a_0"] * np.ones(K)
    res["b_0"] = neg_bin_params["b_0"] * np.ones(K)
    res["c_0"] = neg_bin_params["c_0"] * np.ones(K)
    res["d_0"] = neg_bin_params["d_0"] * np.ones(K)
    res["e_0"] = neg_bin_params["e_0"] * np.ones(K)
    res["f_0"] = neg_bin_params["f_0"] * np.ones(K)
    res["g_0"] = neg_bin_params["g_0"] * np.ones(K)
    res["h"] = gamma(res["a_0"] + res["b_0"], scale=1 / (res["g_0"] + res["r"]))
    res["alpha"] = [np.ones(D) for _ in range(K)]
    res["beta"] = np.stack([
        sample_multivariate_normal(mean=np.zeros(D), cov=np.eye(D) * res["alpha"][k]) for k in range(K)
    ], axis=0)
    return res


def CRT_sum(x, r):
    Lsum = 0
    RND = r / (r + np.arange(max(x)))
    for i in range(len(x)):
        if x[i] > 0:
            Lsum += np.sum(np.random.rand(x[i]) <= RND[:x[i]])

    return Lsum


def _sample_recursion_parameters(Zs: np.ndarray, Xs: np.ndarray, Psis: np.ndarray, Ds: np.ndarray,
                                 Omegas: np.ndarray, neg_bin_params):
    def _res(i):
        indices = Zs == i
        X = Xs[indices]
        N = len(X)
        if N == 0:
            res = {
                "h": neg_bin_params["h"][i],
                "alpha": neg_bin_params["alpha"][i],
                "beta": neg_bin_params["beta"][i],
                "mu_beta": neg_bin_params["mu_beta"][i],
                "sigma_beta": neg_bin_params["sigma_beta"][i],
                "mu": neg_bin_params["mu"][i],
                "sigma": neg_bin_params["sigma"][i],
                "r": neg_bin_params["r"][i],
            }
            return res
        y = Ds[indices] - 1
        assert len(y) > 0, (indices, Ds)
        psi = Psis[indices, i]
        omega = Omegas[indices, i]
        a_0 = neg_bin_params["a_0"][i]
        b_0 = neg_bin_params["b_0"][i]
        c_0 = neg_bin_params["c_0"][i]
        d_0 = neg_bin_params["d_0"][i]
        e_0 = neg_bin_params["e_0"][i]
        f_0 = neg_bin_params["f_0"][i]
        g_0 = neg_bin_params["g_0"][i]
        h = neg_bin_params["h"][i]
        beta = neg_bin_params["beta"][i]
        alpha = neg_bin_params["alpha"][i]

        r = neg_bin_params["r"][i]
        if neg_bin_params["affine"] and (X.shape[1] == neg_bin_params["D"]):
            X = np.concatenate([X, np.ones(X.shape[0])[:, np.newaxis]], axis=1)
        assert beta.shape[0] == X.shape[1]
        A = np.diag(alpha)
        X_t = X.T
        sigma_beta = invert(A + np.sum(omega[:, np.newaxis, np.newaxis] * X_t @ X, axis=0))
        mu_beta = sigma_beta @ np.sum((-((y - r) / 2)[:, np.newaxis] * X), axis=0)
        beta = sample_multivariate_normal(mean=mu_beta.squeeze(), cov=sigma_beta)
        h = gamma(a_0 + b_0, scale=1 / (g_0 + r))
        alpha = gamma(c_0 + 0.5, scale=1 / (d_0 + (beta ** 2) / 2))
        psi = np.minimum(psi, 1.e3)
        psi = np.maximum(psi, -1.e3)
        p = np.minimum(sigmoid(psi), 1. - 1.e-15)
        #             r = gamma(a_0 + np.sum(L), scale=1/(h - np.sum(np.log(1 - p))))
        L_sum = CRT_sum(y, r)
        r = np.maximum(gamma(a_0 + L_sum, scale=1 / (h - np.sum(np.log(1 - p)))), 1.e-15)
        res = {
            "h": h,
            "alpha": alpha,
            "beta": beta,
            "mu_beta": mu_beta,
            "sigma_beta": sigma_beta,
            "r": r,
        }
        return res

    return _res


def sample_recursion_parameters(zt_ls, yt_ls, dt_ls, psis_ls, omegas_ls, neg_bin_params, L, n_cores):
    # pool = Pool(processes=n_cores);
    switches = []
    for dt in dt_ls:
        switch = np.zeros(len(dt) - 1, dtype=bool)
        switch[dt[:-1] == 1] = True
        switches.append(switch)
    Zs = np.concatenate([z[1:][switch] for z, switch in zip(zt_ls, switches)])
    Ys = np.concatenate([yt[:-1][switch] for yt, switch in zip(yt_ls, switches)])
    Ds = np.concatenate([d[1:][switch] for d, switch in zip(dt_ls, switches)])
    Psis = np.concatenate([psi[1:][switch] for psi, switch in zip(psis_ls, switches)])
    Omegas = np.concatenate([omega[1:][switch] for omega, switch in zip(omegas_ls, switches)])
    with Pool(n_cores) as pool:
        results = pool.map(_sample_recursion_parameters(Zs, Ys, Psis, Ds,
                                                        Omegas, neg_bin_params), np.arange(L));

    for i, res in enumerate(results):
        if res is None:
            continue
        for k, v in res.items():
            if k not in neg_bin_params:
                neg_bin_params[k] = []
            neg_bin_params[k][i] = v
    return neg_bin_params


def sample_pg_variables(dt_ls, psis_ls, rs, only_last=False):
    full_res = []
    for dt, psis in zip(dt_ls, psis_ls):
        psis = psis.astype(np.float64)
        dt = dt - 1
        psis = np.minimum(psis, 1.e2)
        psis = np.maximum(psis, -1.e2)
        assert not np.any(np.isnan(psis)), f"Psi: {psis}"
        R = np.repeat(rs[np.newaxis], len(dt), axis=0)
        assert not np.any(np.isnan(dt)), f"D: {dt}"
        assert not np.any(np.isnan(R)), f"R: {R}"
        res = random_polyagamma(np.maximum(dt[:, np.newaxis] + R, 1.e-3), psis)
        if only_last:
            res = res[:, -1, np.newaxis]
        full_res.append(res)
    return full_res


def logit(p):
    return np.log(p / (1 - p))


def sample_psis(affine, neg_bin_params, L, rho0, rho1, num_0_vec, num_1_vec, mu_0, sigma_0, lik_params,
                yt_omegas_dt_ls):
    yt_ls, omegas_ls, dt_ls = yt_omegas_dt_ls
    # if affine and (yt_ls[0].shape[-1] < neg_bin_params["mu_beta"][0].shape[0]):
    #     yt_ls = [np.concatenate([yt, np.ones((yt.shape[0], 1))], axis=1) for yt in yt_ls]
    psis_ls = []
    a_mat = lik_params["a_mat_post"]
    sigma_mat = lik_params["sigma_mat_post"]
    beta = neg_bin_params["beta"]
    r = neg_bin_params["r"]
    lambda_mat = invert(sigma_mat)
    D = a_mat.shape[1]
    beta_bias = np.zeros((L, 1))
    a_mat_bias = np.zeros((L, D))
    if affine:
        beta_bias = beta[:, -1, np.newaxis]
        a_mat_bias = a_mat[:, :, -1, np.newaxis]
        beta = beta[:, :-1]
        a_mat = a_mat[:, :, :-1]

    for yt, dt, omegas in zip(yt_ls, dt_ls, omegas_ls):
        d = dt.reshape((-1, 1)) - 1
        theta_0 = -(beta * (0.5 * (d[0] - r)[:, np.newaxis] - beta_bias))[:, :, np.newaxis] + (sigma_0 @ mu_0)[
                                                                                              np.newaxis, :,
                                                                                              np.newaxis] + a_mat.transpose(
            (0, 2, 1)) @ lambda_mat @ (np.repeat(yt[0, np.newaxis, :, np.newaxis], L, axis=0) - a_mat_bias)
        lambda_0 = beta[:, :, np.newaxis] @ beta[:, np.newaxis, :] * omegas[0, :, np.newaxis, np.newaxis] + \
                   invert(sigma_0)[np.newaxis] + a_mat.transpose((0, 2, 1)) @ lambda_mat @ a_mat
        y_0 = sample_multivariate_normal(mean=theta_0.transpose(0, 2, 1) @ lambda_0, cov=invert(lambda_0))
        yt1 = np.concatenate([y_0[:, np.newaxis], np.repeat(yt[np.newaxis], L, axis=0)], axis=1)[:, :-1]
        if affine:
            yt1 = np.concatenate([yt1, np.ones((yt1.shape[0], yt1.shape[1], 1))], axis=2)
        if len(yt1.shape) == 1:
            yt1 = yt1.reshape((1, -1))
        if len(yt1.shape) > 1:
            psi = yt1 @ neg_bin_params["beta"][:, :, np.newaxis]
        else:
            psi = yt1 @ neg_bin_params["beta"][:, :, np.newaxis]
        psi = np.minimum(psi, 1.e3)
        psi = np.maximum(psi, -1.e3)
        psi = psi.astype(np.float64)
        psis_ls.append(psi.squeeze().T)

    return psis_ls


def sample_psis_fmp(yt_ls, omegas_ls, dt_ls, affine, neg_bin_params, L, n_cores, rho0, rho1, num_0_vec, num_1_vec, mu_0,
                    sigma_0, lik_params):
    n_cores = np.minimum(n_cores, len(yt_ls))
    yt_ls_chunks = np.array_split(yt_ls, n_cores);
    if not isinstance(omegas_ls, np.ndarray):
        omegas_ls = np.array(omegas_ls, dtype=object);
    omegas_ls_chunks = np.array_split(omegas_ls, n_cores);
    if not isinstance(dt_ls, np.ndarray):
        dt_ls = np.array(dt_ls, dtype=object);
    dt_ls_chunks = np.array_split(dt_ls, n_cores);
    func = partial(sample_psis, affine, neg_bin_params, L, rho0, rho1, num_0_vec, num_1_vec, mu_0, sigma_0, lik_params);
    with Pool(processes=n_cores) as pool:
        results = pool.map(func, zip(yt_ls_chunks, omegas_ls_chunks, dt_ls_chunks));
    return flatten(results);


def flatten(xss):
    return [x for xs in xss for x in xs]


def sample_m(n_mat, n_ft, beta_vec, alpha0, alpha0_init):
    L = n_mat.shape[0];
    m_mat = np.zeros((L, L));

    for j in range(L):
        for k in range(L):
            if n_mat[j, k] == 0:
                m_mat[j, k] = 0;
            else:
                x_vec = binomial(1, alpha0 * beta_vec[k] / (np.arange(n_mat[j, k]) + alpha0 * beta_vec[k]));
                x_vec = np.array(x_vec).reshape(-1);
                m_mat[j, k] = sum(x_vec);

    m_init = np.zeros(L);
    for j in range(L):
        if n_ft[j] == 0:
            m_init[j] = 0;
        else:
            x_vec = binomial(1, alpha0_init * beta_vec[j] / (np.arange(n_ft[j]) + alpha0_init * beta_vec[j]));
            x_vec = np.array(x_vec).reshape(-1);
            m_init[j] = sum(x_vec);

    return m_mat, m_init


## input m_mat, gamma0
def sample_beta(m_mat, m_init, gamma0):  ## first time point will affect beta, gamma
    L = m_mat.shape[0];
    prob_vec = m_mat.sum(axis=0) + (gamma0 / L) + m_init;
    prob_vec[prob_vec < 0.01] = 0.01;
    beta_vec = dirichlet(prob_vec, size=1)[0];
    return beta_vec


def sample_pi(n_mat, n_ft, alpha0, alpha0_init, beta_vec, aux_rho):  ## first time point won't affect pi_bar
    L = n_mat.shape[0];
    pi_bar = np.zeros((L, L));
    aux_rho = np.sum(np.concatenate(aux_rho, axis=0), axis=0)
    for k in range(L):
        n_mat_temp = n_mat[k].copy();
        n_mat_temp[k] = np.sum(aux_rho[k])
        prob_vec = (alpha0 * beta_vec) + n_mat_temp;
        prob_vec[prob_vec < 0.01] = 0.01;
        pi_bar[k] = dirichlet(prob_vec, size=1)[0];

    prob_vec = (alpha0_init * beta_vec) + n_ft;
    prob_vec[prob_vec < 0.01] = 0.01;
    pi_init = dirichlet(prob_vec, size=1)[0];
    return pi_bar, pi_init


## sample hyperparams alpha0, gamma0, rho0, rho1
def sample_alpha(m_mat, n_mat, alpha0, m_init, n_ft, alpha0_init, alpha0_a_pri,
                 alpha0_b_pri):  ## first time point will definitely add one more table no matter what alpha is, so it won't affect alpha posterior

    r_vec = [];
    tmp = n_mat.sum(axis=1);
    for val in tmp:
        if val > 0:
            r_vec.append(beta(alpha0 + 1, val));
    r_vec = np.array(r_vec);
    s_vec = binomial(1, n_mat.sum(axis=1) / (n_mat.sum(axis=1) + alpha0));
    alpha0 = gamma(alpha0_a_pri + (m_mat.sum()) - sum(s_vec),
                   1 / (alpha0_b_pri - sum(np.log(r_vec + eps))));  ## not consider first time point

    ## sample alpha_init
    nper = n_ft.sum();
    eta = beta(alpha0_init + 1, nper);
    ntab = m_init.sum();
    pi_m = (alpha0_a_pri + ntab - 1) / (alpha0_a_pri + ntab - 1 + nper * (alpha0_b_pri - np.log(eta + eps)));
    indicator = binomial(1, pi_m);
    if indicator:
        alpha0_init = gamma(alpha0_a_pri + ntab, 1 / (alpha0_b_pri - np.log(eta + eps)));
    else:
        alpha0_init = gamma(alpha0_a_pri + ntab - 1, 1 / (alpha0_b_pri - np.log(eta + eps)));

    return alpha0, alpha0_init  # , r_vec, s_vec


def sample_gamma(K, m_mat, m_init, gamma0, gamma0_a_pri, gamma0_b_pri):  ## first time point will affect gamma

    num_tabs = m_mat.sum() + m_init.sum();
    eta = beta(gamma0 + 1, num_tabs);

    pi_m = (gamma0_a_pri + K - 1) / (gamma0_a_pri + K - 1 + num_tabs * (gamma0_b_pri - np.log(eta + eps)));
    indicator = binomial(1, pi_m);

    if indicator:
        gamma0 = gamma(gamma0_a_pri + K, 1 / (gamma0_b_pri - np.log(eta + eps)));
    else:
        gamma0 = gamma(gamma0_a_pri + K - 1, 1 / (gamma0_b_pri - np.log(eta + eps)));

    return gamma0  # , eta


def compute_rho_posterior(rho0, rho1, num_1_vec, num_0_vec):
    L = len(num_1_vec);
    log_posterior = L * (ssp.loggamma(rho0 + rho1) - ssp.loggamma(rho0) - ssp.loggamma(rho1)) + sum(
        ssp.loggamma(rho0 + num_1_vec)) + sum(ssp.loggamma(rho1 + num_0_vec)) - sum(
        ssp.loggamma(rho0 + rho1 + num_1_vec + num_0_vec));
    log_posterior = np.real(log_posterior);
    return log_posterior


def sample_rho(v0_range, v1_range, v0_num_grid, v1_num_grid, num_1_vec, num_0_vec, p):
    v0_grid = np.linspace(v0_range[0], v0_range[1], v0_num_grid);
    v1_grid = np.linspace(v1_range[0], v1_range[1], v1_num_grid);

    posterior_grid = np.zeros((v0_num_grid, v1_num_grid));

    for ii, v0 in enumerate(v0_grid):
        for jj, v1 in enumerate(v1_grid):
            rho0, rho1 = transform_var_poly(v0, v1, p);
            posterior_grid[ii, jj] = compute_rho_posterior(rho0, rho1, num_1_vec, num_0_vec);

    posterior_grid = np.exp(posterior_grid - posterior_grid.max());
    posterior_grid /= (posterior_grid.sum());
    # print((posterior_grid));

    v_sample = np.where(multinomial(1, posterior_grid.reshape(-1)))[0][0];
    v0 = v0_grid[int(v_sample // v1_num_grid)];
    v1 = v1_grid[int(v_sample % v1_num_grid)];

    rho0, rho1 = transform_var_poly(v0, v1, p);

    return rho0, rho1, posterior_grid


def sample_lam_b_pri(lik_params, prior_params, uniq, K):
    prior_params['lam_b_pri'] = gamma(prior_params['lam_b_hyper_pri_shape'] + K * prior_params['lam_a_pri'], 1 / (
            prior_params['lam_b_hyper_pri_rate'] + (lik_params['lam_post'][np.array(uniq, dtype='int')]).sum(
        axis=0)));
    return prior_params


def sample_new_psis(neg_bin_params, L, rho0, rho1, num_0_vec, num_1_vec, mu_0, sigma_0, lik_params, affine, yt_ls):
    # if affine and (yt_ls[0].shape[-1] < neg_bin_params["mu_beta"][0].shape[0]):
    #     yt_ls = [np.concatenate([yt, np.ones((yt.shape[0], 1))], axis=1) for yt in yt_ls]
    psis_ls = []
    a_mat = lik_params["a_mat_post"]
    sigma_mat = lik_params["sigma_mat_post"]
    lambda_mat = invert(sigma_mat)
    D = a_mat.shape[1]
    a_mat_bias = np.zeros((L, D))
    if affine:
        a_mat_bias = a_mat[:, :, -1, np.newaxis]
        a_mat = a_mat[:, :, :-1]
    for yt, in zip(yt_ls):
        theta_0 = (sigma_0 @ mu_0)[
                  np.newaxis, :,
                  np.newaxis] + a_mat.transpose(
            (0, 2, 1)) @ lambda_mat @ (np.repeat(yt[0, np.newaxis, :, np.newaxis], L, axis=0) - a_mat_bias)
        lambda_0 = invert(sigma_0)[np.newaxis] + a_mat.transpose((0, 2, 1)) @ lambda_mat @ a_mat
        y_0 = sample_multivariate_normal(mean=theta_0.transpose(0, 2, 1) @ lambda_0, cov=invert(lambda_0))
        yt1 = np.concatenate([y_0[:, np.newaxis], np.repeat(yt[np.newaxis], L, axis=0)], axis=1)[:, :-1]
        if affine:
            yt1 = np.concatenate([yt1, np.ones((yt1.shape[0], yt1.shape[1], 1))], axis=2)
        if len(yt1.shape) == 1:
            yt1 = yt1.reshape((1, -1))
        if len(yt1.shape) > 1:
            psi = yt1 @ neg_bin_params["beta"][:, :, np.newaxis]
        else:
            psi = yt1 @ neg_bin_params["beta"][:, :, np.newaxis]
        psis_ls.append(psi.squeeze().T)
    return psis_ls


def sample_new_psis_fmp(yt_ls, neg_bin_params, L, n_cores, rho0, rho1, num_0_vec, num_1_vec, mu_0, sigma_0, lik_params,
                        affine):
    n_cores = np.minimum(n_cores, len(yt_ls))
    yt_ls_chunks = np.array_split(yt_ls, n_cores);
    func = partial(sample_new_psis, neg_bin_params, L, rho0, rho1, num_0_vec, num_1_vec, mu_0, sigma_0, lik_params,
                   affine);
    with Pool(processes=n_cores) as pool:
        results = pool.map(func, yt_ls_chunks);
    return flatten(results);


def sample_new_obs(zt, dt, yt, pit, neg_bin_params, a_post, sigma_mat_post, steps):
    zs, ys, ds = [], [], []
    for i in range(steps):
        if len(yt.shape) < 2:
            yt = yt[np.newaxis]
        _yt = yt
        if len(neg_bin_params["beta"][0]) > _yt.shape[-1]:
            _yt = np.concatenate([yt, np.ones((yt.shape[0], 1))], axis=1)
        zt1 = zt if dt > 1 else np.where(multinomial(1, pit[zt]))[0][0]
        if dt == 1:
            if len(_yt.shape) > 1:
                psit = (_yt @ neg_bin_params["beta"][zt1]).squeeze()
            else:
                psit = neg_bin_params["beta"][zt1] @ _yt
            pt = np.maximum(np.minimum(sigmoid(psit), 1 - 1.e-15), 1.e-15)
            if np.isnan(pt):
                pt = 0.5
            dt1 = negative_binomial(neg_bin_params["r"][zt1], 1 - pt)
        else:
            dt1 = dt - 1
        yt1 = a_post[zt1] @ _yt.T
        yt1 = sample_multivariate_normal(yt1.ravel(), sigma_mat_post[zt1])
        zs.append(zt1)
        ys.append(yt1)
        ds.append(dt1)
        zt = zt1
        yt = yt1

    return zs, ys, ds


class Categorical:
    """
    Defines a Categorical Distribution
    """

    def __init__(self, p):
        assert all(p >= 0), p
        assert not any(np.isinf(p))
        p += 0.000000001
        assert p.sum()
        self.p = p / p.sum()
        assert self.p.sum().round(5) == 1, (p, self.p, self.p.sum())
        self.p = np.squeeze(self.p)

    def sample(self):
        if self.p.shape == ():
            return 0
        try:
            # x = tfd.Multinomial(1, self.p).sample()
            x = np.random.multinomial(1, self.p)
        except ValueError:
            # print self.p
            # print self.p.sum()
            raise
        except TypeError:
            print(self.p)
            print(type(self.p))
            print(self.p.shape)
            raise
        return int(np.where(x == 1)[0][0])


def _logsumexp(a, b):
    return logsumexp(np.stack([a, b]), axis=0)


def forward_v2(pt, yt, L, D_max, lik_params, mode, affine, neg_bin_params, pi_init, pi_bar):
    """
    runs the forward algorithm, sampling only from valid transitions
    """
    # initialise alphahat
    limit = len(yt)
    left, right = 0, D_max
    alphahat = np.log(np.zeros((limit, right, L)))
    alphahat[0] = 0.
    switch_lls = np.zeros((limit, L, L, right))
    switch_lls[0] = 0.
    ## compute likelihood
    lik_mat = compute_lik(yt, lik_params, mode, affine=affine);
    # print(lik_mat);

    ## compute forward recaler
    # c_vec = np.ones(T);
    durations = np.repeat(np.arange(D_max)[np.newaxis, :], L, axis=0)
    r_vec = neg_bin_params["r"]
    dur_logpmf = ss.nbinom.logpmf(durations, n=np.repeat(r_vec.reshape((-1, 1)), D_max, axis=1),
                                  p=np.repeat((1 - pt[1]).reshape((-1, 1)), D_max, axis=1))
    assert dur_logpmf.shape == (L, D_max)
    for t, y in enumerate(yt):
        if t == 0:
            continue
        if t == 1:
            alphahat[t] = np.log(pi_init)[np.newaxis, :] + dur_logpmf.T
        else:
            tran_ll = np.log(pi_bar)
            dur_ll = ss.nbinom.logpmf(durations, n=np.repeat(r_vec.reshape((-1, 1)), D_max, axis=1),
                                      p=np.repeat((1 - pt[t]).reshape((-1, 1)), D_max, axis=1))
            log_probs = tran_ll[:, :, np.newaxis] + dur_ll[np.newaxis, :, :]  # TODO einsum
            alphahat[t, :-1, :] = _logsumexp(alphahat[t, :-1, :], alphahat[t - 1, 1:, :])
            for i in range(L):
                log_prob = log_probs[:, i]
                alphahat[t, :, i] = _logsumexp(alphahat[t, :, i],
                                               logsumexp(alphahat[t - 1, 0, :].reshape((1, L)) + log_prob.T,
                                                         axis=1))
                switch_lls[t - 1, :, i] = log_prob
            switch_lls[t - 1] += np.log(lik_mat[t][np.newaxis, :,  np.newaxis])
        alphahat[t] = alphahat[t] + np.log(lik_mat[t])

    return alphahat, switch_lls

def beam_forward_v2(pt, yt, ut, L, D_max, lik_params, mode, affine, neg_bin_params, pi_init, pi_bar,):
    """
    runs the forward algorithm, sampling only from valid transitions
    """
    # initialise alphahat
    limit = len(yt)
    left, right = 0, D_max
    alphahat = np.ones((limit, right, L)) * np.log(0.)
    alphahat[0] = 0.
    switch_lls = np.zeros((limit, L, L, right))
    switch_lls[0] = 0.

    ## compute likelihood
    lik_mat = compute_lik(yt, lik_params, mode, affine=affine);
    # print(lik_mat);

    ## compute forward recaler
    # c_vec = np.ones(T);
    durations = np.repeat(np.arange(D_max)[np.newaxis, :], L, axis=0)
    r_vec = neg_bin_params["r"]
    dur_logpmf = ss.nbinom.logpmf(durations, n=np.repeat(r_vec.reshape((-1, 1)), D_max, axis=1),
                                  p=np.repeat((1 - pt[1]).reshape((-1, 1)), D_max, axis=1))
    assert dur_logpmf.shape == (L, D_max)

    for t, y in enumerate(yt):
        if t == 0:
            continue
        if t == 1:
            alphahat[t] = np.log(pi_init)[np.newaxis, :] + dur_logpmf.T
        else:
            tran_ll = np.log(pi_bar)
            dur_ll = ss.nbinom.logpmf(durations, n=np.repeat(r_vec.reshape((-1, 1)), D_max, axis=1),
                                      p=np.repeat((1 - pt[t]).reshape((-1, 1)), D_max, axis=1))
            log_probs = tran_ll[:, :, np.newaxis] + dur_ll[np.newaxis, :, :]  # TODO einsum

            u = ut[t]
            alphahat[t, :-1, :] = _logsumexp(alphahat[t, :-1, :], alphahat[t - 1, 1:, :])
            for i in range(L):
                log_prob = log_probs[:, i]
                prob = np.exp(log_prob)  # TODO einsum
                reachable = prob.T > u
                log_mask = np.log(reachable.astype(float))
                switch_lls[t - 1, :, i] = log_mask.T
                alphahat[t, :, i] = _logsumexp(alphahat[t, :, i],
                                               logsumexp(alphahat[t - 1, 0, :] + log_mask, axis=1))
            alphahat[t] = alphahat[t] + np.log(lik_mat[t])
    return alphahat, switch_lls


def beam_sample_zd(pi_bar, pi_init, L, D_max, lik_params, neg_bin_params,
                   mode, affine, yt_psi_ut_ls, min_u=1e-6):
    """
    This function implements beam sampling for the state and duration sequence.
    It is intended to replace (or style‐align) your current sample_zd function.

    Parameters:
      - pi_bar, pi_init: the transition and initial state distributions.
      - L: the maximum number of states.
      - D_max: the maximum allowed duration.
      - lik_params: likelihood parameters used by compute_lik.
      - neg_bin_params: used to compute state–duration probabilities (here we assume a negative–binomial).
      - mode, affine: passed to compute_lik.
      - yt_ls_psi_vec_ls: tuple (yt_ls, psi_vec_ls) where each yt in yt_ls is an observation
            sequence and psi_vec is a (possibly time–varying) parameter used for durations.
      - min_u: lower bound used in slice sampling.

    Returns:
      A dict containing:
         'zt': list of sampled state sequences (one per sequence),
         'dt': list of corresponding duration sequences.
    """
    n_mat = np.zeros((L, L));
    suff_stats_base = {};
    n_ft = np.zeros(L);
    num_1_vec = np.zeros(L);
    num_0_vec = np.zeros(L);
    uniq = np.array([]);
    zt_all = []
    dt_all = []
    for yt, psi_vec, ut in zip(*yt_psi_ut_ls):
        pt = sigmoid(psi_vec)
        pt = np.maximum(np.minimum(pt, 1 - 1.e-15), 1.e-15)
        alphahat, switch_lls = beam_forward_v2(pt, yt, ut, L, D_max, lik_params, mode, affine, neg_bin_params, pi_init,
                                               pi_bar)
        zt, dt, n_mat, n_ft = backward_sample_v2(alphahat, switch_lls, n_mat, n_ft)
        zt_all.append(zt)
        dt_all.append(dt)
        suff_stats_base = update_suff_stats_base(yt, zt, L, suff_stats_base, mode, affine=affine)
        uniq = np.union1d(np.unique(zt), uniq)
        num_1_vec, num_0_vec = count_dt(zt, dt, L, num_1_vec, num_0_vec)
    return {'n_mat': n_mat, 'n_ft': n_ft, 'num_1_vec': num_1_vec, 'num_0_vec': num_0_vec,
            'suff_stats_base': suff_stats_base, 'uniq': uniq, 'zt': zt_all, 'dt': dt_all}


def sample_zd_new(pi_bar, pi_init, L, D_max, lik_params, neg_bin_params, mode, affine, yt_ls_psi_vec_ls):
    """
    This new version of sample_zd loops over observation sequences,
    applying the forward-backward sampler (as above) in a style similar to the attached scripts.
    """
    n_mat = np.zeros((L, L));
    suff_stats_base = {};
    n_ft = np.zeros(L);
    num_1_vec = np.zeros(L);
    num_0_vec = np.zeros(L);
    uniq = np.array([]);
    zt_all = []
    dt_all = []
    for yt, psi_vec in zip(*yt_ls_psi_vec_ls):
        pt = sigmoid(psi_vec)
        pt = np.maximum(np.minimum(pt, 1 - 1.e-15), 1.e-15)
        alphahat, switch_lls = forward_v2(pt, yt, L, D_max, lik_params, mode, affine, neg_bin_params, pi_init,
                                          pi_bar)
        zt, dt, n_mat, n_ft = backward_sample_v2(alphahat, switch_lls, n_mat, n_ft)
        suff_stats_base = update_suff_stats_base(yt, zt, L, suff_stats_base, mode, affine=affine)
        uniq = np.union1d(np.unique(zt[1:]), uniq);
        num_1_vec, num_0_vec = count_dt(zt[1:], dt[1:], L, num_1_vec, num_0_vec);
        zt_all.append(zt)
        dt_all.append(dt)
    return {'n_mat': n_mat, 'n_ft': n_ft, 'num_1_vec': num_1_vec, 'num_0_vec': num_0_vec,
            'suff_stats_base': suff_stats_base, 'uniq': uniq, 'zt': zt_all, 'dt': dt_all}


def _sample_z(alphahat, reachable):
    candidates = np.stack(np.nonzero(reachable), axis=1)
    lls = alphahat[reachable]
    m = lls.max()
    probs = np.exp(lls - m)
    try:
        xi = Categorical(probs).sample()
    except Exception as e:
        probs = np.ones_like(probs)
        probs /= probs.sum()
        xi = Categorical(probs).sample()
    return candidates[xi] + np.arange(2)


def backward_sample_v2(alphahat, switch_lls, n_mat, n_ft):
    T = len(alphahat)
    try:
        s, d = _sample_z(alphahat[-1].T, np.ones_like(alphahat[-1].T).astype(bool))
        Z = [s]
        D = [d]
    except ValueError:
        print(alphahat[-1])
        raise
    ones_mask = np.zeros_like(alphahat[0]).astype(bool)
    ones_mask[0, :] = True
    for t in reversed(range(T - 1)):
        if t == 0:
            s, d = 0, 1
            Z.append(s)
            D.append(d)
            continue
        s, d = Z[-1], D[-1]
        mask = ones_mask.copy()
        if d < mask.shape[0]:
            mask[d, s] = True
        a = alphahat[t]
        a[0, :] += switch_lls[t, :, s, d - 1]
        z = _sample_z(a.T, mask.T)
        Z.append(z[0])
        D.append(z[1])
        if z[1] == 1:
            n_mat[z[0], s] += 1
    Z.reverse()
    D.reverse()
    n_ft[Z[1]] += 1
    return np.array(Z), np.array(D), n_mat, n_ft



def _get_likelihood(i, j, di, dj, p, neg_bin_params, D_max, L, pi_bar):
    if di == 1:
        durations = np.repeat(np.arange(D_max)[np.newaxis, :], L, axis=0)
        r_vec = neg_bin_params["r"]
        tran_ll = pi_bar
        dur_ll = ss.nbinom.logpmf(durations, n=np.repeat(r_vec.reshape((-1, 1)), D_max, axis=1),
                                  p=np.repeat((1 - p).reshape((-1, 1)), D_max, axis=1))
        log_probs = tran_ll[:, :, np.newaxis] + dur_ll[np.newaxis, :, :]  # TODO einsum
        return np.exp(log_probs[i, j, dj-1])
    elif (i == j) and (dj == di - 1):
        return 1
    return 0


def slice_sample(zt, dt, pt, neg_bin_params, D_max, L, pi_bar, min_u=0.):
    u = [min_u]
    for t in range(1, len(zt)):
        i = zt[t - 1]
        j = zt[t]
        di = dt[t - 1]
        dj = dt[t]
        try:
            u.append(
                np.random.uniform(
                    low=min_u,
                    high=_get_likelihood(i=i, j=j, di=di, dj=dj, p=pt[t], neg_bin_params=neg_bin_params, D_max=D_max,
                                         L=L, pi_bar=pi_bar))
            )
        except KeyError as e:
            raise e
    return np.array(u)
