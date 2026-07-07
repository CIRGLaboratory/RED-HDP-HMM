## This file is the code for weak-limit sampler with Poisson or AR observation for NB-HDP-HSMM
## Uses Negative Binomial distribution for explicit state durations with FIXED r parameter
## This is simpler than the full NegBin model - r is fixed, only p is learned per state

import numpy as np
from numpy.random import choice, normal, dirichlet, beta, gamma, multinomial, exponential, binomial, uniform, \
    multivariate_normal, negative_binomial
import scipy.stats as ss
import scipy.special as ssp
import copy
from util import sigmoid, sample_multivariate_normal, invert
import time
from pathos.multiprocessing import ProcessingPool as Pool
from functools import partial
from icecream import ic

eps = 1e-6


def transform_var_poly(v0, v1, p):
    if p == 'inf':  # exponential decay
        rho0 = -v0 * np.log(v1)
    else:
        rho0 = v0 / (np.power(v1, p))
    rho1 = (1 - v0) * rho0 / v0

    return rho0, rho1


def init_suff_stats_func(prior_params, L, mode):
    if mode == 'poisson':
        suff_stats = {'ysum': [], 'ycnt': []}
        if 'lam_b_pri' not in prior_params.keys():
            prior_params['lam_b_pri'] = gamma(prior_params['lam_b_hyper_pri_shape'],
                                              1 / (prior_params['lam_b_hyper_pri_rate']), size=prior_params['m_multi'])

        suff_stats['ysum'] = np.tile(prior_params['lam_a_pri'], [L, prior_params['m_multi']])
        suff_stats['ycnt'] = np.tile(prior_params['lam_b_pri'], [L, 1])

    if mode == 'ar':
        suff_stats = {'s_ybar_ybar_inv': [], 's_y_y_plus_s0': [], 's_y_ybar': [], 's_y_cond_ybar_plus_s0': [],
                      'dff': [], 'V0_inv': []}
        V0_inv = invert(prior_params['V0'])
        suff_stats['s_ybar_ybar_inv'] = np.tile(prior_params['V0'], [L, 1, 1])
        suff_stats['s_y_y_plus_s0'] = np.tile(
            prior_params['S0'] + np.matmul(np.matmul(prior_params['M0'], V0_inv), prior_params['M0'].T), [L, 1, 1])
        suff_stats['s_y_ybar'] = np.tile(np.matmul(prior_params['M0'], V0_inv), [L, 1, 1])
        suff_stats['s_y_cond_ybar_plus_s0'] = np.tile(prior_params['S0'], [L, 1, 1])
        suff_stats['dff'] = np.tile(prior_params['n0'], L)
        suff_stats['V0_inv'] = V0_inv

    return suff_stats


def update_suff_stats_base(yt, zt, L, suff_stats_base, mode, affine):
    m_multi = yt.shape[1]
    m_multi1 = m_multi if not affine else m_multi + 1
    if mode == 'poisson':
        if not bool(suff_stats_base):
            suff_stats_base = {'ysum': np.zeros((L, m_multi)), 'ycnt': np.zeros(L)}
        for ii in range(L):
            ind = np.where(zt == ii)[0]
            if len(ind) > 0:
                suff_stats_base['ysum'][ii] += yt[ind].sum(axis=0)
                suff_stats_base['ycnt'][ii] += len(ind)

    if mode == 'ar':
        if not bool(suff_stats_base):
            suff_stats_base = {'ybar_ybar': np.zeros((L, m_multi1, m_multi1)), 'y_y': np.zeros((L, m_multi, m_multi)),
                               'y_ybar': np.zeros((L, m_multi, m_multi1)), 'ycnt': np.zeros(L)}
        for ii in range(L):
            ind = np.where(zt[1:] == ii)[0]
            if len(ind) > 0:
                yt_bar_ele = yt[ind]
                if affine:
                    yt_bar_ele = np.concatenate([yt_bar_ele, np.ones((yt_bar_ele.shape[0], 1))], axis=1)
                yt_ele = yt[ind + 1]
                ybar_ybar = np.matmul(yt_bar_ele.T, yt_bar_ele)
                y_y = np.matmul(yt_ele.T, yt_ele)
                y_ybar = np.matmul(yt_ele.T, yt_bar_ele)

                suff_stats_base['ybar_ybar'][ii] += ybar_ybar
                suff_stats_base['y_y'][ii] += y_y
                suff_stats_base['y_ybar'][ii] += y_ybar
                suff_stats_base['ycnt'][ii] += len(ind)
    return suff_stats_base


def sample_lik_params(suff_stats, mode, affine):
    if mode == 'poisson':
        lam_post = gamma(suff_stats['ysum'], 1 / suff_stats['ycnt'])
        lik_params = {'lam_post': lam_post}
    if mode == 'ar':
        L = suff_stats['dff'].shape[0]
        sigma_mat_post = np.array(
            [ss.invwishart.rvs(df=suff_stats['dff'][ik], scale=suff_stats['s_y_cond_ybar_plus_s0'][ik]) for ik in
             range(L)])  # L-d-d mat
        m_multi = sigma_mat_post.shape[-1]
        m_multi1 = m_multi if not affine else m_multi + 1
        a_mat_post = np.zeros((L, m_multi, m_multi1))
        mun = np.matmul(suff_stats['s_y_ybar'], suff_stats['s_ybar_ybar_inv']).reshape(L, -1, order="F")  # L-d-d mat
        for ik in range(L):
            covn = np.kron(suff_stats['s_ybar_ybar_inv'][ik], sigma_mat_post[ik])
            covn = ((covn + covn.T) / 2) + (np.identity(m_multi * m_multi1) * 1e-8)
            sample = np.matmul(np.linalg.cholesky(covn), np.random.randn(m_multi * m_multi1)) + mun[ik]
            a_mat_post[ik] = sample.reshape(m_multi, m_multi1, order="F")  ## sample dxd length vector
        lik_params = {'a_mat_post': a_mat_post, 'sigma_mat_post': sigma_mat_post}

    return lik_params


def compute_lik(yt, lik_params, mode, affine):
    if mode == 'poisson':
        lik_mat = np.sum(ss.poisson.logpmf(yt, np.expand_dims(lik_params['lam_post'], axis=1)), axis=-1)
        lik_mat = np.exp(lik_mat).T  # T-L mat
    if mode == 'ar':
        yt_prev = yt[:-1]
        if affine:
            yt_prev = np.concatenate((yt_prev, np.ones((yt_prev.shape[0], 1))), axis=1)
        mun = np.matmul(lik_params['a_mat_post'], yt_prev.T)  # L-d-(T-1) mat
        mun = np.transpose(mun, [0, 2, 1])  # L-(T-1)-d mat
        L = mun.shape[0]
        T = mun.shape[1] + 1
        lik_mat = np.zeros((T, L))
        for ik in range(L):
            for it in range(T - 1):
                lik_mat[it + 1, ik] = ss.multivariate_normal.pdf(yt[it + 1], mean=mun[ik, it],
                                                                 cov=lik_params['sigma_mat_post'][ik])
    return lik_mat


def init_suff_stats_base(L, mode, yt_ls, affine):
    suff_stats_base = {}
    for yt in yt_ls:
        suff_stats_base = update_suff_stats_base(yt[:, :-1], yt[:, -1], L, suff_stats_base, mode, affine=affine)
    return suff_stats_base


def update_suff_stats(init_suff_stats, suff_stats_base, mode, L):
    if mode == 'poisson':
        suff_stats = copy.deepcopy(init_suff_stats)
        suff_stats['ysum'] += suff_stats_base['ysum']
        suff_stats['ycnt'] = (suff_stats['ycnt'].T + suff_stats_base['ycnt']).T
    if mode == 'ar':
        suff_stats = copy.deepcopy(init_suff_stats)
        for ii in range(L):
            suff_stats['s_ybar_ybar_inv'][ii] = invert(
                suff_stats_base['ybar_ybar'][ii] + init_suff_stats['V0_inv'])
            suff_stats['s_y_y_plus_s0'][ii] += suff_stats_base['y_y'][ii]
            suff_stats['s_y_ybar'][ii] += suff_stats_base['y_ybar'][ii]
            suff_stats['s_y_cond_ybar_plus_s0'][ii] = suff_stats['s_y_y_plus_s0'][ii] - np.matmul(
                np.matmul(suff_stats['s_y_ybar'][ii], suff_stats['s_ybar_ybar_inv'][ii]), suff_stats['s_y_ybar'][ii].T)
            suff_stats['dff'][ii] += suff_stats_base['ycnt'][ii]
    return suff_stats


def init_gibbs_full_bayesian(p, v0_range, v1_range, alpha0_a_pri, alpha0_b_pri, gamma0_a_pri, gamma0_b_pri,
                             prior_params, L, mode, nb_params, yt_ls, affine):
    """
    Initialize Gibbs sampler for NB-HDP-HSMM with fixed r parameter

    nb_params: dict with keys:
        'r_fixed': fixed dispersion parameter (same for all states)
        'a_0': Beta prior shape parameter for p
        'b_0': Beta prior shape parameter for p
    """
    alpha0 = gamma(alpha0_a_pri, 1 / alpha0_b_pri)
    gamma0 = gamma(gamma0_a_pri, 1 / gamma0_b_pri)
    alpha0_init = gamma(alpha0_a_pri, 1 / alpha0_b_pri)

    prob_vec = np.ones(L) * (gamma0 / L)
    prob_vec[prob_vec < 0.01] = 0.01
    beta_vec = dirichlet(prob_vec, size=1)[0]

    v0 = uniform(0, 1, size=1)
    v1 = uniform(0, v1_range[1], size=1)
    rho0, rho1 = transform_var_poly(v0, v1, p)
    kappa_vec_ls = [np.clip(np.stack([beta(rho0, rho1, size=L) for t in range(len(yt))], axis=0), 0, 0.8) for yt in
                    yt_ls]
    prob_vec = alpha0 * beta_vec
    prob_vec[prob_vec < 0.01] = 0.01
    pi_bar = dirichlet(prob_vec, size=L)
    prob_vec = alpha0_init * beta_vec
    prob_vec[prob_vec < 0.01] = 0.01
    pi_init = dirichlet(prob_vec, size=1)[0]

    ## initialization for the parameters
    init_suff_stats = init_suff_stats_func(prior_params, L, mode)
    lik_params = sample_lik_params(init_suff_stats, mode, affine)

    # Initialize NegBin duration parameters
    nb_params = init_nb_parameters(nb_params=nb_params, L=L)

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
        "nb_params": nb_params,
    }
    return res


def init_nb_parameters(nb_params, L):
    """
    Initialize Negative Binomial duration parameters with fixed r

    Duration in state k: d_k ~ NegBin(r_fixed, p_k)
    Prior: p_k ~ Beta(a_0, b_0)

    r_fixed is the same for all states (controls overdispersion)
    p_k is state-specific (controls mean duration)
    """
    res = copy.copy(nb_params)

    r_fixed = nb_params.get('r_fixed', 5.0)  # Fixed dispersion parameter
    a_0 = nb_params.get('a_0', 1.0)  # Beta prior shape 1
    b_0 = nb_params.get('b_0', 1.0)  # Beta prior shape 2

    # Initialize p parameters from prior
    res['p'] = beta(a_0, b_0, size=L)  # Success probability for each state
    res['r_fixed'] = r_fixed  # Fixed r (same for all states)
    res['a_0'] = a_0  # Prior shape 1
    res['b_0'] = b_0  # Prior shape 2

    return res


def count_dt(zt, dt, L, dur_sum_vec, dur_cnt_vec):
    """
    Count duration statistics for each state

    dur_sum_vec: sum of durations in each state
    dur_cnt_vec: count of duration observations for each state
    """
    for j in range(L):
        # Find transitions into state j (where dt[t] starts a new duration)
        ind_lists = np.where((dt[:-1] == 1) & (zt[1:] == j))[0]
        if len(ind_lists) > 0:
            # Sum up durations for this state
            dur_sum = dt[ind_lists + 1].sum()
            dur_cnt = len(ind_lists)
            dur_sum_vec[j] += dur_sum
            dur_cnt_vec[j] += dur_cnt

    return dur_sum_vec, dur_cnt_vec


def sample_zd(pi_bar, pi_init, L, D_max, lik_params, nb_params, mode, affine, yt_ls):
    """
    Sample states (z) and durations (d) using forward-backward algorithm

    For NegBin duration with fixed r: d_k ~ NegBin(r_fixed, p_k)
    """
    ## shared variables
    n_mat = np.zeros((L, L))
    suff_stats_base = {}
    n_ft = np.zeros(L)
    dur_sum_vec = np.zeros(L)
    dur_cnt_vec = np.zeros(L)
    uniq = np.array([])
    zt_all = []
    dt_all = []

    for yt in yt_ls:
        T = len(yt)

        if mode == 'ar':
            ft = 1
            iterator = range(2, T)  ## fix zt[1]=0; because zt[0] doesn't count
        else:
            ft = 0
            iterator = range(1, T)  ## fix zt[0]=0;

        ## compute likelihood
        lik_mat = compute_lik(yt, lik_params, mode, affine=affine)

        ## compute duration probabilities using NegBin distribution
        durations = np.arange(D_max)
        r_fixed = nb_params["r_fixed"]
        p_vec = nb_params["p"]

        # dur_logpmf: L x D_max matrix of log P(duration = d | state = k)
        # NegBin parameterization: P(X=k) where X ~ NegBin(r, p) is number of failures before r successes
        dur_logpmf = ss.nbinom.logpmf(durations[np.newaxis, :], r_fixed, 1 - p_vec[:, np.newaxis])

        # Transition probability matrices
        pi = np.zeros((T, L, L, D_max))
        pi[0] = pi[0] + np.exp(np.log(pi_init)[np.newaxis, :, np.newaxis] + dur_logpmf[np.newaxis, np.newaxis])

        for t in iterator:
            pi[t] = pi[t] + np.exp(dur_logpmf[np.newaxis] + np.log(pi_bar)[:, :, np.newaxis])

        ## compute backward messages
        message_mat = np.zeros((T, L, D_max))
        message_mat[T - 1, :, :] = 1  ##m_T+1,T
        for it in range(T - 2, -1, -1):
            message_mat[it, :, 1:] = message_mat[it + 1, :, :-1]
            message_mat[it, :, 0] += np.sum(
                np.exp(np.log(message_mat[it + 1, :, :]) + np.log(pi[it+1]).transpose((1, 0, 2))),
                axis=(1, 2))
            message_mat[it] = np.exp(np.log(message_mat[it]) + np.log(lik_mat[it + 1])[:, np.newaxis])

        ## compute forward pass and sample states/durations
        zt = np.zeros(T, dtype='int')
        dt = np.zeros_like(zt)

        ## sample the first time point:
        post_cases = np.exp(np.log(message_mat[ft]) + np.log(lik_mat[ft])[:, np.newaxis] + np.log(pi_init)[:,
                                                                                           np.newaxis])
        post_cases = np.exp(np.log(post_cases) - np.log(post_cases.sum()))
        try:
            flat_post_cases = post_cases.flatten()
            flat_index = np.random.choice(len(flat_post_cases), p=flat_post_cases)
            zt[ft], dt[ft] = np.unravel_index(flat_index, post_cases.shape)
            dt[ft] += 1
        except:
            flat_post_cases = post_cases.flatten()
            flat_index = np.random.choice(len(flat_post_cases), p=np.ones_like(flat_post_cases) / len(flat_post_cases))
            zt[ft], dt[ft] = np.unravel_index(flat_index, post_cases.shape)
            dt[ft] += 1

        for t in iterator:
            j = zt[t - 1]
            dj = dt[t - 1]
            if dj > 1:
                zt[t] = j
                dt[t] = dj - 1
                continue

            post_cases = np.sum(np.exp(
                np.log(message_mat[t, np.newaxis]) + np.log(lik_mat[t])[np.newaxis, :, np.newaxis] + np.log(pi[t])),
                axis=0)
            post_cases = np.exp(np.log(post_cases) - np.log(post_cases.sum()))
            try:
                flat_post_cases = post_cases.flatten()
                flat_index = np.random.choice(len(flat_post_cases), p=flat_post_cases)
                zt[t], dt[t] = np.unravel_index(flat_index, post_cases.shape)
                dt[t] += 1
            except:
                flat_post_cases = post_cases.flatten()
                flat_index = np.random.choice(len(flat_post_cases), p=np.ones_like(flat_post_cases) / len(flat_post_cases))
                zt[t], dt[t] = np.unravel_index(flat_index, post_cases.shape)
                dt[t] += 1
            n_mat[j, zt[t]] += 1

        ## record zt and dt
        zt_all.append(zt)
        dt_all.append(dt)
        ## update sufficient stats for likelihood
        suff_stats_base = update_suff_stats_base(yt, zt, L, suff_stats_base, mode, affine=affine)
        ## record state of ft
        n_ft[zt[ft]] += 1
        ## count durations
        if mode == 'ar':
            uniq = np.union1d(np.unique(zt[1:]), uniq)
            dur_sum_vec, dur_cnt_vec = count_dt(zt[1:], dt[1:], L, dur_sum_vec, dur_cnt_vec)
        else:
            uniq = np.union1d(np.unique(zt), uniq)
            dur_sum_vec, dur_cnt_vec = count_dt(zt, dt, L, dur_sum_vec, dur_cnt_vec)

    return {'n_mat': n_mat, 'n_ft': n_ft, 'dur_sum_vec': dur_sum_vec, 'dur_cnt_vec': dur_cnt_vec,
            'suff_stats_base': suff_stats_base, 'uniq': uniq, 'zt': zt_all, 'dt': dt_all}


def update_all_stats(results, init_suff_stats, mode, L):
    """Aggregate statistics from parallel sampling"""
    ll = len(results)
    n_mat = copy.deepcopy(results[0]['n_mat'])
    dur_sum_vec = copy.deepcopy(results[0]['dur_sum_vec'])
    dur_cnt_vec = copy.deepcopy(results[0]['dur_cnt_vec'])
    n_ft = copy.deepcopy(results[0]['n_ft'])
    uniq = copy.deepcopy(results[0]['uniq'])
    suff_stats_base = copy.deepcopy(results[0]['suff_stats_base'])
    zt = copy.deepcopy(results[0]['zt'])
    dt = copy.deepcopy(results[0]['dt'])

    for it in range(1, ll):
        zt += results[it]['zt']
        dt += results[it]['dt']
        n_mat += results[it]['n_mat']
        dur_sum_vec += results[it]['dur_sum_vec']
        dur_cnt_vec += results[it]['dur_cnt_vec']
        n_ft += results[it]['n_ft']
        uniq = np.union1d(uniq, results[it]['uniq'])
        for key in suff_stats_base.keys():
            suff_stats_base[key] += results[it]['suff_stats_base'][key]

    K = len(uniq)
    ## update suff stats
    suff_stats = update_suff_stats(init_suff_stats, suff_stats_base, mode, L)
    return zt, dt, n_mat, dur_sum_vec, dur_cnt_vec, n_ft, K, uniq, suff_stats


def sample_zd_fmp(yt_all_ls, pi_bar, pi_init, L, D_max, lik_params, nb_params, mode, init_suff_stats,
                  n_cores, affine):
    """Parallel sampling of states and durations"""
    n_cores = np.minimum(n_cores, len(yt_all_ls))
    chunks = np.array_split(yt_all_ls, n_cores)
    func = partial(sample_zd, pi_bar, pi_init, L, D_max, lik_params, nb_params, mode, affine)
    with Pool(processes=n_cores) as pool:
        results = pool.map(func, chunks)

    zt, dt, n_mat, dur_sum_vec, dur_cnt_vec, n_ft, K, uniq, suff_stats = update_all_stats(results, init_suff_stats, mode, L)
    return zt, dt, n_mat, dur_sum_vec, dur_cnt_vec, n_ft, K, uniq, suff_stats


def sample_nb_parameters(zt_ls, dt_ls, nb_params, L):
    """
    Sample NegBin duration parameters using conjugate Beta posterior (r is fixed!)

    With fixed r, the posterior for p is conjugate:
    Posterior: p_k ~ Beta(a_0 + r_fixed * n_k, b_0 + Σd_k)

    where:
    - n_k is the number of durations observed in state k
    - Σd_k is the sum of durations in state k
    - r_fixed is the fixed dispersion parameter
    """
    # Aggregate duration statistics across all sequences
    dur_sum = np.zeros(L)
    dur_cnt = np.zeros(L)

    for zt, dt in zip(zt_ls, dt_ls):
        for k in range(L):
            # Find where new durations start for state k
            ind_lists = np.where((dt[:-1] == 1) & (zt[1:] == k))[0]
            if len(ind_lists) > 0:
                dur_sum[k] += dt[ind_lists + 1].sum()
                dur_cnt[k] += len(ind_lists)

    # Sample from Beta posterior (conjugate with fixed r!)
    a_0 = nb_params['a_0']
    b_0 = nb_params['b_0']
    r_fixed = nb_params['r_fixed']

    p_new = np.zeros(L)
    for k in range(L):
        if dur_cnt[k] > 0:
            # Posterior parameters (conjugate!)
            a_post = a_0 + r_fixed * dur_cnt[k]
            b_post = b_0 + dur_sum[k]
            p_new[k] = beta(a_post, b_post)
            # Clip to avoid extreme values
            p_new[k] = np.clip(p_new[k], 0.01, 0.99)
        else:
            # No observations for this state, sample from prior
            p_new[k] = beta(a_0, b_0)
            p_new[k] = np.clip(p_new[k], 0.01, 0.99)

    nb_params['p'] = p_new
    return nb_params


def sample_m(n_mat, n_ft, beta_vec, alpha0, alpha0_init):
    L = n_mat.shape[0]
    m_mat = np.zeros((L, L))

    for j in range(L):
        for k in range(L):
            if n_mat[j, k] == 0:
                m_mat[j, k] = 0
            else:
                x_vec = binomial(1, alpha0 * beta_vec[k] / (np.arange(n_mat[j, k]) + alpha0 * beta_vec[k]))
                x_vec = np.array(x_vec).reshape(-1)
                m_mat[j, k] = sum(x_vec)

    m_init = np.zeros(L)
    for j in range(L):
        if n_ft[j] == 0:
            m_init[j] = 0
        else:
            x_vec = binomial(1, alpha0_init * beta_vec[j] / (np.arange(n_ft[j]) + alpha0_init * beta_vec[j]))
            x_vec = np.array(x_vec).reshape(-1)
            m_init[j] = sum(x_vec)

    return m_mat, m_init


def sample_beta(m_mat, m_init, gamma0):
    L = m_mat.shape[0]
    prob_vec = m_mat.sum(axis=0) + (gamma0 / L) + m_init
    prob_vec[prob_vec < 0.01] = 0.01
    beta_vec = dirichlet(prob_vec, size=1)[0]
    return beta_vec


def sample_pi(n_mat, n_ft, alpha0, alpha0_init, beta_vec):
    L = n_mat.shape[0]
    pi_bar = np.zeros((L, L))
    for k in range(L):
        prob_vec = (alpha0 * beta_vec) + n_mat[k]
        prob_vec[prob_vec < 0.01] = 0.01
        pi_bar[k] = dirichlet(prob_vec, size=1)[0]

    prob_vec = (alpha0_init * beta_vec) + n_ft
    prob_vec[prob_vec < 0.01] = 0.01
    pi_init = dirichlet(prob_vec, size=1)[0]
    return pi_bar, pi_init


def sample_alpha(m_mat, n_mat, alpha0, m_init, n_ft, alpha0_init, alpha0_a_pri, alpha0_b_pri):
    r_vec = []
    tmp = n_mat.sum(axis=1)
    for val in tmp:
        if val > 0:
            r_vec.append(beta(alpha0 + 1, val))
    r_vec = np.array(r_vec)
    s_vec = binomial(1, n_mat.sum(axis=1) / (n_mat.sum(axis=1) + alpha0))
    alpha0 = gamma(alpha0_a_pri + (m_mat.sum()) - sum(s_vec),
                   1 / (alpha0_b_pri - sum(np.log(r_vec + eps))))

    ## sample alpha_init
    nper = n_ft.sum()
    eta = beta(alpha0_init + 1, nper)
    ntab = m_init.sum()
    pi_m = (alpha0_a_pri + ntab - 1) / (alpha0_a_pri + ntab - 1 + nper * (alpha0_b_pri - np.log(eta + eps)))
    indicator = binomial(1, pi_m)
    if indicator:
        alpha0_init = gamma(alpha0_a_pri + ntab, 1 / (alpha0_b_pri - np.log(eta + eps)))
    else:
        alpha0_init = gamma(alpha0_a_pri + ntab - 1, 1 / (alpha0_b_pri - np.log(eta + eps)))

    return alpha0, alpha0_init


def sample_gamma(K, m_mat, m_init, gamma0, gamma0_a_pri, gamma0_b_pri):
    num_tabs = m_mat.sum() + m_init.sum()
    eta = beta(gamma0 + 1, num_tabs)

    pi_m = (gamma0_a_pri + K - 1) / (gamma0_a_pri + K - 1 + num_tabs * (gamma0_b_pri - np.log(eta + eps)))
    indicator = binomial(1, pi_m)

    if indicator:
        gamma0 = gamma(gamma0_a_pri + K, 1 / (gamma0_b_pri - np.log(eta + eps)))
    else:
        gamma0 = gamma(gamma0_a_pri + K - 1, 1 / (gamma0_b_pri - np.log(eta + eps)))

    return gamma0


def compute_rho_posterior(rho0, rho1, dur_sum_vec, dur_cnt_vec):
    L = len(dur_sum_vec)
    log_posterior = L * (ssp.loggamma(rho0 + rho1) - ssp.loggamma(rho0) - ssp.loggamma(rho1)) + sum(
        ssp.loggamma(rho0 + dur_sum_vec)) + sum(ssp.loggamma(rho1 + dur_cnt_vec)) - sum(
        ssp.loggamma(rho0 + rho1 + dur_sum_vec + dur_cnt_vec))
    log_posterior = np.real(log_posterior)
    return log_posterior


def sample_rho(v0_range, v1_range, v0_num_grid, v1_num_grid, dur_sum_vec, dur_cnt_vec, p):
    v0_grid = np.linspace(v0_range[0], v0_range[1], v0_num_grid)
    v1_grid = np.linspace(v1_range[0], v1_range[1], v1_num_grid)

    posterior_grid = np.zeros((v0_num_grid, v1_num_grid))

    for ii, v0 in enumerate(v0_grid):
        for jj, v1 in enumerate(v1_grid):
            rho0, rho1 = transform_var_poly(v0, v1, p)
            posterior_grid[ii, jj] = compute_rho_posterior(rho0, rho1, dur_sum_vec, dur_cnt_vec)

    posterior_grid = np.exp(posterior_grid - posterior_grid.max())
    posterior_grid /= (posterior_grid.sum())

    v_sample = np.where(multinomial(1, posterior_grid.reshape(-1)))[0][0]
    v0 = v0_grid[int(v_sample // v1_num_grid)]
    v1 = v1_grid[int(v_sample % v1_num_grid)]

    rho0, rho1 = transform_var_poly(v0, v1, p)

    return rho0, rho1, posterior_grid


def sample_lam_b_pri(lik_params, prior_params, uniq, K):
    prior_params['lam_b_pri'] = gamma(prior_params['lam_b_hyper_pri_shape'] + K * prior_params['lam_a_pri'], 1 / (
            prior_params['lam_b_hyper_pri_rate'] + (lik_params['lam_post'][np.array(uniq, dtype='int')]).sum(
        axis=0)))
    return prior_params


def sample_new_obs(zt, dt, yt, pit, nb_params, a_post, sigma_mat_post, steps):
    """Sample new observations for prediction"""
    zs, ys, ds = [], [], []
    for i in range(steps):
        if len(yt.shape) < 2:
            yt = yt[np.newaxis]
        _yt = yt

        # Sample next state
        zt1 = zt if dt > 1 else np.where(multinomial(1, pit[zt]))[0][0]

        # Sample duration if entering new state
        if dt == 1:
            dt1 = negative_binomial(nb_params["r_fixed"], 1 - nb_params["p"][zt1])
        else:
            dt1 = dt - 1

        # Sample observation
        yt1 = a_post[zt1] @ _yt.T
        yt1 = sample_multivariate_normal(yt1.ravel(), sigma_mat_post[zt1])

        zs.append(zt1)
        ys.append(yt1)
        ds.append(dt1)
        zt = zt1
        yt = yt1

    return zs, ys, ds
