"""
Complete reproducible simulation & real-benchmark suite for:
  'The Noise-Induced Vacuity Phase Transition in Class-Conditional Conformal Prediction:
   Sharp Limits, Minimax Sample Complexity, and Fixed-Sequence De-Noising'

Completely independent of Research Group/. CPU-only, zero external paid APIs.
Saves all outputs to ../results/exp*.csv.
"""
import os, time, warnings
import numpy as np
import pandas as pd
from scipy.stats import beta as beta_dist
from scipy.special import expit
from sklearn.datasets import fetch_openml
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import xgboost as xgb

warnings.filterwarnings('ignore')

OUT_DIR = '/Users/coldpea/Desktop/Research/Independent_Research/conformal_noise_vacuity/results'
os.makedirs(OUT_DIR, exist_ok=True)


def cp_lower(k, n, alpha):
    if k <= 0 or n <= 0:
        return 0.0
    return float(beta_dist.ppf(alpha, k, n - k + 1))


def cp_upper(k, n, alpha):
    if k >= n or n <= 0:
        return 1.0
    return float(beta_dist.ppf(1.0 - alpha, k + 1, n - k))


def dkw_1s(n, delta):
    return float(np.sqrt(np.log(1.0 / max(delta, 1e-15)) / (2.0 * max(n, 1))))


def dkw_2s(n, delta):
    return float(np.sqrt(np.log(2.0 / max(delta, 1e-15)) / (2.0 * max(n, 1))))


def opt_delta_split(weights_abs, ns, delta):
    """Data-free optimal delta allocation proportional to |a_k| / sqrt(n_k) (exact sum = delta)."""
    ws = np.array([abs(a) / np.sqrt(max(nk, 1)) for a, nk in zip(weights_abs, ns)], dtype=float)
    s = ws.sum()
    if s <= 0:
        return np.full(len(weights_abs), delta / len(weights_abs))
    q = np.clip(ws / s, 1e-4, 1.0 - 1e-4)
    return delta * q / np.sum(q)


def opt_delta_2_exact(a1, a0, n1, n0, delta):
    """Exact 1D grid minimization of a1*sqrt(ln(1/d1)/(2n1)) + |a0|*sqrt(ln(1/(d-d1))/(2n0)) (data-free!)."""
    fracs = np.linspace(0.05, 0.99, 95)
    vals = a1 * np.sqrt(np.log(1.0 / (delta * fracs)) / (2.0 * max(n1, 1))) + \
           abs(a0) * np.sqrt(np.log(1.0 / (delta * (1.0 - fracs))) / (2.0 * max(n0, 1)))
    f_star = float(fracs[int(np.argmin(vals))])
    return delta * f_star, delta * (1.0 - f_star)


def calibrate_binary_class1(s1_cal, yt_cal, s1_clean1, n_total, eta0, pt1_known=None,
                            alpha=0.10, delta=0.05, eta0_box=None, grid_size=201):
    """
    Calibrate class-1 threshold q_1 (include class 1 iff s(x, 1) <= q_1) using:
      - OracleClean: clean class-1 split conformal
      - NaiveMondrian: noisy class-1 split conformal
      - SesiaDKW2s: two-sided uniform DKW inversion (delta/2 per class)
      - DIM_DKW1s: one-sided uniform DKW inversion (optimal data-free delta split)
      - SeqDIM_Opt: exact fixed-sequence Clopper-Pearson (optimal data-free delta split, known pt1)
      - SeqDIM_EstPi: exact fixed-sequence Clopper-Pearson (unknown pt1, exact Beta CI)
      - SeqDIM_PartID: exact Theorem 5 partial-ID corner bound over eta0 in [lo, hi], unknown eta1, est pt1
    """
    grid = np.linspace(1.0, 0.0, grid_size)
    s1_c0 = np.sort(s1_cal[yt_cal == 0]); n0 = len(s1_c0)
    s1_c1 = np.sort(s1_cal[yt_cal == 1]); n1 = len(s1_c1)
    S0 = np.searchsorted(s1_c0, grid, side='right')
    S1 = np.searchsorted(s1_c1, grid, side='right')
    ec0 = S0 / max(n0, 1)
    ec1 = S1 / max(n1, 1)

    out = {}
    sc = np.sort(s1_clean1); nc = len(sc)
    k_cl = int(np.ceil((nc + 1) * (1.0 - alpha)))
    out['OracleClean'] = 1.0 if k_cl > nc else float(sc[max(0, k_cl - 1)])

    k_nm = int(np.ceil((n1 + 1) * (1.0 - alpha)))
    out['NaiveMondrian'] = 1.0 if k_nm > n1 else float(s1_c1[max(0, k_nm - 1)])

    pt1 = (n1 / max(n_total, 1)) if pt1_known is None else pt1_known
    pt0 = 1.0 - pt1

    if pt1 <= eta0:
        out['SesiaDKW2s'] = 1.0
        out['DIM_DKW1s'] = 1.0
        out['SeqDIM_Opt'] = 1.0
    else:
        a1 = (1.0 - eta0) * pt1 / (pt1 - eta0)
        a0 = -eta0 * pt0 / (pt1 - eta0)

        e0_2 = dkw_2s(n0, delta / 2.0)
        e1_2 = dkw_2s(n1, delta / 2.0)
        lb_s = a1 * ec1 + a0 * ec0 - (abs(a1) * e1_2 + abs(a0) * e0_2)
        bad = np.where(lb_s < 1.0 - alpha)[0]
        out['SesiaDKW2s'] = 1.0 if (len(bad) > 0 and bad[0] == 0) else float(grid[bad[0] - 1] if len(bad) > 0 else grid[-1])

        d1_o, d0_o = opt_delta_2_exact(a1, a0, n1, n0, delta)
        lb_d = a1 * ec1 + a0 * ec0 - (abs(a1) * dkw_1s(n1, d1_o) + abs(a0) * dkw_1s(n0, d0_o))
        bad = np.where(lb_d < 1.0 - alpha)[0]
        out['DIM_DKW1s'] = 1.0 if (len(bad) > 0 and bad[0] == 0) else float(grid[bad[0] - 1] if len(bad) > 0 else grid[-1])

        q_seq = 1.0
        for ri, t in enumerate(grid):
            l1 = cp_lower(int(S1[ri]), n1, d1_o)
            u0 = cp_upper(int(S0[ri]), n0, d0_o)
            if a1 * l1 + a0 * u0 >= 1.0 - alpha:
                q_seq = float(t)
            else:
                break
        out['SeqDIM_Opt'] = q_seq

    # Fixed data-free delta split (0.15/0.75/0.10 sums to 1.0)
    d_pi, d1_e, d0_e = 0.15 * delta, 0.75 * delta, 0.10 * delta
    pt1_lo = cp_lower(n1, n_total, d_pi)
    pt1_hi = cp_upper(n1, n_total, d_pi)

    def seq_box_bound(e_lo, e_hi):
        if pt1_lo <= e_hi:
            return 1.0
        c_min = e_lo * (1.0 - pt1_hi) / (pt1_hi - e_lo)
        c_max = e_hi * (1.0 - pt1_lo) / (pt1_lo - e_hi)
        q_out = 1.0
        for ri, t in enumerate(grid):
            l1 = cp_lower(int(S1[ri]), n1, d1_e)
            u0 = cp_upper(int(S0[ri]), n0, d0_e)
            diff = l1 - u0
            val = l1 + (c_min * diff if diff >= 0 else c_max * diff)
            if val >= 1.0 - alpha:
                q_out = float(t)
            else:
                break
        return q_out

    out['SeqDIM_EstPi'] = seq_box_bound(eta0, eta0)
    if eta0_box is not None:
        out['SeqDIM_PartID'] = seq_box_bound(eta0_box[0], eta0_box[1])
    return out


def exp1_phase_diagram():
    print("=" * 78)
    print("EXP 1: (pi_1, eta_0) PHASE DIAGRAM (n=12,000, eta_1=0.05, alpha=0.10, delta=0.05)")
    print("=" * 78)
    rng = np.random.default_rng(101)
    n, eta1, alpha, delta, mu = 12000, 0.05, 0.10, 0.05, 3.2
    pi1_grid = [0.01, 0.02, 0.03, 0.05, 0.08, 0.12, 0.20]
    eta0_grid = [0.001, 0.003, 0.006, 0.01, 0.015, 0.02, 0.03, 0.04, 0.05]
    reps = 150
    rows = []
    for pi1 in pi1_grid:
        pi0 = 1.0 - pi1
        eta0_star = (alpha / (1.0 - alpha)) * (pi1 / pi0) * (1.0 - eta1)
        x_te1 = rng.normal(mu, 1.0, 100000)
        x_te0 = rng.normal(0.0, 1.0, 100000)
        s1_fn = lambda x: 1.0 - expit(mu * x - 0.5 * mu**2 + np.log(pi1 / pi0))
        s0_fn = lambda x: expit(mu * x - 0.5 * mu**2 + np.log(pi1 / pi0))
        s1_t1, s1_t0 = s1_fn(x_te1), s1_fn(x_te0)
        for eta0 in eta0_grid:
            pt1 = pi0 * eta0 + pi1 * (1.0 - eta1)
            W11 = pi1 * (1.0 - eta1) / pt1
            rec = {k: dict(cov=[], fpr=[], vac=[]) for k in ['Marginal', 'NaiveMondrian', 'SesiaDKW2s', 'SeqDIM_Opt', 'SeqDIM_EstPi']}
            for _ in range(reps):
                y = (rng.random(n) < pi1).astype(int)
                x = np.where(y == 1, rng.normal(mu, 1.0, n), rng.normal(0.0, 1.0, n))
                flip = np.where(y == 1, rng.random(n) < eta1, rng.random(n) < eta0)
                yt = np.where(flip, 1 - y, y)
                s1 = s1_fn(x); s0 = s0_fn(x)
                sy = np.where(yt == 1, s1, s0)
                km = int(np.ceil((n + 1) * (1.0 - alpha)))
                q_marg = float(np.sort(sy)[min(n - 1, km - 1)])
                qs = calibrate_binary_class1(s1, yt, s1[y == 1], n, eta0, pt1_known=pt1,
                                             alpha=alpha, delta=delta, grid_size=201)
                qs['Marginal'] = q_marg
                for k in rec:
                    q = qs[k]
                    rec[k]['cov'].append(float(np.mean(s1_t1 <= q)))
                    rec[k]['fpr'].append(float(np.mean(s1_t0 <= q)))
                    rec[k]['vac'].append(float(q >= 0.999))
            for k in rec:
                rows.append(dict(
                    pi1=pi1, eta0=eta0, eta0_star=eta0_star, W11=W11,
                    method=k,
                    mean_cov=np.mean(rec[k]['cov']),
                    p_valid=np.mean(np.array(rec[k]['cov']) >= 1.0 - alpha),
                    mean_fpr=np.mean(rec[k]['fpr']),
                    vac_rate=np.mean(rec[k]['vac']),
                ))
    df = pd.DataFrame(rows)
    df.to_csv(f'{OUT_DIR}/exp1_phase_diagram.csv', index=False)
    sub = df[df['W11'] < 0.90]
    print(f"Cells with W_11 < 0.90 (past Theorem 1 barrier): {sub['pi1'].count() // 5} / {len(pi1_grid)*len(eta0_grid)}")
    print(sub.groupby('method')[['mean_cov', 'p_valid', 'mean_fpr', 'vac_rate']].mean().round(4).to_string())
    return df


def exp2_n_scaling():
    print("\n" + "=" * 78)
    print("EXP 2: n-SCALING CURVE (pi1=0.05, eta0=0.02, eta1=0.05, W11=0.7143 < 0.90)")
    print("=" * 78)
    rng = np.random.default_rng(202)
    pi1, eta0, eta1, alpha, delta, mu = 0.05, 0.02, 0.05, 0.10, 0.05, 3.2
    pi0 = 1.0 - pi1
    pt1 = pi0 * eta0 + pi1 * (1.0 - eta1)
    x_te1 = rng.normal(mu, 1.0, 150000)
    x_te0 = rng.normal(0.0, 1.0, 150000)
    s1_fn = lambda x: 1.0 - expit(mu * x - 0.5 * mu**2 + np.log(pi1 / pi0))
    s1_t1, s1_t0 = s1_fn(x_te1), s1_fn(x_te0)

    gamma = 0.04
    p1a0, p1a1 = 1 - alpha - gamma, 1 - alpha + gamma
    p0a0 = 0.5
    p0a1 = p0a0 - (pi1 * eta1 / (pi0 * (1 - eta0))) * (p1a1 - p1a0)
    pt1a0 = pi0 * eta0 * p0a0 + pi1 * (1 - eta1) * p1a0
    pt1b0 = pt1 - pt1a0
    pt1a1 = pi0 * eta0 * p0a1 + pi1 * (1 - eta1) * p1a1
    pt1b1 = pt1 - pt1a1
    kl = pt1a1 * np.log(pt1a1 / pt1a0) + pt1b1 * np.log(pt1b1 / pt1b0)
    n_lb_kl = (0.95 * np.log(0.95 / 0.05) + 0.05 * np.log(0.05 / 0.95)) / kl
    print(f"Exact Theorem 3 Le Cam / KL lower bound (gamma={gamma}, delta=beta=0.05): n_LB = {n_lb_kl:,.0f}")

    rows = []
    for n in [1500, 3000, 5000, 8000, 12000, 20000, 35000]:
        reps = 300
        rec = {k: dict(cov=[], fpr=[], vac=[]) for k in ['OracleClean', 'NaiveMondrian', 'SesiaDKW2s', 'DIM_DKW1s', 'SeqDIM_Opt', 'SeqDIM_EstPi']}
        for _ in range(reps):
            y = (rng.random(n) < pi1).astype(int)
            x = np.where(y == 1, rng.normal(mu, 1.0, n), rng.normal(0.0, 1.0, n))
            flip = np.where(y == 1, rng.random(n) < eta1, rng.random(n) < eta0)
            yt = np.where(flip, 1 - y, y)
            s1 = s1_fn(x)
            qs = calibrate_binary_class1(s1, yt, s1[y == 1], n, eta0, pt1_known=pt1,
                                         alpha=alpha, delta=delta, grid_size=251)
            for k in rec:
                q = qs[k]
                rec[k]['cov'].append(float(np.mean(s1_t1 <= q)))
                rec[k]['fpr'].append(float(np.mean(s1_t0 <= q)))
                rec[k]['vac'].append(float(q >= 0.999))
        for k in rec:
            rows.append(dict(
                n=n, n_lb_kl=n_lb_kl, method=k,
                mean_cov=np.mean(rec[k]['cov']),
                p_valid=np.mean(np.array(rec[k]['cov']) >= 1.0 - alpha),
                mean_fpr=np.mean(rec[k]['fpr']),
                vac_rate=np.mean(rec[k]['vac']),
            ))
    df = pd.DataFrame(rows)
    df.to_csv(f'{OUT_DIR}/exp2_n_scaling.csv', index=False)
    print(df.pivot(index='n', columns='method', values='vac_rate')[['NaiveMondrian', 'SesiaDKW2s', 'DIM_DKW1s', 'SeqDIM_EstPi', 'SeqDIM_Opt']].round(4).to_string())
    return df


def exp3_thm2_and_thm5():
    print("\n" + "=" * 78)
    print("EXP 3A: THEOREM 2 DICHOTOMY (MC VERIFICATION, 400 TRIALS)")
    print("=" * 78)
    rng = np.random.default_rng(303)
    rows = []

    P_joint = np.array([[0.275, 0.225, 0.0], [0.0625, 0.0, 0.4375]])
    pi_k3 = P_joint.sum(0)
    T_k3 = np.array([[1.0, 0.0, 0.0], [0.8, 0.2, 0.0], [0.0, 0.0, 1.0]])
    pt_k3 = pi_k3 @ T_k3
    W_k3 = (pi_k3[:, None] * T_k3).T / pt_k3[:, None]
    Winv_k3 = np.linalg.inv(W_k3)
    alpha_k3, delta_k3, n_k3 = 0.14, 0.05, 8000
    flat_p = P_joint.ravel()
    cov_nm_k3, cov_seq_k3 = [], []
    grid_k3 = np.array([1.0, 0.90, 0.50, 0.40])
    for _ in range(400):
        idx = rng.choice(6, size=n_k3, p=flat_p)
        reg = idx // 3
        y = idx % 3
        yt = np.array([rng.choice(3, p=T_k3[yi]) for yi in y])
        s1 = np.where(reg == 0, rng.uniform(0.43, 0.47, n_k3), rng.uniform(0.855, 0.895, n_k3))
        s1_y1 = np.sort(s1[yt == 0]); n0 = len(s1_y1)
        kn = int(np.ceil((n0 + 1) * (1.0 - alpha_k3)))
        q_nm = 1.0 if kn > n0 else float(s1_y1[kn - 1])
        cov_nm_k3.append(0.814815 if q_nm < 0.855 else 1.0)
        ns = [int((yt == k).sum()) for k in range(3)]
        ds = opt_delta_split(Winv_k3[0], ns, delta_k3)
        q_s = 1.0
        for t in grid_k3:
            lb = 0.0
            for k in range(3):
                ak = Winv_k3[0, k]
                if abs(ak) < 1e-12:
                    continue
                sk = int(np.sum(s1[yt == k] <= t))
                lb += ak * (cp_lower(sk, ns[k], ds[k]) if ak > 0 else cp_upper(sk, ns[k], ds[k]))
            if lb >= 1.0 - alpha_k3:
                q_s = float(t)
            else:
                break
        cov_seq_k3.append(0.814815 if q_s < 0.855 else 1.0)
    rows.append(dict(exp='K3_Bayes_Undercov', target=0.86, naive_mean_cov=np.mean(cov_nm_k3),
                     naive_p_valid=np.mean(np.array(cov_nm_k3) >= 0.86),
                     seq_mean_cov=np.mean(cov_seq_k3), seq_p_valid=np.mean(np.array(cov_seq_k3) >= 0.86)))

    cov_nm_id = []
    for _ in range(400):
        n1_cl = 500
        hard = rng.random(n1_cl) < 0.5
        s = np.where(hard, rng.uniform(0.75, 0.85, n1_cl), rng.uniform(0.05, 0.15, n1_cl))
        kept = np.where(hard, rng.random(n1_cl) >= 0.70, True)
        obs = np.sort(s[kept]); no = len(obs)
        kn = int(np.ceil((no + 1) * 0.75))
        q_nm = 1.0 if kn > no else float(obs[kn - 1])
        cov_nm_id.append(0.50 if q_nm < 0.75 else 1.0)
    rows.append(dict(exp='K2_InstDep_FN', target=0.75, naive_mean_cov=np.mean(cov_nm_id),
                     naive_p_valid=np.mean(np.array(cov_nm_id) >= 0.75),
                     seq_mean_cov=np.nan, seq_p_valid=np.nan))
    print(pd.DataFrame(rows).round(4).to_string(index=False))

    print("\n" + "=" * 78)
    print("EXP 3B: THEOREM 5 ETA_1-INVARIANCE & PARTIAL-ID BOX (300 TRIALS EACH)")
    print("=" * 78)
    pi1, alpha, delta, mu, n = 0.05, 0.10, 0.05, 3.2, 12000
    pi0 = 1.0 - pi1
    x_te1 = rng.normal(mu, 1.0, 100000)
    x_te0 = rng.normal(0.0, 1.0, 100000)
    s1_fn = lambda x: 1.0 - expit(mu * x - 0.5 * mu**2 + np.log(pi1 / pi0))
    s1_t1, s1_t0 = s1_fn(x_te1), s1_fn(x_te0)
    rows_t5 = []
    for eta1 in [0.0, 0.10, 0.25, 0.40]:
        covs, fprs, vacs = [], [], []
        for _ in range(300):
            y = (rng.random(n) < pi1).astype(int)
            x = np.where(y == 1, rng.normal(mu, 1.0, n), rng.normal(0.0, 1.0, n))
            flip = np.where(y == 1, rng.random(n) < eta1, rng.random(n) < 0.02)
            yt = np.where(flip, 1 - y, y)
            s1 = s1_fn(x)
            qs = calibrate_binary_class1(s1, yt, s1[y == 1], n, eta0=0.02, pt1_known=None,
                                         alpha=alpha, delta=delta, grid_size=201)
            q = qs['SeqDIM_EstPi']
            covs.append(float(np.mean(s1_t1 <= q))); fprs.append(float(np.mean(s1_t0 <= q))); vacs.append(float(q >= 0.999))
        rows_t5.append(dict(test=f'Eta1Inv_eta1={eta1:.2f}', method='SeqDIM_EstPi',
                            mean_cov=np.mean(covs), p_valid=np.mean(np.array(covs) >= 0.90),
                            mean_fpr=np.mean(fprs), vac_rate=np.mean(vacs)))
    for true_e0 in [0.01, 0.02, 0.03]:
        c_mid, c_box, f_mid, f_box, v_box = [], [], [], [], []
        for _ in range(300):
            y = (rng.random(n) < pi1).astype(int)
            x = np.where(y == 1, rng.normal(mu, 1.0, n), rng.normal(0.0, 1.0, n))
            flip = np.where(y == 1, rng.random(n) < 0.10, rng.random(n) < true_e0)
            yt = np.where(flip, 1 - y, y)
            s1 = s1_fn(x)
            qs_mid = calibrate_binary_class1(s1, yt, s1[y == 1], n, eta0=0.02, pt1_known=None,
                                             alpha=alpha, delta=delta, eta0_box=(0.01, 0.03), grid_size=201)
            qm, qb = qs_mid['SeqDIM_EstPi'], qs_mid['SeqDIM_PartID']
            c_mid.append(float(np.mean(s1_t1 <= qm))); f_mid.append(float(np.mean(s1_t0 <= qm)))
            c_box.append(float(np.mean(s1_t1 <= qb))); f_box.append(float(np.mean(s1_t0 <= qb))); v_box.append(float(qb >= 0.999))
        rows_t5.append(dict(test=f'Box_trueE0={true_e0:.2f}', method='Midpoint(0.02)',
                            mean_cov=np.mean(c_mid), p_valid=np.mean(np.array(c_mid) >= 0.90),
                            mean_fpr=np.mean(f_mid), vac_rate=0.0))
        rows_t5.append(dict(test=f'Box_trueE0={true_e0:.2f}', method='PartID[0.01,0.03]',
                            mean_cov=np.mean(c_box), p_valid=np.mean(np.array(c_box) >= 0.90),
                            mean_fpr=np.mean(f_box), vac_rate=np.mean(v_box)))
    df_t5 = pd.DataFrame(rows_t5)
    df_t5.to_csv(f'{OUT_DIR}/exp3_thm5_partial_id.csv', index=False)
    pd.DataFrame(rows).to_csv(f'{OUT_DIR}/exp3_thm2_dichotomy.csv', index=False)
    print(df_t5.round(4).to_string(index=False))


def load_openml_suite():
    specs = [
        ('mammography',    310,   lambda y: (y.astype(str) == '1').astype(int)),
        ('page-blocks',    30,    lambda y: (y.astype(str) != '1').astype(int)),
        ('wine_white_hi',  40498, lambda y: (y.astype(int) >= 6).astype(int)),
        ('satimage_c4',    182,   lambda y: (y.astype(str).str.startswith('4')).astype(int)),
        ('bank_mkt',       1461,  lambda y: (y.astype(str) == '2').astype(int)),
        ('letter_A',       6,     lambda y: (y.astype(str) == 'A').astype(int)),
        ('optdigits_8',    28,    lambda y: (y.astype(str) == '8').astype(int)),
        ('pendigits_9',    32,    lambda y: (y.astype(str) == '9').astype(int)),
    ]
    out = []
    for nm, did, fn in specs:
        d = fetch_openml(data_id=did, as_frame=True, parser='auto')
        y = fn(d.target).to_numpy()
        X_df = d.data.copy()
        num_cols = [c for c in X_df.columns if str(X_df[c].dtype) not in ('category', 'object', 'string')]
        cat_cols = [c for c in X_df.columns if c not in num_cols]
        out.append((nm, did, X_df, y, num_cols, cat_cols))
    return out


def exp4_real_benchmarks():
    print("\n" + "=" * 78)
    print("EXP 4: 8 REAL OPENML IMBALANCED BENCHMARKS (eta0 = 1.5 * eta0*, eta1 = 0.05, 20 splits)")
    print("=" * 78)
    suite = load_openml_suite()
    alpha, delta, eta1 = 0.10, 0.05, 0.05
    rows = []

    for nm, did, X_df, y, num_cols, cat_cols in suite:
        rng = np.random.default_rng(400 + did)
        n = len(y)
        pi1 = float(y.mean())
        pi0 = 1.0 - pi1
        eta0_star = (alpha / (1.0 - alpha)) * (pi1 / pi0) * (1.0 - eta1)
        eta0 = min(0.15, 1.5 * eta0_star)
        pt1 = pi0 * eta0 + pi1 * (1.0 - eta1)
        W11 = pi1 * (1.0 - eta1) / pt1
        pre = ColumnTransformer([
            ('num', StandardScaler(), num_cols),
            ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), cat_cols),
        ])
        methods = ['OracleClean', 'Marginal', 'NaiveMondrian', 'SesiaDKW2s', 'SeqDIM_Opt', 'SeqDIM_EstPi', 'SeqDIM_PartID']
        rec = {m: dict(cov=[], fpr=[], vac=[]) for m in methods}
        for si in range(20):
            perm = rng.permutation(n)
            nt = int(0.35 * n); nc = int(0.45 * n)
            tr, ca, te = perm[:nt], perm[nt:nt + nc], perm[nt + nc:]
            pipe = Pipeline([
                ('pre', pre),
                ('clf', xgb.XGBClassifier(n_estimators=120, max_depth=4, learning_rate=0.07,
                                          eval_metric='logloss', random_state=42 + si, verbosity=0, n_jobs=4)),
            ])
            pipe.fit(X_df.iloc[tr], y[tr])
            p_ca = pipe.predict_proba(X_df.iloc[ca])[:, 1]
            p_te = pipe.predict_proba(X_df.iloc[te])[:, 1]
            s1_ca, s0_ca = 1.0 - p_ca, p_ca
            s1_te = 1.0 - p_te
            y_ca, y_te = y[ca], y[te]
            flip = np.where(y_ca == 1, rng.random(nc) < eta1, rng.random(nc) < eta0)
            yt_ca = np.where(flip, 1 - y_ca, y_ca)

            sy = np.where(yt_ca == 1, s1_ca, s0_ca)
            km = int(np.ceil((nc + 1) * (1.0 - alpha)))
            q_marg = float(np.sort(sy)[min(nc - 1, km - 1)])

            qs = calibrate_binary_class1(
                s1_ca, yt_ca, s1_ca[y_ca == 1], nc, eta0=eta0, pt1_known=pt1,
                alpha=alpha, delta=delta, eta0_box=(0.7 * eta0, 1.3 * eta0), grid_size=201
            )
            qs['Marginal'] = q_marg
            t1_mask = (y_te == 1); t0_mask = (y_te == 0)
            for m in methods:
                q = qs[m]
                rec[m]['cov'].append(float(np.mean(s1_te[t1_mask] <= q)))
                rec[m]['fpr'].append(float(np.mean(s1_te[t0_mask] <= q)))
                rec[m]['vac'].append(float(q >= 0.999))

        for m in methods:
            rows.append(dict(
                dataset=nm, n=n, n_cal=int(0.45 * n), pi1=pi1, eta0_star=eta0_star, eta0=eta0, W11=W11,
                method=m,
                mean_cov=np.mean(rec[m]['cov']),
                mean_fpr=np.mean(rec[m]['fpr']),
                vac_rate=np.mean(rec[m]['vac']),
            ))
        print(f"  {nm:14s} (n={n:5d}, pi1={pi1:.4f}, eta0*={eta0_star*100:.2f}%, eta0={eta0*100:.2f}%, W11={W11:.3f}) | "
              f"Marg cov={np.mean(rec['Marginal']['cov']):.3f} | "
              f"Naive vac={np.mean(rec['NaiveMondrian']['vac'])*100:5.1f}% fpr={np.mean(rec['NaiveMondrian']['fpr']):.3f} | "
              f"Sesia vac={np.mean(rec['SesiaDKW2s']['vac'])*100:5.1f}% fpr={np.mean(rec['SesiaDKW2s']['fpr']):.3f} | "
              f"SeqOpt vac={np.mean(rec['SeqDIM_Opt']['vac'])*100:5.1f}% fpr={np.mean(rec['SeqDIM_Opt']['fpr']):.3f} cov={np.mean(rec['SeqDIM_Opt']['cov']):.3f}")

    df = pd.DataFrame(rows)
    df.to_csv(f'{OUT_DIR}/exp4_real_benchmarks.csv', index=False)
    print("\n--- Mean Across All 8 Real Benchmarks (20 splits each) ---")
    print(df.groupby('method')[['mean_cov', 'mean_fpr', 'vac_rate']].mean().round(4).to_string())
    return df


if __name__ == '__main__':
    t0 = time.time()
    exp1_phase_diagram()
    exp2_n_scaling()
    exp3_thm2_and_thm5()
    exp4_real_benchmarks()
    print(f"\nALL EXPERIMENTS COMPLETE in {time.time() - t0:.1f}s")
