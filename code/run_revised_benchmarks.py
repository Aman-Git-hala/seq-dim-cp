"""
Revised benchmark suite implementing the ACTUAL published algorithms of
Sesia, Wang, and Tong (JRSS-B 2024, arXiv:2309.05092):
  - Sesia2024_Alg1 (Eqs. 15-18): unconditional label-conditional coverage (NO delta).
  - Sesia2024_Alg8 (Eq. A80, Sec. A6.2): PAC calibration-conditional coverage (delta).

Also corrects Theorem 1 evaluation by reporting:
  - FPR = P(k in C(X) | Y != k)  (compared against exact 1 - alpha / (1 - W_kk))
  - P(k in C(X))                 (overall inclusion rate)
  - frac_q_eq1 = P(q_k == 1.0)   (literal threshold = 1.0)
  - frac_q_ge999 = P(q_k >= 0.999) (legacy metric kept only for transparency)

And reports per-class coverage on K=6 satimage (especially class 3, W_33 = 0.616),
plus exact strict-win / tie / loss counts across all 48 (dataset, model, score) cells.
Saves outputs to ../results/rev_*.csv.
"""
import os, sys, time, warnings
import numpy as np
import pandas as pd
from scipy.stats import beta as beta_dist
from scipy.special import expit
from sklearn.datasets import fetch_openml
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
import xgboost as xgb

warnings.filterwarnings('ignore')

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
from run_experiments import (
    cp_lower, cp_upper, opt_delta_split, opt_delta_2_exact, load_openml_suite
)
from run_upgrades import aps_scores, raps_scores, sample_human_votes

OUT_DIR = '/Users/coldpea/Desktop/Research/Independent_Research/conformal_noise_vacuity/results'
REAL_DIR = '/Users/coldpea/.gemini/antigravity/brain/3712e659-d2b8-4256-9494-d6f058533317/scratch/real_noise'
os.makedirs(OUT_DIR, exist_ok=True)

_C_CACHE = {}


def sesia_c(nk, mc_reps=4000):
    """Exact Monte Carlo estimate of Eq. (17) in Sesia et al. (2024):
       c(n_k) = E[ sup_{i in [n_k]} { i/n_k - U_{(i)} } ]."""
    nk = int(nk)
    if nk <= 0:
        return 1.0
    # Bucket cache only exact for exact nk; computing exact nk is fast for reasonable nk
    if nk in _C_CACHE:
        return _C_CACHE[nk]
    rng = np.random.default_rng(12345 + nk)
    # Use smaller chunked batches so memory stays tiny even for nk=35,000
    batch = 500 if nk <= 2000 else (200 if nk <= 10000 else 100)
    n_reps = 2000 if nk <= 10000 else 800
    i_grid = np.arange(1, nk + 1, dtype=float) / nk
    vals = []
    done = 0
    while done < n_reps:
        b = min(batch, n_reps - done)
        u = np.sort(rng.random((b, nk)), axis=1)
        vals.append(np.max(i_grid[None, :] - u, axis=1))
        done += b
    val = float(np.mean(np.concatenate(vals)))
    _C_CACHE[nk] = val
    return val


def sesia_delta_alg1(nk, n_star, K, v_row):
    """Exact Eq. (18) of Sesia, Wang, and Tong (JRSS-B 2024, arXiv:2309.05092).
       v_row is row k of V = W^{-1} (self index excluded inside sum_{l != k} |V_{kl}|)."""
    if nk <= 0 or n_star <= 0:
        return 1.0
    off_abs = float(np.sum(np.abs(v_row)))
    term_min = min(K * np.sqrt(np.pi / 2.0),
                   1.0 / np.sqrt(n_star) + np.sqrt((np.log(2.0 * K) + np.log(n_star)) / 2.0))
    return sesia_c(nk) + (2.0 * off_abs / np.sqrt(n_star)) * term_min


def sesia_delta_alg8(nk, n_star, K, v_off_abs, v_diag_abs, gamma):
    """Exact Eq. (A80) of Sesia, Wang, and Tong (arXiv:2309.05092, Section A6.2).
       PAC calibration-conditional correction at failure probability gamma."""
    if nk <= 0 or n_star <= 0:
        return 1.0
    denom = v_off_abs + v_diag_abs
    if v_off_abs <= 1e-15 or denom <= 1e-15:
        return float(np.sqrt(np.log(1.0 / max(gamma, 1e-15)) / (2.0 * nk)))
    frac = v_off_abs / denom
    gamma1 = gamma * (1.0 - 0.5 * frac)
    gamma2 = 0.5 * gamma * frac
    return (float(np.sqrt(np.log(1.0 / max(gamma1, 1e-15)) / (2.0 * nk))) +
            2.0 * v_off_abs * float(np.sqrt((np.log(2.0 * K) + np.log(1.0 / max(gamma2, 1e-15))) / (2.0 * n_star))))


def sesia_calibrate_class(s_sorted_by_class, k_target, K, v_row, alpha, mode='alg1', gamma=0.05):
    """
    Exact Algorithm 1 (mode='alg1') or Algorithm 8 (mode='alg8') of Sesia et al. (2024)
    for target class k_target (0-indexed).
    s_sorted_by_class: list of length K where entry l is ascending sorted scores s(X_i, k_target) for Ytilde_i = l.
    """
    ns = [len(arr) for arr in s_sorted_by_class]
    nk = ns[k_target]
    n_star = min(ns)
    if nk == 0:
        return 1.0
    sk = s_sorted_by_class[k_target]
    v_diag = float(v_row[k_target])
    v_off = np.array([v_row[l] for l in range(K) if l != k_target], dtype=float)
    v_off_abs = float(np.sum(np.abs(v_off)))

    if mode == 'alg1':
        d_corr = sesia_delta_alg1(nk, n_star, K, v_off)
    elif mode == 'alg8':
        d_corr = sesia_delta_alg8(nk, n_star, K, v_off_abs, abs(v_diag), gamma)
    else:
        raise ValueError(mode)

    # Eq. (14): Delta_hat_k(t) = (V_kk - 1) * F_hat_k^k(t) + sum_{l != k} V_kl * F_hat_l^k(t)
    # Evaluated at ascending order statistics S_{(i)}^k, i = 1, ..., n_k (Eq. 15).
    i_vals = np.arange(1, nk + 1, dtype=float) / nk
    f_self = np.searchsorted(sk, sk, side='right') / nk  # >= i/nk if ties exist
    delta_hat = (v_diag - 1.0) * f_self
    for l in range(K):
        if l == k_target:
            continue
        arr_l = s_sorted_by_class[l]
        if len(arr_l) == 0:
            continue
        f_l = np.searchsorted(arr_l, sk, side='right') / len(arr_l)
        delta_hat = delta_hat + v_row[l] * f_l

    ok = np.where(i_vals >= 1.0 - alpha - delta_hat + d_corr)[0]
    if len(ok) == 0:
        return 1.0
    return float(sk[ok[0]])


def calibrate_binary_revised(s1_cal, yt_cal, s1_clean1, n_total, eta0, pt1_known,
                             alpha=0.10, delta=0.05, eta0_box=None, grid_size=251):
    """Compare OracleClean, NaiveMondrian, REAL Sesia2024_Alg1, REAL Sesia2024_Alg8,
       SeqDIM_Opt, SeqDIM_EstPi, and SeqDIM_PartID for binary class 1."""
    s1_c0 = np.sort(s1_cal[yt_cal == 0]); n0 = len(s1_c0)
    s1_c1 = np.sort(s1_cal[yt_cal == 1]); n1 = len(s1_c1)
    grid = np.linspace(1.0, 0.0, grid_size)
    S0 = np.searchsorted(s1_c0, grid, side='right')
    S1 = np.searchsorted(s1_c1, grid, side='right')

    out = {}
    sc = np.sort(s1_clean1); nc = len(sc)
    k_cl = int(np.ceil((nc + 1) * (1.0 - alpha)))
    out['OracleClean'] = 1.0 if k_cl > nc else float(sc[max(0, k_cl - 1)])

    k_nm = int(np.ceil((n1 + 1) * (1.0 - alpha)))
    out['NaiveMondrian'] = 1.0 if k_nm > n1 else float(s1_c1[max(0, k_nm - 1)])

    pt1 = pt1_known
    pt0 = 1.0 - pt1
    if pt1 <= eta0:
        out['Sesia2024_Alg1'] = 1.0
        out['Sesia2024_Alg8'] = 1.0
        out['SeqDIM_Opt'] = 1.0
    else:
        a1 = (1.0 - eta0) * pt1 / (pt1 - eta0)
        a0 = -eta0 * pt0 / (pt1 - eta0)
        v_row = np.array([a0, a1], dtype=float)
        # Real Sesia et al. (2024) Algorithm 1 (unconditional) & Algorithm 8 (PAC at delta)
        out['Sesia2024_Alg1'] = sesia_calibrate_class([s1_c0, s1_c1], 1, 2, v_row, alpha, mode='alg1')
        out['Sesia2024_Alg8'] = sesia_calibrate_class([s1_c0, s1_c1], 1, 2, v_row, alpha, mode='alg8', gamma=delta)

        # Seq-DIM-CP (Theorem 4, exact fixed-sequence Clopper-Pearson at delta)
        d1_o, d0_o = opt_delta_2_exact(a1, a0, n1, n0, delta)
        q_seq = 1.0
        for ri, t in enumerate(grid):
            l1 = cp_lower(int(S1[ri]), n1, d1_o)
            u0 = cp_upper(int(S0[ri]), n0, d0_o)
            if a1 * l1 + a0 * u0 >= 1.0 - alpha:
                q_seq = float(t)
            else:
                break
        out['SeqDIM_Opt'] = q_seq

    # Unknown pt1 (and optional box on eta0) via Theorem 5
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


def calibrate_multiclass_revised(S_cal, yt_cal, y_cal_clean, W_inv, alpha=0.10, delta=0.05, grid_size=201):
    """Compare OracleClean, NaiveMondrian, REAL Sesia2024_Alg1, REAL Sesia2024_Alg8 (gamma=delta/K),
       and SeqDIM_Opt (delta/K per class) for simultaneous K-class calibration."""
    n, K = S_cal.shape
    grid = np.linspace(1.0, 0.0, grid_size)
    d_cls = delta / K
    class_idx = [np.where(yt_cal == k)[0] for k in range(K)]
    ns = np.array([len(idx) for idx in class_idx])
    methods = ['OracleClean', 'NaiveMondrian', 'Sesia2024_Alg1', 'Sesia2024_Alg8', 'SeqDIM_Opt']
    out = {m: np.ones(K) for m in methods}

    for l in range(K):
        sc_clean = np.sort(S_cal[y_cal_clean == l, l])
        nc = len(sc_clean)
        kc = int(np.ceil((nc + 1) * (1.0 - alpha)))
        out['OracleClean'][l] = 1.0 if kc > nc else float(sc_clean[max(0, kc - 1)])

        s_by_k = [np.sort(S_cal[class_idx[k], l]) for k in range(K)]
        nl = ns[l]
        kn = int(np.ceil((nl + 1) * (1.0 - alpha)))
        out['NaiveMondrian'][l] = 1.0 if kn > nl else float(s_by_k[l][max(0, kn - 1)])

        v_row = W_inv[l]
        out['Sesia2024_Alg1'][l] = sesia_calibrate_class(s_by_k, l, K, v_row, alpha, mode='alg1')
        out['Sesia2024_Alg8'][l] = sesia_calibrate_class(s_by_k, l, K, v_row, alpha, mode='alg8', gamma=d_cls)

        S_kl = np.array([np.searchsorted(s_by_k[k], grid, side='right') for k in range(K)], dtype=int)
        ds = opt_delta_split(v_row, ns, d_cls)
        q_seq = 1.0
        for ri, t in enumerate(grid):
            lb = 0.0
            for k in range(K):
                ak = v_row[k]
                if abs(ak) < 1e-12:
                    continue
                if ak > 0:
                    lb += ak * cp_lower(int(S_kl[k, ri]), int(ns[k]), float(ds[k]))
                else:
                    lb += ak * cp_upper(int(S_kl[k, ri]), int(ns[k]), float(ds[k]))
            if lb >= 1.0 - alpha:
                q_seq = float(t)
            else:
                break
        out['SeqDIM_Opt'][l] = q_seq
    return out


def exp1_thm1_exact_verification():
    print("=" * 82)
    print("REV 1: EXACT THEOREM 1 VERIFICATION (FPR -> 1 - alpha/(1-W_11), NOT 100%!)")
    print("=" * 82)
    rng = np.random.default_rng(701)
    alpha = 0.10
    n = 30000
    rows = []
    # Continuous well-separated scores: Y=1 ~ Beta(1, 20)*0.05 in [0,0.05], Y=0 ~ 1 - Uniform(0,0.05) in [0.95, 1.0]
    # Exact separation (delta = 0.05), M_{1,1}(0.95) = 1.0, M_{0,1}(0.95) = 0.0, continuous wrong-class CDF!
    for W11_target in [0.95, 0.91, 0.88, 0.857143, 0.80, 0.714286, 0.60, 0.50]:
        pi1 = 0.05; eta1 = 0.05
        # W11 = pi1*(1-eta1) / (pi1*(1-eta1) + (1-pi1)*eta0)
        eta0 = ((pi1 * (1 - eta1)) / W11_target - pi1 * (1 - eta1)) / (1 - pi1)
        if eta0 < 0 or eta0 > 0.5:
            continue
        pt1 = (1 - pi1) * eta0 + pi1 * (1 - eta1)
        W11 = pi1 * (1 - eta1) / pt1
        theo_fpr = 0.0 if W11 > 1 - alpha else (1.0 - alpha / (1.0 - W11))
        fprs, incls, q_ge999, q_eq1 = [], [], [], []
        for _ in range(100):
            y = (rng.random(n) < pi1).astype(int)
            flip = np.where(y == 1, rng.random(n) < eta1, rng.random(n) < eta0)
            yt = np.where(flip, 1 - y, y)
            s1 = np.where(y == 1, rng.uniform(0.0, 0.05, n), rng.uniform(0.95, 1.0, n))
            s1_c1 = np.sort(s1[yt == 1]); n1 = len(s1_c1)
            kn = int(np.ceil((n1 + 1) * (1.0 - alpha)))
            q = 1.0 if kn > n1 else float(s1_c1[kn - 1])
            # Exact population FPR on continuous Y=0 ~ Uniform(0.95, 1.0)
            fpr = float(np.clip((q - 0.95) / 0.05, 0.0, 1.0))
            cov = float(np.clip(q / 0.05, 0.0, 1.0))
            fprs.append(fpr)
            incls.append(pi1 * cov + (1 - pi1) * fpr)
            q_ge999.append(float(q >= 0.999))
            q_eq1.append(float(q >= 1.0 - 1e-12))
        rows.append(dict(W11=W11, eta0=eta0, theo_fpr=theo_fpr, emp_fpr=np.mean(fprs),
                         emp_incl=np.mean(incls), q_ge999=np.mean(q_ge999), q_eq1=np.mean(q_eq1)))
        print(f"  W11={W11:.4f} (eta0={eta0*100:.3f}%) | Theo FPR={theo_fpr:.4f} vs Emp FPR={np.mean(fprs):.4f} "
              f"| P(1 in C)={np.mean(incls):.4f} | P(q>=0.999)={np.mean(q_ge999):.2f} | P(q==1)={np.mean(q_eq1):.2f}")
    pd.DataFrame(rows).to_csv(f'{OUT_DIR}/rev1_thm1_exact.csv', index=False)


def exp2_n_scaling_real_sesia():
    print("\n" + "=" * 82)
    print("REV 2: n-SCALING WITH REAL SESIA ET AL. (2024) ALG 1 & ALG 8 (pi1=0.05, eta0=0.02, W11=0.7143)")
    print("=" * 82)
    rng = np.random.default_rng(702)
    pi1, eta0, eta1, alpha, delta, mu = 0.05, 0.02, 0.05, 0.10, 0.05, 3.2
    pi0 = 1.0 - pi1
    pt1 = pi0 * eta0 + pi1 * (1.0 - eta1)
    x_te1 = rng.normal(mu, 1.0, 100000)
    x_te0 = rng.normal(0.0, 1.0, 100000)
    s1_fn = lambda x: 1.0 - expit(mu * x - 0.5 * mu**2 + np.log(pi1 / pi0))
    s1_t1, s1_t0 = s1_fn(x_te1), s1_fn(x_te0)
    methods = ['OracleClean', 'NaiveMondrian', 'Sesia2024_Alg1', 'Sesia2024_Alg8', 'SeqDIM_Opt', 'SeqDIM_EstPi']
    rows = []
    for n in [1500, 3000, 5000, 8000, 12000, 20000, 35000]:
        rec = {m: dict(cov=[], fpr=[], qeq1=[], q999=[]) for m in methods}
        for _ in range(250):
            y = (rng.random(n) < pi1).astype(int)
            x = np.where(y == 1, rng.normal(mu, 1.0, n), rng.normal(0.0, 1.0, n))
            flip = np.where(y == 1, rng.random(n) < eta1, rng.random(n) < eta0)
            yt = np.where(flip, 1 - y, y)
            s1 = s1_fn(x)
            qs = calibrate_binary_revised(s1, yt, s1[y == 1], n, eta0, pt1, alpha=alpha, delta=delta)
            for m in methods:
                q = qs[m]
                rec[m]['cov'].append(float(np.mean(s1_t1 <= q)))
                rec[m]['fpr'].append(float(np.mean(s1_t0 <= q)))
                rec[m]['qeq1'].append(float(q >= 1.0 - 1e-12))
                rec[m]['q999'].append(float(q >= 0.999))
        for m in methods:
            covs = np.array(rec[m]['cov'])
            rows.append(dict(n=n, method=m, mean_cov=covs.mean(), p_valid=(covs >= 1 - alpha).mean(),
                             mean_fpr=np.mean(rec[m]['fpr']), q_eq1=np.mean(rec[m]['qeq1']), q_ge999=np.mean(rec[m]['q999'])))
        print(f"  n={n:5d} | " + " | ".join(
            f"{lbl}:{np.mean(rec[m]['fpr']):.3f}(q=1:{np.mean(rec[m]['qeq1'])*100:4.0f}%,pv:{(np.array(rec[m]['cov'])>=0.9).mean():.2f})"
            for lbl, m in [('Naive','NaiveMondrian'),('Alg1','Sesia2024_Alg1'),('Alg8','Sesia2024_Alg8'),('SeqOpt','SeqDIM_Opt'),('EstPi','SeqDIM_EstPi')]
        ))
    pd.DataFrame(rows).to_csv(f'{OUT_DIR}/rev2_n_scaling.csv', index=False)


def exp3_k3_honest():
    print("\n" + "=" * 82)
    print("REV 3: K=3 COUNTEREXAMPLE (HONEST ORACLE + FPR REPORTING, 400 TRIALS)")
    print("=" * 82)
    rng = np.random.default_rng(703)
    P_joint = np.array([[0.275, 0.225, 0.0], [0.0625, 0.0, 0.4375]])
    pi_k3 = P_joint.sum(0)
    T_k3 = np.array([[1.0, 0.0, 0.0], [0.8, 0.2, 0.0], [0.0, 0.0, 1.0]])
    pt_k3 = pi_k3 @ T_k3
    W_k3 = (pi_k3[:, None] * T_k3).T / pt_k3[:, None]
    Winv_k3 = np.linalg.inv(W_k3)
    alpha, delta, n = 0.14, 0.05, 8000
    flat_p = P_joint.ravel()
    rec = {m: dict(cov=[], fpr=[], q_ge855=[]) for m in ['OracleClean', 'NaiveMondrian', 'Sesia2024_Alg1', 'Sesia2024_Alg8', 'SeqDIM_Opt']}
    grid = np.array([1.0, 0.90, 0.50, 0.40])
    for _ in range(400):
        idx = rng.choice(6, size=n, p=flat_p)
        reg = idx // 3; y = idx % 3
        yt = np.array([rng.choice(3, p=T_k3[yi]) for yi in y])
        s1 = np.where(reg == 0, rng.uniform(0.43, 0.47, n), rng.uniform(0.855, 0.895, n))
        # OracleClean
        sc = np.sort(s1[y == 0]); nc = len(sc)
        kc = int(np.ceil((nc + 1) * (1 - alpha)))
        q_oc = 1.0 if kc > nc else float(sc[kc - 1])
        # NaiveMondrian
        s_by_k = [np.sort(s1[yt == k]) for k in range(3)]
        n0 = len(s_by_k[0]); kn = int(np.ceil((n0 + 1) * (1 - alpha)))
        q_nm = 1.0 if kn > n0 else float(s_by_k[0][kn - 1])
        # Real Sesia Alg1 & Alg8 (single class 0 budget delta)
        q_a1 = sesia_calibrate_class(s_by_k, 0, 3, Winv_k3[0], alpha, mode='alg1')
        q_a8 = sesia_calibrate_class(s_by_k, 0, 3, Winv_k3[0], alpha, mode='alg8', gamma=delta)
        # SeqDIM_Opt
        ns = [len(a) for a in s_by_k]
        ds = opt_delta_split(Winv_k3[0], ns, delta)
        q_sq = 1.0
        for t in grid:
            lb = 0.0
            for k in range(3):
                ak = Winv_k3[0, k]
                if abs(ak) < 1e-12:
                    continue
                sk = int(np.sum(s_by_k[k] <= t))
                lb += ak * (cp_lower(sk, ns[k], ds[k]) if ak > 0 else cp_upper(sk, ns[k], ds[k]))
            if lb >= 1.0 - alpha:
                q_sq = float(t)
            else:
                break
        for m, q in [('OracleClean', q_oc), ('NaiveMondrian', q_nm), ('Sesia2024_Alg1', q_a1), ('Sesia2024_Alg8', q_a8), ('SeqDIM_Opt', q_sq)]:
            # Exact population cov and FPR (wrong classes = Y in {1,2}, total prob 0.225+0.4375=0.6625)
            if q < 0.855:
                cov = 0.275 / 0.3375
                fpr = 0.225 / 0.6625  # all of class 2 (R0) gets included!
            else:
                cov = 1.0
                fpr = 1.0  # all of R0 AND R1 (Y in {1,2}) get included!
            rec[m]['cov'].append(cov)
            rec[m]['fpr'].append(fpr)
            rec[m]['q_ge855'].append(float(q >= 0.855))
    rows = []
    for m in rec:
        rows.append(dict(method=m, mean_cov=np.mean(rec[m]['cov']), p_valid=(np.array(rec[m]['cov'])>=0.86).mean(),
                         mean_fpr=np.mean(rec[m]['fpr']), frac_all_incl=np.mean(rec[m]['q_ge855'])))
    df = pd.DataFrame(rows)
    df.to_csv(f'{OUT_DIR}/rev3_k3_honest.csv', index=False)
    print(df.round(4).to_string(index=False))


def exp4_openml_real_sesia():
    print("\n" + "=" * 82)
    print("REV 4: 8 REAL OPENML BENCHMARKS WITH REAL SESIA ALG 1 & ALG 8 (XGBoost, W11=0.857)")
    print("  NOTE: Exact Theorem 1 wrong-class floor = 1 - 0.10/(1-0.85714) = 0.300!")
    print("=" * 82)
    suite = load_openml_suite()
    alpha, delta, eta1 = 0.10, 0.05, 0.05
    methods = ['OracleClean', 'Marginal', 'NaiveMondrian', 'Sesia2024_Alg1', 'Sesia2024_Alg8', 'SeqDIM_Opt', 'SeqDIM_EstPi', 'SeqDIM_PartID']
    rows = []
    for nm, did, X_df, y, num_cols, cat_cols in suite:
        rng = np.random.default_rng(400 + did)
        n = len(y); pi1 = float(y.mean()); pi0 = 1.0 - pi1
        eta0_star = (alpha / (1.0 - alpha)) * (pi1 / pi0) * (1.0 - eta1)
        eta0 = min(0.15, 1.5 * eta0_star)
        pt1 = pi0 * eta0 + pi1 * (1.0 - eta1)
        W11 = pi1 * (1.0 - eta1) / pt1
        pre = ColumnTransformer([
            ('num', StandardScaler(), num_cols),
            ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), cat_cols),
        ])
        rec = {m: dict(cov=[], fpr=[], qeq1=[], q999=[]) for m in methods}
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
            s1_ca, s0_ca, s1_te = 1.0 - p_ca, p_ca, 1.0 - p_te
            y_ca, y_te = y[ca], y[te]
            flip = np.where(y_ca == 1, rng.random(nc) < eta1, rng.random(nc) < eta0)
            yt_ca = np.where(flip, 1 - y_ca, y_ca)
            sy = np.where(yt_ca == 1, s1_ca, s0_ca)
            km = int(np.ceil((nc + 1) * (1.0 - alpha)))
            q_marg = float(np.sort(sy)[min(nc - 1, km - 1)])
            qs = calibrate_binary_revised(s1_ca, yt_ca, s1_ca[y_ca == 1], nc, eta0, pt1,
                                          alpha=alpha, delta=delta, eta0_box=(0.7 * eta0, 1.3 * eta0))
            qs['Marginal'] = q_marg
            t1, t0 = (y_te == 1), (y_te == 0)
            for m in methods:
                q = qs[m]
                rec[m]['cov'].append(float(np.mean(s1_te[t1] <= q)))
                rec[m]['fpr'].append(float(np.mean(s1_te[t0] <= q)))
                rec[m]['qeq1'].append(float(q >= 1.0 - 1e-12))
                rec[m]['q999'].append(float(q >= 0.999))
        for m in methods:
            covs = np.array(rec[m]['cov'])
            rows.append(dict(dataset=nm, n=n, n_cal=int(0.45*n), pi1=pi1, eta0=eta0, W11=W11, method=m,
                             mean_cov=covs.mean(), p_valid=(covs >= 0.90).mean(),
                             mean_fpr=np.mean(rec[m]['fpr']), q_eq1=np.mean(rec[m]['qeq1']), q_ge999=np.mean(rec[m]['q999'])))
        print(f"  {nm:13s} | Naive {np.mean(rec['NaiveMondrian']['fpr']):.3f} (q=1:{np.mean(rec['NaiveMondrian']['qeq1'])*100:3.0f}%) "
              f"| Alg1 {np.mean(rec['Sesia2024_Alg1']['fpr']):.3f} (q=1:{np.mean(rec['Sesia2024_Alg1']['qeq1'])*100:3.0f}%,c:{np.mean(rec['Sesia2024_Alg1']['cov']):.3f}) "
              f"| Alg8 {np.mean(rec['Sesia2024_Alg8']['fpr']):.3f} (q=1:{np.mean(rec['Sesia2024_Alg8']['qeq1'])*100:3.0f}%,c:{np.mean(rec['Sesia2024_Alg8']['cov']):.3f}) "
              f"| SeqOpt {np.mean(rec['SeqDIM_Opt']['fpr']):.3f} (q=1:{np.mean(rec['SeqDIM_Opt']['qeq1'])*100:3.0f}%,c:{np.mean(rec['SeqDIM_Opt']['cov']):.3f})")
    df = pd.DataFrame(rows)
    df.to_csv(f'{OUT_DIR}/rev4_openml_real_sesia.csv', index=False)
    print("\n--- Mean across 8 OpenML sets ---")
    print(df.groupby('method')[['mean_cov', 'p_valid', 'mean_fpr', 'q_eq1', 'q_ge999']].mean().round(4).to_string())


def exp4b_satimage_and_exp5_cifar10h():
    print("\n" + "=" * 82)
    print("REV 4B: K=6 SATIMAGE PER-CLASS COVERAGE & REAL SESIA ALG 1 / ALG 8 (20 splits)")
    print("=" * 82)
    d = fetch_openml(data_id=182, as_frame=True, parser='auto')
    X_s = d.data.copy()
    labels_s = sorted(d.target.astype(str).unique())
    lmap = {lb: i for i, lb in enumerate(labels_s)}
    y_s = d.target.astype(str).map(lmap).to_numpy()
    K = len(labels_s)
    T = np.full((K, K), 0.04 / (K - 1)); np.fill_diagonal(T, 0.96)
    T[2, :] = 0.0; T[2, 2] = 0.72; T[2, 3] = 0.25; T[2, 1] = 0.03
    pi_s = np.array([(y_s == k).mean() for k in range(K)])
    pt_s = pi_s @ T
    W_s = (pi_s[:, None] * T).T / pt_s[:, None]
    Winv_s = np.linalg.inv(W_s)
    rng = np.random.default_rng(742)
    methods = ['OracleClean', 'NaiveMondrian', 'Sesia2024_Alg1', 'Sesia2024_Alg8', 'SeqDIM_Opt']
    rec = {m: dict(min_cov=[], mean_cov=[], cls3_cov=[], set_size=[], q_eq1=[], q_ge999=[]) for m in methods}
    cls_cov_all = {m: np.zeros(K) for m in methods}
    for si in range(20):
        perm = rng.permutation(len(y_s))
        nt = int(0.35 * len(y_s)); nc = int(0.45 * len(y_s))
        tr, ca, te = perm[:nt], perm[nt:nt + nc], perm[nt + nc:]
        yt_ca = np.array([rng.choice(K, p=T[yi]) for yi in y_s[ca]])
        pipe = Pipeline([('sc', StandardScaler()),
                         ('clf', xgb.XGBClassifier(n_estimators=120, max_depth=4, learning_rate=0.07,
                                                   eval_metric='mlogloss', random_state=42+si, verbosity=0, n_jobs=4))])
        pipe.fit(X_s.iloc[tr], y_s[tr])
        S_ca = 1.0 - pipe.predict_proba(X_s.iloc[ca])
        S_te = 1.0 - pipe.predict_proba(X_s.iloc[te])
        qs = calibrate_multiclass_revised(S_ca, yt_ca, y_s[ca], Winv_s, alpha=0.10, delta=0.05)
        y_te = y_s[te]
        for m, qv in qs.items():
            cov_vec = (S_te[np.arange(len(te)), y_te] <= qv[y_te])
            cc = np.array([cov_vec[y_te == k].mean() for k in range(K)])
            cls_cov_all[m] += cc / 20.0
            rec[m]['min_cov'].append(float(cc.min()))
            rec[m]['mean_cov'].append(float(cc.mean()))
            rec[m]['cls3_cov'].append(float(cc[3]))
            rec[m]['set_size'].append(float((S_te <= qv[None, :]).sum(1).mean()))
            rec[m]['q_eq1'].append(float((qv >= 1.0 - 1e-12).mean()))
            rec[m]['q_ge999'].append(float((qv >= 0.999).mean()))
    rows_sat = []
    for m in methods:
        rows_sat.append(dict(method=m, min_cls_cov=np.mean(rec[m]['min_cov']), mean_cls_cov=np.mean(rec[m]['mean_cov']),
                             cls3_cov=np.mean(rec[m]['cls3_cov']), worst_avg_cls=float(cls_cov_all[m].min()),
                             mean_set_size=np.mean(rec[m]['set_size']), q_eq1=np.mean(rec[m]['q_eq1']),
                             q_ge999=np.mean(rec[m]['q_ge999'])))
    df_sat = pd.DataFrame(rows_sat)
    df_sat.to_csv(f'{OUT_DIR}/rev4b_satimage_k6.csv', index=False)
    print(df_sat.round(4).to_string(index=False))
    print("Per-class mean cov (classes 0..5, class 3 has W_33=0.616):")
    for m in methods:
        print(f"  {m:15s}: {np.round(cls_cov_all[m], 4)}")

    print("\n" + "=" * 82)
    print("REV 5: K=10 CIFAR-10H REAL HUMAN VOTES WITH REAL SESIA ALG 1 & ALG 8 (30 splits)")
    print("=" * 82)
    c10h = np.load(os.path.join(REAL_DIR, 'cifar10h-counts.npy'))
    orig = np.load(os.path.join(REAL_DIR, 'cifar10_orig.npy')).astype(int)
    pyx = np.load(os.path.join(REAL_DIR, 'cifar10_pyx.npy'))
    p_human = c10h / c10h.sum(1, keepdims=True)
    T_pop = np.array([p_human[orig == k].mean(0) for k in range(10)])
    pi_pop = np.array([(orig == k).mean() for k in range(10)])
    pt_pop = pi_pop @ T_pop
    W_pop = (pi_pop[:, None] * T_pop).T / pt_pop[:, None]
    Winv_pop = np.linalg.inv(W_pop)
    rows_c10 = []
    for alpha in [0.10, 0.05]:
        for score_name in ['1-p', 'APS']:
            rec = {m: dict(min_cov=[], mean_cov=[], sz=[], q_eq1=[], q_ge999=[]) for m in methods}
            cls_cov = {m: np.zeros(10) for m in methods}
            for si in range(30):
                perm = rng.permutation(len(orig))
                ca, te = perm[:5000], perm[5000:]
                yt_ca = sample_human_votes(c10h[ca], rng)
                if score_name == '1-p':
                    S_ca, S_te = 1.0 - pyx[ca], 1.0 - pyx[te]
                else:
                    S_ca, S_te = aps_scores(pyx[ca], rng), aps_scores(pyx[te], rng)
                qs = calibrate_multiclass_revised(S_ca, yt_ca, orig[ca], Winv_pop, alpha=alpha, delta=0.05)
                y_te = orig[te]
                for m, qv in qs.items():
                    cov_vec = (S_te[np.arange(len(te)), y_te] <= qv[y_te])
                    cc = np.array([cov_vec[y_te == k].mean() for k in range(10)])
                    cls_cov[m] += cc / 30.0
                    rec[m]['min_cov'].append(float(cc.min()))
                    rec[m]['mean_cov'].append(float(cc.mean()))
                    rec[m]['sz'].append(float((S_te <= qv[None, :]).sum(1).mean()))
                    rec[m]['q_eq1'].append(float((qv >= 1.0 - 1e-12).mean()))
                    rec[m]['q_ge999'].append(float((qv >= 0.999).mean()))
            for m in methods:
                rows_c10.append(dict(alpha=alpha, score=score_name, method=m,
                                     worst_avg_cls=float(cls_cov[m].min()),
                                     mean_cls_cov=np.mean(rec[m]['mean_cov']),
                                     mean_set_size=np.mean(rec[m]['sz']),
                                     q_eq1=np.mean(rec[m]['q_eq1']),
                                     q_ge999=np.mean(rec[m]['q_ge999'])))
            print(f"  a={alpha:.2f} {score_name:3s} | " + " | ".join(
                f"{lbl}:sz={np.mean(rec[m]['sz']):.2f}(q=1:{np.mean(rec[m]['q_eq1'])*100:4.1f}%,wavg={cls_cov[m].min():.3f})"
                for lbl, m in [('Naive','NaiveMondrian'),('Alg1','Sesia2024_Alg1'),('Alg8','Sesia2024_Alg8'),('SeqOpt','SeqDIM_Opt')]
            ))
    pd.DataFrame(rows_c10).to_csv(f'{OUT_DIR}/rev5_cifar10h_k10.csv', index=False)


def exp6_48_cells_real_sesia():
    print("\n" + "=" * 82)
    print("REV 6: 48 CELLS (8 OPENML x 3 MODELS x 2 SCORES) WITH REAL SESIA ALG 1 & ALG 8")
    print("=" * 82)
    suite = load_openml_suite()
    alpha, delta, eta1 = 0.10, 0.05, 0.05
    def make_clf(family, seed):
        if family == 'LogReg':
            return LogisticRegression(max_iter=500, C=1.0, random_state=seed)
        elif family == 'MLP':
            return MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=150, early_stopping=True, random_state=seed)
        return xgb.XGBClassifier(n_estimators=120, max_depth=4, learning_rate=0.07,
                                 eval_metric='logloss', random_state=seed, verbosity=0, n_jobs=4)
    methods = ['OracleClean', 'NaiveMondrian', 'Sesia2024_Alg1', 'Sesia2024_Alg8', 'SeqDIM_Opt']
    rows = []
    for nm, did, X_df, y, num_cols, cat_cols in suite:
        rng = np.random.default_rng(600 + did)
        n = len(y); pi1 = float(y.mean()); pi0 = 1.0 - pi1
        eta0_star = (alpha / (1.0 - alpha)) * (pi1 / pi0) * (1.0 - eta1)
        eta0 = min(0.15, 1.5 * eta0_star)
        pt1 = pi0 * eta0 + pi1 * (1.0 - eta1)
        pre = ColumnTransformer([
            ('num', StandardScaler(), num_cols),
            ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), cat_cols),
        ])
        splits = []
        for si in range(20):
            perm = rng.permutation(n)
            nt = int(0.35 * n); nc = int(0.45 * n)
            tr, ca, te = perm[:nt], perm[nt:nt + nc], perm[nt + nc:]
            flip = np.where(y[ca] == 1, rng.random(nc) < eta1, rng.random(nc) < eta0)
            splits.append((si, tr, ca, te, np.where(flip, 1 - y[ca], y[ca])))
        for family in ['XGBoost', 'LogReg', 'MLP']:
            res = {sc: {m: dict(cov=[], fpr=[], qeq1=[], q999=[]) for m in methods} for sc in ['1-p', 'APS']}
            for si, tr, ca, te, yt_ca in splits:
                pipe = Pipeline([('pre', pre), ('clf', make_clf(family, 42 + si))])
                pipe.fit(X_df.iloc[tr], y[tr])
                P_ca = pipe.predict_proba(X_df.iloc[ca])
                P_te = pipe.predict_proba(X_df.iloc[te])
                y_ca, y_te = y[ca], y[te]
                t1, t0 = (y_te == 1), (y_te == 0)
                s_aps_ca, s_aps_te = aps_scores(P_ca, rng), aps_scores(P_te, rng)
                for sc_name, s1_ca, s1_te in [('1-p', 1.0 - P_ca[:, 1], 1.0 - P_te[:, 1]),
                                              ('APS', s_aps_ca[:, 1], s_aps_te[:, 1])]:
                    qs = calibrate_binary_revised(s1_ca, yt_ca, s1_ca[y_ca == 1], len(ca), eta0, pt1, alpha=alpha, delta=delta)
                    for m in methods:
                        q = qs[m]
                        res[sc_name][m]['cov'].append(float(np.mean(s1_te[t1] <= q)))
                        res[sc_name][m]['fpr'].append(float(np.mean(s1_te[t0] <= q)))
                        res[sc_name][m]['qeq1'].append(float(q >= 1.0 - 1e-12))
                        res[sc_name][m]['q999'].append(float(q >= 0.999))
            for sc_name in ['1-p', 'APS']:
                for m in methods:
                    rows.append(dict(dataset=nm, model=family, score=sc_name, method=m,
                                     mean_cov=np.mean(res[sc_name][m]['cov']),
                                     mean_fpr=np.mean(res[sc_name][m]['fpr']),
                                     q_eq1=np.mean(res[sc_name][m]['qeq1']),
                                     q_ge999=np.mean(res[sc_name][m]['q999'])))
        print(f"  done {nm}")
    df = pd.DataFrame(rows)
    df.to_csv(f'{OUT_DIR}/rev6_48cells_real_sesia.csv', index=False)
    print("\n--- Mean across 8 OpenML sets by (Model, Score, Method) ---")
    print(df.groupby(['model', 'score', 'method'])[['mean_cov', 'mean_fpr', 'q_eq1', 'q_ge999']].mean().round(4).to_string())
    for ref_m in ['Sesia2024_Alg1', 'Sesia2024_Alg8']:
        pf = df.pivot_table(index=['dataset','model','score'], columns='method', values='mean_fpr')
        pq = df.pivot_table(index=['dataset','model','score'], columns='method', values='q_eq1')
        print(f"\nSeqDIM_Opt vs {ref_m} (48 cells):")
        print(f"  FPR: strict_win={(pf['SeqDIM_Opt']<pf[ref_m]).sum()}, tie={(pf['SeqDIM_Opt']==pf[ref_m]).sum()}, loss={(pf['SeqDIM_Opt']>pf[ref_m]).sum()}")
        print(f"  q=1: strict_win={(pq['SeqDIM_Opt']<pq[ref_m]).sum()}, tie={(pq['SeqDIM_Opt']==pq[ref_m]).sum()}, loss={(pq['SeqDIM_Opt']>pq[ref_m]).sum()}")


if __name__ == '__main__':
    t0 = time.time()
    exp1_thm1_exact_verification()
    exp2_n_scaling_real_sesia()
    exp3_k3_honest()
    exp4_openml_real_sesia()
    exp4b_satimage_and_exp5_cifar10h()
    exp6_48_cells_real_sesia()
    print(f"\nALL REVISED BENCHMARKS COMPLETE in {time.time() - t0:.1f}s")
