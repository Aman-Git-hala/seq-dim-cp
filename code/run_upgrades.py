"""
Upgrade experiment suite for conformal_noise_vacuity:
  - Exp 5: Real human label-noise benchmarks using CIFAR-10H (Peterson et al., ICCV 2019)
           paired with verified out-of-sample CIFAR-10 test probabilities from
           cleanlab/label-errors (Northcutt et al., NeurIPS 2021).
           ZERO synthetic flip injection: noisy calibration labels are sampled from
           real human annotator vote distributions.
  - Exp 6: Base-model diversity (LogisticRegression, MLPClassifier, XGBoost) and
           nonconformity-score ablations (1 - p_hat, APS, RAPS) across all 8 OpenML
           imbalanced benchmarks and 6-class satimage.

Completely independent of Research Group/. CPU-only, deterministic seeds.
Saves CSVs to ../results/exp5_*.csv and ../results/exp6_*.csv.
"""
import os, sys, time, warnings
import numpy as np
import pandas as pd
from scipy.stats import beta as beta_dist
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
    cp_lower, cp_upper, dkw_2s, opt_delta_split, opt_delta_2_exact,
    calibrate_binary_class1, load_openml_suite
)

OUT_DIR = '/Users/coldpea/Desktop/Research/Independent_Research/conformal_noise_vacuity/results'
REAL_DIR = '/Users/coldpea/.gemini/antigravity/brain/3712e659-d2b8-4256-9494-d6f058533317/scratch/real_noise'
os.makedirs(OUT_DIR, exist_ok=True)


def aps_scores(probs, rng):
    """Randomized APS nonconformity scores in [0, 1] for all classes (n, K)."""
    n, K = probs.shape
    u = rng.random((n, 1))
    # Sort descending per row with tiny tie-breaking only via exact cumsum:
    # For class l, mass strictly larger than p_l plus ties handled smoothly via randomized U.
    order = np.argsort(-probs, axis=1)
    p_sorted = np.take_along_axis(probs, order, axis=1)
    cs = np.cumsum(p_sorted, axis=1)
    s_sorted = cs - (1.0 - u) * p_sorted
    scores = np.empty_like(probs)
    np.put_along_axis(scores, order, s_sorted, axis=1)
    return np.clip(scores, 0.0, 1.0)


def raps_scores(probs, rng, lam=0.02, k_reg=1):
    """Randomized RAPS scores (Angelopoulos et al., ICLR 2021) rescaled to [0, 1]."""
    n, K = probs.shape
    u = rng.random((n, 1))
    order = np.argsort(-probs, axis=1)
    p_sorted = np.take_along_axis(probs, order, axis=1)
    cs = np.cumsum(p_sorted, axis=1)
    ranks = np.arange(1, K + 1)[None, :]
    pen = lam * np.maximum(0, ranks - k_reg)
    s_sorted = cs - (1.0 - u) * p_sorted + pen
    max_possible = 1.0 + lam * max(0, K - k_reg)
    scores = np.empty_like(probs)
    np.put_along_axis(scores, order, s_sorted / max_possible, axis=1)
    return np.clip(scores, 0.0, 1.0)


def calibrate_multiclass(S_cal, yt_cal, y_cal_clean, W_inv, alpha, delta, grid_size=201,
                         simultaneous=True):
    """
    Calibrate per-class thresholds q_0, ..., q_{K-1} on scores S_cal (n, K) in [0, 1].
    simultaneous=True uses budget delta / K per class (exact simultaneous guarantee).
    """
    n, K = S_cal.shape
    grid = np.linspace(1.0, 0.0, grid_size)
    d_cls = delta / K if simultaneous else delta
    ns = np.array([int((yt_cal == k).sum()) for k in range(K)])
    class_idx = [np.where(yt_cal == k)[0] for k in range(K)]

    out = {m: np.ones(K) for m in ['OracleClean', 'NaiveMondrian', 'SesiaDKW2s', 'SeqDIM_Opt']}

    # Pre-sort scores per (noisy class k, target class l)
    for l in range(K):
        # OracleClean
        sc_clean = np.sort(S_cal[y_cal_clean == l, l])
        nc = len(sc_clean)
        kc = int(np.ceil((nc + 1) * (1.0 - alpha)))
        out['OracleClean'][l] = 1.0 if kc > nc else float(sc_clean[max(0, kc - 1)])

        # NaiveMondrian
        sc_n = np.sort(S_cal[class_idx[l], l])
        nl = len(sc_n)
        kn = int(np.ceil((nl + 1) * (1.0 - alpha)))
        out['NaiveMondrian'][l] = 1.0 if kn > nl else float(sc_n[max(0, kn - 1)])

        # Precompute cumulative counts S_{k, l}(t) along descending grid
        S_kl = np.zeros((K, grid_size), dtype=int)
        ec_kl = np.zeros((K, grid_size), dtype=float)
        for k in range(K):
            arr = np.sort(S_cal[class_idx[k], l])
            cnts = np.searchsorted(arr, grid, side='right')
            S_kl[k] = cnts
            ec_kl[k] = cnts / max(ns[k], 1)

        a = W_inv[l]
        # SesiaDKW2s: uniform two-sided DKW with delta_cls / K per class k
        eps_s = np.array([dkw_2s(ns[k], d_cls / K) for k in range(K)])
        lb_s = a @ ec_kl - np.abs(a) @ eps_s
        bad = np.where(lb_s < 1.0 - alpha)[0]
        out['SesiaDKW2s'][l] = 1.0 if (len(bad) > 0 and bad[0] == 0) else float(grid[bad[0] - 1] if len(bad) > 0 else grid[-1])

        # SeqDIM_Opt: Theorem 4 fixed-sequence exact Clopper-Pearson with data-free optimal delta split
        ds = opt_delta_split(a, ns, d_cls)
        q_seq = 1.0
        for ri, t in enumerate(grid):
            lb = 0.0
            for k in range(K):
                ak = a[k]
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


def sample_human_votes(counts, rng):
    """Sample one real human annotator label per image from CIFAR-10H empirical vote counts."""
    probs = counts / counts.sum(axis=1, keepdims=True)
    cdf = np.cumsum(probs, axis=1)
    cdf[:, -1] = 1.0
    u = rng.random(len(probs))[:, None]
    return (u <= cdf).argmax(axis=1)


def exp5_cifar10h_real_human_noise():
    print("=" * 80)
    print("EXP 5: REAL HUMAN LABEL NOISE (CIFAR-10H, ZERO SYNTHETIC FLIPS)")
    print("=" * 80)
    c10h = np.load(os.path.join(REAL_DIR, 'cifar10h-counts.npy'))
    orig = np.load(os.path.join(REAL_DIR, 'cifar10_orig.npy')).astype(int)
    pyx = np.load(os.path.join(REAL_DIR, 'cifar10_pyx.npy'))
    names = ['airplane', 'auto', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck']
    n_all = len(orig)
    p_human = c10h / c10h.sum(axis=1, keepdims=True)

    # Full-dataset marginal human transition matrix T_true (for diagnostic comparison)
    T_pop = np.zeros((10, 10))
    for k in range(10):
        T_pop[k] = p_human[orig == k].mean(0)
    pi_pop = np.array([(orig == k).mean() for k in range(10)])
    pt_pop = pi_pop @ T_pop
    W_pop = (pi_pop[:, None] * T_pop).T / pt_pop[:, None]
    Winv_pop = np.linalg.inv(W_pop)

    # --- 5A: Binary one-vs-rest ALL 10 classes (natural pi1=0.10, alpha=0.05, 40 splits) ---
    # Also test rare subsampled pi1=0.05 (alpha=0.10) on dog & cat (still 100% real human votes!)
    rng = np.random.default_rng(505)
    rows_bin = []
    configs = [(k, names[k], 0.10, 0.05, 40) for k in range(10)] + \
              [(5, 'dog_rare5', 0.05, 0.10, 40), (3, 'cat_rare5', 0.05, 0.10, 40), (2, 'bird_rare5', 0.05, 0.10, 40)]
    delta = 0.05
    for cls_id, label, pi_target, alpha, n_splits in configs:
        # True marginal binary noise rates for this class from population p_human
        eta0_pop = float(p_human[orig != cls_id, cls_id].mean())
        eta1_pop = float(1.0 - p_human[orig == cls_id, cls_id].mean())
        pt1_pop = (1.0 - pi_target) * eta0_pop + pi_target * (1.0 - eta1_pop)
        W11_pop = pi_target * (1.0 - eta1_pop) / pt1_pop
        eta0_star = (alpha / (1.0 - alpha)) * (pi_target / (1.0 - pi_target)) * (1.0 - eta1_pop)
        methods = ['OracleClean', 'Marginal', 'NaiveMondrian', 'SesiaDKW2s', 'SeqDIM_Opt', 'SeqDIM_EstPi']
        rec = {m: dict(cov=[], fpr=[], vac=[]) for m in methods}
        # Diagnostic: compare real instance-dependent noisy score CDF vs class-conditional mixture prediction at q_clean
        inst_dep_shifts = []

        # Also check audited subset for dog/cat
        for si in range(n_splits):
            if abs(pi_target - 0.10) < 1e-9:
                perm = rng.permutation(n_all)
                ca, te = perm[:5000], perm[5000:]
            else:
                # Stratified subsample of positives to achieve pi_target=0.05 with all 9,000 negatives
                pos_idx = rng.permutation(np.where(orig == cls_id)[0])
                neg_idx = rng.permutation(np.where(orig != cls_id)[0])
                n_pos_keep = int(round(len(neg_idx) * pi_target / (1.0 - pi_target)))
                kept = rng.permutation(np.concatenate([pos_idx[:n_pos_keep], neg_idx]))
                half = len(kept) // 2
                ca, te = kept[:half], kept[half:]

            yt_all_ca = sample_human_votes(c10h[ca], rng)
            yt_ca = (yt_all_ca == cls_id).astype(int)
            y_ca = (orig[ca] == cls_id).astype(int)
            y_te = (orig[te] == cls_id).astype(int)
            s1_ca = 1.0 - pyx[ca, cls_id]
            s0_ca = pyx[ca, cls_id]
            s1_te = 1.0 - pyx[te, cls_id]

            # Measure Theorem 2(3) real human instance-dependence shift:
            # Among Y=1, does keeping Y_tilde=1 shift scores easier (higher CDF) than clean Y=1?
            q_ref = np.quantile(s1_ca[y_ca == 1], 1.0 - alpha)
            clean_cdf = float(np.mean(s1_ca[y_ca == 1] <= q_ref))
            kept_pos_mask = (y_ca == 1) & (yt_ca == 1)
            noisy_kept_cdf = float(np.mean(s1_ca[kept_pos_mask] <= q_ref)) if kept_pos_mask.sum() > 0 else np.nan
            inst_dep_shifts.append(noisy_kept_cdf - clean_cdf)

            # Marginal CP
            sy = np.where(yt_ca == 1, s1_ca, s0_ca)
            km = int(np.ceil((len(ca) + 1) * (1.0 - alpha)))
            q_marg = float(np.sort(sy)[min(len(ca) - 1, km - 1)])

            # Oracle-T uses population human confusion rates (class-conditional assumption test!)
            qs = calibrate_binary_class1(s1_ca, yt_ca, s1_ca[y_ca == 1], len(ca),
                                         eta0=eta0_pop, pt1_known=pt1_pop,
                                         alpha=alpha, delta=delta, grid_size=201)
            qs['Marginal'] = q_marg
            t1, t0 = (y_te == 1), (y_te == 0)
            for m in methods:
                q = qs[m]
                rec[m]['cov'].append(float(np.mean(s1_te[t1] <= q)))
                rec[m]['fpr'].append(float(np.mean(s1_te[t0] <= q)))
                rec[m]['vac'].append(float(q >= 0.999))

        for m in methods:
            covs = np.array(rec[m]['cov'])
            rows_bin.append(dict(
                cls=label, pi1=pi_target, alpha=alpha,
                eta0=eta0_pop, eta1=eta1_pop, eta0_star=eta0_star, W11=W11_pop,
                method=m,
                mean_cov=float(covs.mean()),
                p_valid=float((covs >= 1.0 - alpha).mean()),
                mean_fpr=float(np.mean(rec[m]['fpr'])),
                vac_rate=float(np.mean(rec[m]['vac'])),
                fn_inst_dep_shift=float(np.nanmean(inst_dep_shifts)),
            ))
        nm_c = np.mean(rec['NaiveMondrian']['cov']); nm_v = np.mean(rec['NaiveMondrian']['vac']); nm_f = np.mean(rec['NaiveMondrian']['fpr'])
        se_c = np.mean(rec['SesiaDKW2s']['cov']); se_v = np.mean(rec['SesiaDKW2s']['vac']); se_f = np.mean(rec['SesiaDKW2s']['fpr'])
        sq_c = np.mean(rec['SeqDIM_Opt']['cov']); sq_v = np.mean(rec['SeqDIM_Opt']['vac']); sq_f = np.mean(rec['SeqDIM_Opt']['fpr'])
        sq_pv = (np.array(rec['SeqDIM_Opt']['cov']) >= 1.0 - alpha).mean()
        print(f"  {label:11s} (pi={pi_target:.2f}, a={alpha:.2f}, W11={W11_pop:.3f}, FN-shift={np.nanmean(inst_dep_shifts):+.3f}) | "
              f"Naive cov={nm_c:.3f} fpr={nm_f:.3f} vac={nm_v*100:4.0f}% | "
              f"Sesia cov={se_c:.3f} fpr={se_f:.3f} vac={se_v*100:4.0f}% | "
              f"SeqOpt cov={sq_c:.3f} (pv={sq_pv:.2f}) fpr={sq_f:.3f} vac={sq_v*100:4.0f}%")

    df_bin = pd.DataFrame(rows_bin)
    df_bin.to_csv(os.path.join(OUT_DIR, 'exp5_real_human_noise.csv'), index=False)

    # --- 5B: Full 10-class CIFAR-10H (real human votes, 1-p_hat & APS, alpha=0.05 & 0.10, 30 splits) ---
    print("\n--- Exp 5B: Full K=10 CIFAR-10H Real Human Votes (30 splits, simultaneous delta/K) ---")
    rows_mc = []
    for alpha in [0.10, 0.05]:
        for score_name in ['1-p', 'APS']:
            rec = {m: dict(min_cov=[], mean_cov=[], set_size=[], frac_vac=[], frac_valid_cls=[])
                   for m in ['OracleClean', 'NaiveMondrian', 'SesiaDKW2s', 'SeqDIM_Opt']}
            cls_cov_accum = {m: np.zeros(10) for m in rec}
            for si in range(30):
                perm = rng.permutation(n_all)
                ca, te = perm[:5000], perm[5000:]
                yt_ca = sample_human_votes(c10h[ca], rng)
                if score_name == '1-p':
                    S_ca = 1.0 - pyx[ca]
                    S_te = 1.0 - pyx[te]
                else:
                    S_ca = aps_scores(pyx[ca], rng)
                    S_te = aps_scores(pyx[te], rng)
                qs = calibrate_multiclass(S_ca, yt_ca, orig[ca], Winv_pop, alpha=alpha, delta=0.05, grid_size=201)
                y_te = orig[te]
                for m, qv in qs.items():
                    covered = (S_te[np.arange(len(te)), y_te] <= qv[y_te])
                    cc = np.array([covered[y_te == k].mean() for k in range(10)])
                    cls_cov_accum[m] += cc / 30.0
                    in_set = (S_te <= qv[None, :])
                    rec[m]['min_cov'].append(float(cc.min()))
                    rec[m]['mean_cov'].append(float(cc.mean()))
                    rec[m]['set_size'].append(float(in_set.sum(axis=1).mean()))
                    rec[m]['frac_vac'].append(float((qv >= 0.999).mean()))
                    rec[m]['frac_valid_cls'].append(float((cc >= 1.0 - alpha).mean()))
            for m in rec:
                rows_mc.append(dict(
                    alpha=alpha, score=score_name, method=m,
                    min_cls_cov=float(np.mean(rec[m]['min_cov'])),
                    mean_cls_cov=float(np.mean(rec[m]['mean_cov'])),
                    p_all_valid=float(np.mean(np.array(rec[m]['min_cov']) >= 1.0 - alpha)),
                    mean_set_size=float(np.mean(rec[m]['set_size'])),
                    frac_vac_cls=float(np.mean(rec[m]['frac_vac'])),
                    worst_avg_cls=int(np.argmin(cls_cov_accum[m])),
                    worst_avg_cls_cov=float(cls_cov_accum[m].min()),
                ))
            print(f"  alpha={alpha:.2f}, score={score_name:3s} | "
                  f"Naive min={np.mean(rec['NaiveMondrian']['min_cov']):.3f} sz={np.mean(rec['NaiveMondrian']['set_size']):.2f} vac={np.mean(rec['NaiveMondrian']['frac_vac'])*100:4.1f}% | "
                  f"Sesia min={np.mean(rec['SesiaDKW2s']['min_cov']):.3f} sz={np.mean(rec['SesiaDKW2s']['set_size']):.2f} vac={np.mean(rec['SesiaDKW2s']['frac_vac'])*100:4.1f}% | "
                  f"SeqOpt min={np.mean(rec['SeqDIM_Opt']['min_cov']):.3f} sz={np.mean(rec['SeqDIM_Opt']['set_size']):.2f} vac={np.mean(rec['SeqDIM_Opt']['frac_vac'])*100:4.1f}% p_all={np.mean(np.array(rec['SeqDIM_Opt']['min_cov'])>=1-alpha):.2f}")

    pd.DataFrame(rows_mc).to_csv(os.path.join(OUT_DIR, 'exp5_real_human_noise_mc.csv'), index=False)

    # --- 5C: Audited-eta0 partial-ID test on real human dog_rare5 (pi1=0.05, alpha=0.10, 40 splits) ---
    print("\n--- Exp 5C: Audited-subset eta0 Partial-ID on Real Human dog_rare5 (pi1=0.05, alpha=0.10) ---")
    rows_aud = []
    cls_id = 5
    eta0_true = float(p_human[orig != cls_id, cls_id].mean())
    eta1_true = float(1.0 - p_human[orig == cls_id, cls_id].mean())
    pt1_true = 0.95 * eta0_true + 0.05 * (1.0 - eta1_true)
    # Audit budget m_neg negatives with exact 97.5% Clopper-Pearson upper CI (splitting delta: 0.025 audit, 0.025 CP)
    for m_neg in [500, 1000, 2000]:
        covs, fprs, vacs, cov_mid, ehi_list = [], [], [], [], []
        for si in range(40):
            pos_idx = rng.permutation(np.where(orig == cls_id)[0])
            neg_idx = rng.permutation(np.where(orig != cls_id)[0])
            n_pos_keep = int(round(len(neg_idx) * 0.05 / 0.95))
            kept = rng.permutation(np.concatenate([pos_idx[:n_pos_keep], neg_idx]))
            half = len(kept) // 2
            ca, te = kept[:half], kept[half:]
            yt_ca = (sample_human_votes(c10h[ca], rng) == cls_id).astype(int)
            y_ca = (orig[ca] == cls_id).astype(int)
            y_te = (orig[te] == cls_id).astype(int)
            # Audit m_neg random clean negatives from a separate audit pool (simulate independent audit draw using p_human)
            aud_idx = rng.choice(np.where(orig != cls_id)[0], size=m_neg, replace=False)
            aud_fp = int((sample_human_votes(c10h[aud_idx], rng) == cls_id).sum())
            e_lo = cp_lower(aud_fp, m_neg, 0.0125)
            e_hi = cp_upper(aud_fp, m_neg, 0.0125)
            ehi_list.append(e_hi)
            s1_ca = 1.0 - pyx[ca, cls_id]; s1_te = 1.0 - pyx[te, cls_id]
            qs = calibrate_binary_class1(s1_ca, yt_ca, s1_ca[y_ca == 1], len(ca),
                                         eta0=aud_fp / m_neg, pt1_known=None,
                                         alpha=0.10, delta=0.025, eta0_box=(e_lo, e_hi), grid_size=201)
            qb = qs['SeqDIM_PartID']; qm = qs['SeqDIM_EstPi']
            t1, t0 = (y_te == 1), (y_te == 0)
            covs.append(float(np.mean(s1_te[t1] <= qb)))
            fprs.append(float(np.mean(s1_te[t0] <= qb)))
            vacs.append(float(qb >= 0.999))
            cov_mid.append(float(np.mean(s1_te[t1] <= qm)))
        rows_aud.append(dict(
            m_audit_neg=m_neg, eta0_true=eta0_true, mean_e_hi=float(np.mean(ehi_list)),
            partid_cov=float(np.mean(covs)), partid_p_valid=float((np.array(covs) >= 0.90).mean()),
            partid_fpr=float(np.mean(fprs)), partid_vac=float(np.mean(vacs)),
            plug_cov=float(np.mean(cov_mid)), plug_p_valid=float((np.array(cov_mid) >= 0.90).mean()),
        ))
        print(f"  m_audit={m_neg:4d} (mean e_hi={np.mean(ehi_list)*100:.2f}%, true={eta0_true*100:.2f}%) | "
              f"PlugIn cov={np.mean(cov_mid):.3f} pv={(np.array(cov_mid)>=0.90).mean():.2f} | "
              f"PartID cov={np.mean(covs):.3f} pv={(np.array(covs)>=0.90).mean():.2f} fpr={np.mean(fprs):.3f} vac={np.mean(vacs)*100:4.1f}%")
    pd.DataFrame(rows_aud).to_csv(os.path.join(OUT_DIR, 'exp5_cifar10h_audited.csv'), index=False)


def exp6_model_diversity_and_aps():
    print("\n" + "=" * 80)
    print("EXP 6: MODEL DIVERSITY (LogReg, MLP, XGBoost) & APS SCORE ON 8 OPENML BENCHMARKS")
    print("=" * 80)
    suite = load_openml_suite()
    alpha, delta, eta1 = 0.10, 0.05, 0.05
    rows = []

    def make_clf(family, seed):
        if family == 'LogReg':
            return LogisticRegression(max_iter=500, C=1.0, random_state=seed)
        elif family == 'MLP':
            return MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=150,
                                 early_stopping=True, random_state=seed)
        else:
            return xgb.XGBClassifier(n_estimators=120, max_depth=4, learning_rate=0.07,
                                     eval_metric='logloss', random_state=seed, verbosity=0, n_jobs=4)

    combos = [
        ('XGBoost', '1-p'),
        ('XGBoost', 'APS'),
        ('LogReg',  '1-p'),
        ('LogReg',  'APS'),
        ('MLP',     '1-p'),
        ('MLP',     'APS'),
    ]

    for nm, did, X_df, y, num_cols, cat_cols in suite:
        rng = np.random.default_rng(600 + did)
        n = len(y)
        pi1 = float(y.mean()); pi0 = 1.0 - pi1
        eta0_star = (alpha / (1.0 - alpha)) * (pi1 / pi0) * (1.0 - eta1)
        eta0 = min(0.15, 1.5 * eta0_star)
        pt1 = pi0 * eta0 + pi1 * (1.0 - eta1)
        W11 = pi1 * (1.0 - eta1) / pt1
        pre = ColumnTransformer([
            ('num', StandardScaler(), num_cols),
            ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), cat_cols),
        ])
        methods = ['OracleClean', 'NaiveMondrian', 'SesiaDKW2s', 'SeqDIM_Opt']
        # Store split permutations so all 3 models & 2 scores share identical train/cal/test/noise draws!
        splits = []
        for si in range(20):
            perm = rng.permutation(n)
            nt = int(0.35 * n); nc = int(0.45 * n)
            tr, ca, te = perm[:nt], perm[nt:nt + nc], perm[nt + nc:]
            flip = np.where(y[ca] == 1, rng.random(nc) < eta1, rng.random(nc) < eta0)
            yt_ca = np.where(flip, 1 - y[ca], y[ca])
            splits.append((si, tr, ca, te, yt_ca))

        for family in ['XGBoost', 'LogReg', 'MLP']:
            res_score = {sc: {m: dict(cov=[], fpr=[], vac=[]) for m in methods} for sc in ['1-p', 'APS']}
            for si, tr, ca, te, yt_ca in splits:
                pipe = Pipeline([('pre', pre), ('clf', make_clf(family, 42 + si))])
                pipe.fit(X_df.iloc[tr], y[tr])
                P_ca = pipe.predict_proba(X_df.iloc[ca])
                P_te = pipe.predict_proba(X_df.iloc[te])
                y_ca, y_te = y[ca], y[te]
                t1, t0 = (y_te == 1), (y_te == 0)

                s_aps_ca = aps_scores(P_ca, rng)
                s_aps_te = aps_scores(P_te, rng)

                for sc_name, s1_ca, s1_te in [
                    ('1-p', 1.0 - P_ca[:, 1], 1.0 - P_te[:, 1]),
                    ('APS', s_aps_ca[:, 1],   s_aps_te[:, 1]),
                ]:
                    qs = calibrate_binary_class1(s1_ca, yt_ca, s1_ca[y_ca == 1], len(ca),
                                                 eta0=eta0, pt1_known=pt1,
                                                 alpha=alpha, delta=delta, grid_size=201)
                    for m in methods:
                        q = qs[m]
                        res_score[sc_name][m]['cov'].append(float(np.mean(s1_te[t1] <= q)))
                        res_score[sc_name][m]['fpr'].append(float(np.mean(s1_te[t0] <= q)))
                        res_score[sc_name][m]['vac'].append(float(q >= 0.999))

            for sc_name in ['1-p', 'APS']:
                for m in methods:
                    rows.append(dict(
                        dataset=nm, n=n, pi1=pi1, W11=W11,
                        model=family, score=sc_name, method=m,
                        mean_cov=float(np.mean(res_score[sc_name][m]['cov'])),
                        mean_fpr=float(np.mean(res_score[sc_name][m]['fpr'])),
                        vac_rate=float(np.mean(res_score[sc_name][m]['vac'])),
                    ))
        print(f"  done {nm}")

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT_DIR, 'exp6_model_diversity.csv'), index=False)
    print("\n--- Mean across all 8 OpenML benchmarks by (Model, Score, Method) ---")
    piv = df.groupby(['model', 'score', 'method'])[['mean_cov', 'mean_fpr', 'vac_rate']].mean()
    print(piv.round(4).to_string())

    # Also K=6 satimage with 1-p, APS, and RAPS across XGBoost, LogReg, MLP!
    print("\n--- Exp 6B: K=6 satimage with (Model x {1-p, APS, RAPS}) (20 splits, W_33=0.616) ---")
    d = fetch_openml(data_id=182, as_frame=True, parser='auto')
    X_s = d.data.copy()
    labels_s = sorted(d.target.astype(str).unique())
    lmap = {lb: i for i, lb in enumerate(labels_s)}
    y_s = d.target.astype(str).map(lmap).to_numpy()
    K = len(labels_s)
    T = np.full((K, K), 0.04 / (K - 1))
    np.fill_diagonal(T, 0.96)
    T[2, :] = 0.0; T[2, 2] = 0.72; T[2, 3] = 0.25; T[2, 1] = 0.03
    pi_s = np.array([(y_s == k).mean() for k in range(K)])
    pt_s = pi_s @ T
    W_s = (pi_s[:, None] * T).T / pt_s[:, None]
    Winv_s = np.linalg.inv(W_s)
    print(f"  satimage K={K}, labels={labels_s}, W_33={W_s[3,3]:.4f}")

    rng_s = np.random.default_rng(666)
    n_s = len(y_s)
    splits_s = []
    for si in range(20):
        perm = rng_s.permutation(n_s)
        nt = int(0.35 * n_s); nc = int(0.45 * n_s)
        tr, ca, te = perm[:nt], perm[nt:nt + nc], perm[nt + nc:]
        yt_ca = np.array([rng_s.choice(K, p=T[yi]) for yi in y_s[ca]])
        splits_s.append((si, tr, ca, te, yt_ca))

    rows_smc = []
    for family in ['XGBoost', 'LogReg', 'MLP']:
        res_sc = {sc: {m: dict(min_cov=[], mean_cov=[], set_size=[], frac_vac=[])
                       for m in ['OracleClean', 'NaiveMondrian', 'SesiaDKW2s', 'SeqDIM_Opt']}
                  for sc in ['1-p', 'APS', 'RAPS']}
        for si, tr, ca, te, yt_ca in splits_s:
            pipe = Pipeline([('sc', StandardScaler()), ('clf', make_clf(family, 100 + si))])
            pipe.fit(X_s.iloc[tr], y_s[tr])
            P_ca = pipe.predict_proba(X_s.iloc[ca])
            P_te = pipe.predict_proba(X_s.iloc[te])
            y_ca, y_te = y_s[ca], y_s[te]
            score_pairs = [
                ('1-p',  1.0 - P_ca,                1.0 - P_te),
                ('APS',  aps_scores(P_ca, rng_s),   aps_scores(P_te, rng_s)),
                ('RAPS', raps_scores(P_ca, rng_s),  raps_scores(P_te, rng_s)),
            ]
            for sc_name, S_ca, S_te in score_pairs:
                qs = calibrate_multiclass(S_ca, yt_ca, y_ca, Winv_s, alpha=0.10, delta=0.05, grid_size=201)
                for m, qv in qs.items():
                    cov_vec = (S_te[np.arange(len(te)), y_te] <= qv[y_te])
                    cc = np.array([cov_vec[y_te == k].mean() for k in range(K)])
                    res_sc[sc_name][m]['min_cov'].append(float(cc.min()))
                    res_sc[sc_name][m]['mean_cov'].append(float(cc.mean()))
                    res_sc[sc_name][m]['set_size'].append(float((S_te <= qv[None, :]).sum(axis=1).mean()))
                    res_sc[sc_name][m]['frac_vac'].append(float((qv >= 0.999).mean()))
        for sc_name in ['1-p', 'APS', 'RAPS']:
            for m in ['OracleClean', 'NaiveMondrian', 'SesiaDKW2s', 'SeqDIM_Opt']:
                rows_smc.append(dict(
                    model=family, score=sc_name, method=m,
                    min_cls_cov=float(np.mean(res_sc[sc_name][m]['min_cov'])),
                    mean_cls_cov=float(np.mean(res_sc[sc_name][m]['mean_cov'])),
                    mean_set_size=float(np.mean(res_sc[sc_name][m]['set_size'])),
                    frac_vac_cls=float(np.mean(res_sc[sc_name][m]['frac_vac'])),
                ))
            r_nm = rows_smc[-3]; r_se = rows_smc[-2]; r_sq = rows_smc[-1]
            print(f"  {family:7s} {sc_name:4s} | Naive min={r_nm['min_cls_cov']:.3f} sz={r_nm['mean_set_size']:.2f} | "
                  f"Sesia min={r_se['min_cls_cov']:.3f} sz={r_se['mean_set_size']:.2f} vac={r_se['frac_vac_cls']*100:4.1f}% | "
                  f"SeqOpt min={r_sq['min_cls_cov']:.3f} sz={r_sq['mean_set_size']:.2f} vac={r_sq['frac_vac_cls']*100:4.1f}%")
    pd.DataFrame(rows_smc).to_csv(os.path.join(OUT_DIR, 'exp6_satimage_scores.csv'), index=False)


if __name__ == '__main__':
    t0 = time.time()
    exp5_cifar10h_real_human_noise()
    exp6_model_diversity_and_aps()
    print(f"\nALL UPGRADES COMPLETE in {time.time() - t0:.1f}s")
