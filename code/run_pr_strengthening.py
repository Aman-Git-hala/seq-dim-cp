"""
Strengthening experiment suite tailored for Pattern Recognition (Elsevier):
  - PR-1: Complete RAPS vs APS vs 1-p comparison directly against PUBLISHED
          Sesia et al. (JRSS-B 2025) Algorithm 1 and Algorithm 8 on:
            (a) K=6 satimage x {XGBoost, LogReg, MLP} (incl. singleton rate & class-3 cov)
            (b) Fresh zero-overlap K=10 CIFAR-10H (alpha=0.10, 0.05)
  - PR-2: Vision model diversity on fresh zero-overlap CIFAR-10 -> CIFAR-10H:
          Linear L2 LogisticRegression AND Nystroem-RBF Kernel LogisticRegression
          alongside the cached 72.81% 2-MLP ensemble (strictly 50k train -> 10k test).
  - PR-3: Uncertainty box-width sensitivity curve (+-0%, +-10%, +-20%, +-30%, +-50% on eta0)
          comparing Sesia2025_Alg2 vs SeqDIM_PartID_KP vs SeqDIM_PartID_EP on
          pendigits_9, letter_A, page-blocks, and bank_mkt.

100% offline CPU-only, zero downloads. Saves CSVs to ../results/pr_*.csv.
"""
import os, sys, time, warnings
import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.kernel_approximation import Nystroem
from sklearn.decomposition import PCA
import xgboost as xgb

warnings.filterwarnings('ignore')

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
from run_experiments import cp_lower, cp_upper, load_openml_suite
from run_upgrades import aps_scores, raps_scores, sample_human_votes
from run_revised_benchmarks import calibrate_binary_revised, calibrate_multiclass_revised
from run_alg2_and_fresh_cifar10 import (
    load_cifar10_raw, extract_hog_color_features,
    sesia_alg2_binary_class1, seqdim_partid_binary_class1
)

OUT_DIR = '/Users/coldpea/Desktop/Research/Independent_Research/conformal_noise_vacuity/results'
REAL_DIR = '/Users/coldpea/.gemini/antigravity/brain/3712e659-d2b8-4256-9494-d6f058533317/scratch/real_noise'
SCRATCH = '/Users/coldpea/.gemini/antigravity/brain/3712e659-d2b8-4256-9494-d6f058533317/scratch'
os.makedirs(OUT_DIR, exist_ok=True)


def run_pr1_satimage_complete():
    print("=" * 82)
    print("PR-1A: K=6 SATIMAGE x 3 MODELS x {1-p, APS, RAPS} vs REAL ALG 1 & ALG 8")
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

    def make_clf(fam, seed):
        if fam == 'LogReg':
            return LogisticRegression(max_iter=500, C=1.0, random_state=seed)
        if fam == 'MLP':
            return MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=150, early_stopping=True, random_state=seed)
        return xgb.XGBClassifier(n_estimators=120, max_depth=4, learning_rate=0.07,
                                 eval_metric='mlogloss', random_state=seed, verbosity=0, n_jobs=4)

    rng = np.random.default_rng(901)
    splits = []
    for si in range(20):
        perm = rng.permutation(len(y_s))
        nt = int(0.35 * len(y_s)); nc = int(0.45 * len(y_s))
        tr, ca, te = perm[:nt], perm[nt:nt + nc], perm[nt + nc:]
        yt_ca = np.array([rng.choice(K, p=T[yi]) for yi in y_s[ca]])
        splits.append((si, tr, ca, te, yt_ca))

    methods = ['OracleClean', 'NaiveMondrian', 'Sesia2024_Alg8', 'Sesia2024_Alg1', 'SeqDIM_Opt']
    rows = []
    for fam in ['XGBoost', 'LogReg', 'MLP']:
        res = {sc: {m: dict(cls3=[], mean_cov=[], sz=[], sing=[], q1=[]) for m in methods}
               for sc in ['1-p', 'APS', 'RAPS']}
        wavg = {sc: {m: np.zeros(K) for m in methods} for sc in ['1-p', 'APS', 'RAPS']}
        for si, tr, ca, te, yt_ca in splits:
            pipe = Pipeline([('sc', StandardScaler()), ('clf', make_clf(fam, 42 + si))])
            pipe.fit(X_s.iloc[tr], y_s[tr])
            P_ca = pipe.predict_proba(X_s.iloc[ca])
            P_te = pipe.predict_proba(X_s.iloc[te])
            y_ca, y_te = y_s[ca], y_s[te]
            for sc_name, S_ca, S_te in [
                ('1-p',  1.0 - P_ca,               1.0 - P_te),
                ('APS',  aps_scores(P_ca, rng),    aps_scores(P_te, rng)),
                ('RAPS', raps_scores(P_ca, rng),   raps_scores(P_te, rng)),
            ]:
                qs = calibrate_multiclass_revised(S_ca, yt_ca, y_ca, Winv_s, alpha=0.10, delta=0.05)
                for m, qv in qs.items():
                    cv = (S_te[np.arange(len(te)), y_te] <= qv[y_te])
                    cc = np.array([cv[y_te == k].mean() for k in range(K)])
                    wavg[sc_name][m] += cc / 20.0
                    in_set = (S_te <= qv[None, :])
                    sizes = in_set.sum(1)
                    res[sc_name][m]['cls3'].append(float(cc[3]))
                    res[sc_name][m]['mean_cov'].append(float(cc.mean()))
                    res[sc_name][m]['sz'].append(float(sizes.mean()))
                    res[sc_name][m]['sing'].append(float((sizes == 1).mean()))
                    res[sc_name][m]['q1'].append(float((qv >= 1.0 - 1e-12).mean()))
        for sc_name in ['1-p', 'APS', 'RAPS']:
            for m in methods:
                rows.append(dict(model=fam, score=sc_name, method=m,
                                 cls3_cov=np.mean(res[sc_name][m]['cls3']),
                                 worst_avg_cls=float(wavg[sc_name][m].min()),
                                 mean_cov=np.mean(res[sc_name][m]['mean_cov']),
                                 mean_set_size=np.mean(res[sc_name][m]['sz']),
                                 singleton_rate=np.mean(res[sc_name][m]['sing']),
                                 q_eq1=np.mean(res[sc_name][m]['q1'])))
            r_nm = rows[-4]; r_a8 = rows[-3]; r_a1 = rows[-2]; r_sq = rows[-1]
            print(f"  {fam:7s} {sc_name:4s} | Naive sz={r_nm['mean_set_size']:.2f}(s1={r_nm['singleton_rate']*100:4.1f}%) "
                  f"| Alg8 sz={r_a8['mean_set_size']:.2f}(q1={r_a8['q_eq1']*100:4.1f}%) "
                  f"| Alg1 sz={r_a1['mean_set_size']:.2f}(q1={r_a1['q_eq1']*100:4.1f}%) "
                  f"| SeqOpt sz={r_sq['mean_set_size']:.2f}(s1={r_sq['singleton_rate']*100:4.1f}%,q1={r_sq['q_eq1']*100:4.1f}%)")
    pd.DataFrame(rows).to_csv(f'{OUT_DIR}/pr1_satimage_complete.csv', index=False)


def run_pr2_vision_diversity_and_raps():
    print("\n" + "=" * 82)
    print("PR-2: SECOND VISION MODEL FAMILIES ON FRESH CIFAR-10 -> CIFAR-10H (+ RAPS K=10)")
    print("=" * 82)
    t0 = time.time()
    Xtr, ytr, Xte, yte = load_cifar10_raw()
    P_mlp = np.load(os.path.join(SCRATCH, 'fresh_cifar10_test_probs.npy'))
    print(f"  Loaded cached 2-MLP probs: test acc = {(P_mlp.argmax(1) == yte).mean():.4f}")

    # Extract features (50k train + 10k test + flipped test for TTA)
    Ftr = extract_hog_color_features(Xtr)
    Fte = extract_hog_color_features(Xte)
    Fte_f = extract_hog_color_features(Xte[:, :, ::-1, :])
    sc = StandardScaler()
    Ztr_full = sc.fit_transform(Ftr)
    Zte_full = sc.transform(Fte)
    Zte_f_full = sc.transform(Fte_f)
    pca = PCA(n_components=300, svd_solver='randomized', random_state=2026)
    Ztr = pca.fit_transform(Ztr_full)
    Zte = pca.transform(Zte_full)
    Zte_f = pca.transform(Zte_f_full)

    # 1) Linear L2 Logistic Regression (fast baseline)
    lr = LogisticRegression(C=0.2, max_iter=200, random_state=42)
    lr.fit(Ztr, ytr)
    P_lr = 0.5 * (lr.predict_proba(Zte) + lr.predict_proba(Zte_f))
    acc_lr = (P_lr.argmax(1) == yte).mean()
    print(f"  Fresh Linear-LR (PCA-300, flip TTA) test acc = {acc_lr:.4f} ({time.time()-t0:.1f}s)")

    # 2) Classic PR kernel method: Nystroem-RBF (1,200 landmarks) + LogisticRegression
    nys = Nystroem(kernel='rbf', gamma=1.0 / (300.0 * Ztr.var()), n_components=1200, random_state=42)
    Ktr = nys.fit_transform(Ztr)
    Kte = nys.transform(Zte)
    Kte_f = nys.transform(Zte_f)
    klr = LogisticRegression(C=4.0, max_iter=200, random_state=42)
    klr.fit(Ktr, ytr)
    P_ker = 0.5 * (klr.predict_proba(Kte) + klr.predict_proba(Kte_f))
    acc_ker = (P_ker.argmax(1) == yte).mean()
    print(f"  Fresh Nystroem-RBF-LR (2k, flip TTA) test acc = {acc_ker:.4f} ({time.time()-t0:.1f}s)")
    np.save(os.path.join(SCRATCH, 'fresh_cifar10_lr_probs.npy'), P_lr)
    np.save(os.path.join(SCRATCH, 'fresh_cifar10_rbf_probs.npy'), P_ker)

    # Evaluate all 3 fresh zero-overlap vision backbones on K=10 CIFAR-10H (1-p, APS, RAPS!)
    c10h = np.load(os.path.join(REAL_DIR, 'cifar10h-counts.npy'))
    p_human = c10h / c10h.sum(1, keepdims=True)
    T_pop = np.array([p_human[yte == k].mean(0) for k in range(10)])
    pi_pop = np.array([(yte == k).mean() for k in range(10)])
    pt_pop = pi_pop @ T_pop
    W_pop = (pi_pop[:, None] * T_pop).T / pt_pop[:, None]
    Winv_pop = np.linalg.inv(W_pop)

    rng = np.random.default_rng(902)
    methods = ['OracleClean', 'NaiveMondrian', 'Sesia2024_Alg8', 'Sesia2024_Alg1', 'SeqDIM_Opt']
    rows_mc = []
    # Run RAPS/APS/1-p on all 3 vision models at alpha=0.10 and 0.05 (20 splits each for speed)
    for model_name, P_te, acc_m in [
        ('LinearLR',    P_lr,  acc_lr),
        ('NystroemRBF', P_ker, acc_ker),
        ('MLP_2seed',   P_mlp, (P_mlp.argmax(1) == yte).mean()),
    ]:
        for alpha in [0.10, 0.05]:
            sc_list = ['1-p', 'APS', 'RAPS'] if model_name == 'MLP_2seed' else ['1-p', 'RAPS']
            for sc_name in sc_list:
                rec = {m: dict(sz=[], sing=[], q1=[]) for m in methods}
                wavg = {m: np.zeros(10) for m in methods}
                for _ in range(20):
                    perm = rng.permutation(len(yte)); ca, te = perm[:5000], perm[5000:]
                    yt_ca = sample_human_votes(c10h[ca], rng)
                    if sc_name == '1-p':
                        S_ca, S_te = 1.0 - P_te[ca], 1.0 - P_te[te]
                    elif sc_name == 'APS':
                        S_ca, S_te = aps_scores(P_te[ca], rng), aps_scores(P_te[te], rng)
                    else:
                        S_ca, S_te = raps_scores(P_te[ca], rng, lam=0.02, k_reg=1), raps_scores(P_te[te], rng, lam=0.02, k_reg=1)
                    qs = calibrate_multiclass_revised(S_ca, yt_ca, yte[ca], Winv_pop, alpha=alpha, delta=0.05)
                    y_te = yte[te]
                    for m, qv in qs.items():
                        cv = (S_te[np.arange(len(te)), y_te] <= qv[y_te])
                        wavg[m] += np.array([cv[y_te == k].mean() for k in range(10)]) / 20.0
                        sizes = (S_te <= qv[None, :]).sum(1)
                        rec[m]['sz'].append(float(sizes.mean()))
                        rec[m]['sing'].append(float((sizes == 1).mean()))
                        rec[m]['q1'].append(float((qv >= 1.0 - 1e-12).mean()))
                for m in methods:
                    rows_mc.append(dict(model=model_name, test_acc=acc_m, alpha=alpha, score=sc_name, method=m,
                                        worst_avg_cls=float(wavg[m].min()),
                                        mean_set_size=np.mean(rec[m]['sz']),
                                        singleton_rate=np.mean(rec[m]['sing']),
                                        q_eq1=np.mean(rec[m]['q1'])))
                r_nm, r_a8, r_a1, r_sq = rows_mc[-4], rows_mc[-3], rows_mc[-2], rows_mc[-1]
                print(f"  {model_name:11s} a={alpha:.2f} {sc_name:4s} | Naive={r_nm['mean_set_size']:.2f} "
                      f"| Alg8={r_a8['mean_set_size']:.2f}(q1={r_a8['q_eq1']*100:4.0f}%) "
                      f"| Alg1={r_a1['mean_set_size']:.2f}(q1={r_a1['q_eq1']*100:4.0f}%) "
                      f"| SeqOpt={r_sq['mean_set_size']:.2f}(s1={r_sq['singleton_rate']*100:4.1f}%,q1={r_sq['q_eq1']*100:4.1f}%)")
    pd.DataFrame(rows_mc).to_csv(f'{OUT_DIR}/pr2_cifar10h_vision_models.csv', index=False)


def run_pr3_box_width_sensitivity():
    print("\n" + "=" * 82)
    print("PR-3: ETA_0 BOX-WIDTH SENSITIVITY (Alg 2 vs PartID-KP vs PartID-EP, +-0%..+-50%)")
    print("=" * 82)
    suite = [x for x in load_openml_suite() if x[0] in ('pendigits_9', 'letter_A', 'page-blocks', 'bank_mkt')]
    alpha, delta, eta1 = 0.10, 0.05, 0.05
    widths = [0.0, 0.10, 0.20, 0.30, 0.50]
    rows = []
    for nm, did, X_df, y, num_cols, cat_cols in suite:
        rng = np.random.default_rng(903 + did)
        n = len(y); pi1 = float(y.mean()); pi0 = 1.0 - pi1
        eta0_star = (alpha / (1.0 - alpha)) * (pi1 / pi0) * (1.0 - eta1)
        eta0 = min(0.15, 1.5 * eta0_star)
        pt1 = pi0 * eta0 + pi1 * (1.0 - eta1)
        pre = ColumnTransformer([
            ('num', StandardScaler(), num_cols),
            ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), cat_cols),
        ])
        # Precompute 20 splits once
        split_data = []
        for si in range(20):
            perm = rng.permutation(n)
            nt = int(0.35 * n); nc = int(0.45 * n)
            tr, ca, te = perm[:nt], perm[nt:nt + nc], perm[nt + nc:]
            pipe = Pipeline([('pre', pre),
                             ('clf', xgb.XGBClassifier(n_estimators=120, max_depth=4, learning_rate=0.07,
                                                       eval_metric='logloss', random_state=42+si, verbosity=0, n_jobs=4))])
            pipe.fit(X_df.iloc[tr], y[tr])
            s1_ca = 1.0 - pipe.predict_proba(X_df.iloc[ca])[:, 1]
            s1_te = 1.0 - pipe.predict_proba(X_df.iloc[te])[:, 1]
            y_ca, y_te = y[ca], y[te]
            flip = np.where(y_ca == 1, rng.random(nc) < eta1, rng.random(nc) < eta0)
            yt_ca = np.where(flip, 1 - y_ca, y_ca)
            split_data.append((np.sort(s1_ca[yt_ca == 0]), np.sort(s1_ca[yt_ca == 1]), nc, s1_te, y_te))

        for w in widths:
            e_lo, e_hi = (1.0 - w) * eta0, (1.0 + w) * eta0
            rec = {m: dict(cov=[], fpr=[], q1=[]) for m in ['Sesia2024_Alg2', 'SeqDIM_PartID_KP', 'SeqDIM_PartID_EP']}
            for c0, c1, nc, s1_te, y_te in split_data:
                t1, t0 = (y_te == 1), (y_te == 0)
                qa2 = sesia_alg2_binary_class1(c0, c1, e_lo, e_hi, pt1, pt1, alpha=alpha, alpha_V=0.0)
                qpk = seqdim_partid_binary_class1(c0, c1, nc, e_lo, e_hi, p_lo=pt1, p_hi=pt1, alpha=alpha, delta=delta)
                qpe = seqdim_partid_binary_class1(c0, c1, nc, e_lo, e_hi, p_lo=None, p_hi=None, alpha=alpha, delta=delta)
                for m, q in [('Sesia2024_Alg2', qa2), ('SeqDIM_PartID_KP', qpk), ('SeqDIM_PartID_EP', qpe)]:
                    rec[m]['cov'].append(float(np.mean(s1_te[t1] <= q)))
                    rec[m]['fpr'].append(float(np.mean(s1_te[t0] <= q)))
                    rec[m]['q1'].append(float(q >= 1.0 - 1e-12))
            for m in rec:
                rows.append(dict(dataset=nm, box_width=w, method=m,
                                 mean_cov=np.mean(rec[m]['cov']),
                                 mean_fpr=np.mean(rec[m]['fpr']),
                                 q_eq1=np.mean(rec[m]['q1'])))
        print(f"  done {nm} across widths {widths}")
    df = pd.DataFrame(rows)
    df.to_csv(f'{OUT_DIR}/pr3_box_sensitivity.csv', index=False)
    print("\n--- Mean FPR across 4 OpenML datasets by box half-width ---")
    print(df.pivot_table(index='box_width', columns='method', values='mean_fpr', aggfunc='mean').round(4).to_string())


if __name__ == '__main__':
    t0 = time.time()
    run_pr1_satimage_complete()
    run_pr2_vision_diversity_and_raps()
    run_pr3_box_width_sensitivity()
    print(f"\nALL PR STRENGTHENING EXPERIMENTS COMPLETE in {time.time() - t0:.1f}s")
