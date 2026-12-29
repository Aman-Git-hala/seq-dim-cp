"""
Completes items #2 and #3 for conformal_noise_vacuity:
  - #2: Implements the ACTUAL published bounded-V Algorithm 2 of Sesia, Wang, and Tong
        (JRSS-B 2025, Vol. 87(3):796-815, arXiv:2309.05092v2, Eqs. 20-23) and compares
        it directly against SeqDIM_PartID (Theorem 5) on:
          (a) All 8 imbalanced OpenML benchmarks (+-30% eta0 box, alpha_V = 0)
          (b) Real human CIFAR-10H dog_rare5 with audited negatives (m = 500, 1000, 2000)
  - #3: Trains a FRESH, zero-overlap CIFAR-10 classifier strictly on the 50,000 official
        CIFAR-10 training images (vectorized HOG + spatial color features + MLPClassifier
        with horizontal-flip training augmentation) and evaluates on the 10,000 test images
        paired with real human CIFAR-10H votes (zero cleanlab CV fold sharing!).

Saves outputs to ../results/alg2_*.csv and ../results/fresh_cifar10_*.csv.
"""
import os, sys, time, pickle, warnings
import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.neural_network import MLPClassifier
from sklearn.decomposition import PCA
import xgboost as xgb

warnings.filterwarnings('ignore')

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
from run_experiments import cp_lower, cp_upper, load_openml_suite
from run_upgrades import aps_scores, sample_human_votes
from run_revised_benchmarks import sesia_c, calibrate_binary_revised, calibrate_multiclass_revised

OUT_DIR = '/Users/coldpea/Desktop/Research/Independent_Research/conformal_noise_vacuity/results'
REAL_DIR = '/Users/coldpea/.gemini/antigravity/brain/3712e659-d2b8-4256-9494-d6f058533317/scratch/real_noise'
C10_DIR = '/Users/coldpea/.gemini/antigravity/brain/3712e659-d2b8-4256-9494-d6f058533317/scratch/cifar10_raw/cifar-10-batches-py'
C10_PROB_CACHE = '/Users/coldpea/.gemini/antigravity/brain/3712e659-d2b8-4256-9494-d6f058533317/scratch/fresh_cifar10_test_probs.npy'
os.makedirs(OUT_DIR, exist_ok=True)


def sesia_alg2_binary_class1(s1_c0, s1_c1, e_lo, e_hi, p_lo, p_hi, alpha=0.10, alpha_V=0.0):
    """
    Exact binary (K=2, target class k=1, off-diagonal l=0) implementation of
    Sesia, Wang, and Tong (JRSS-B 2025, arXiv:2309.05092v2) Algorithm 2 (Eqs. 20-23).
    Note: for K=2 there is only one l != k (l=0), so zeta_hat_1 = 0 identically.
    V_{1,0} = -c(eta0, pt1) = -eta0*(1-pt1)/(pt1-eta0) lies in [V_low, V_upp] = [-c_max, -c_min].
    V_bar_upp = |V_low| = c_max (tightest valid upper bound on the box).
    """
    n0, n1 = len(s1_c0), len(s1_c1)
    n_star = min(n0, n1)
    if n1 == 0 or n0 == 0 or p_lo <= e_hi:
        return 1.0

    c_min = e_lo * (1.0 - p_hi) / (p_hi - e_lo)
    c_max = e_hi * (1.0 - p_lo) / (p_lo - e_hi)
    v_upp = -c_min
    v_low = -c_max
    delta_v = v_upp - v_low  # = c_max - c_min >= 0
    v_bar = c_max            # max(|v_low|, |v_upp|)

    # Eq. (21) for K=2, k=1, l=0, zeta_hat_1^upp = 0
    f1 = np.searchsorted(s1_c1, s1_c1, side='right') / n1
    f0 = np.searchsorted(s1_c0, s1_c1, side='right') / n0
    delta_ci = v_upp * (f0 - f1) - delta_v * np.abs(f1 - f0)

    # Eq. (22) for K=2 (|V_upp| + delta_v = c_min + (c_max - c_min) = c_max)
    term_min = min(2.0 * np.sqrt(np.pi / 2.0),
                   1.0 / np.sqrt(n_star) + np.sqrt((np.log(4.0) + np.log(n_star)) / 2.0))
    d_ci = (sesia_c(n1)
            + (2.0 * (abs(v_upp) + delta_v) / np.sqrt(n_star)) * term_min
            + 2.0 * alpha_V * v_bar)

    i_vals = np.arange(1, n1 + 1, dtype=float) / n1
    ok = np.where(i_vals >= 1.0 - alpha - delta_ci + d_ci)[0]
    if len(ok) == 0:
        return 1.0
    return float(s1_c1[ok[0]])


def seqdim_partid_binary_class1(s1_c0, s1_c1, n_total, e_lo, e_hi, p_lo=None, p_hi=None,
                                alpha=0.10, delta=0.05, grid_size=251):
    """Exact Theorem 5 partial-ID corner bound (PAC calibration-conditional at delta).
       If p_lo/p_hi are provided (known pt1 or external CI), uses them directly with 0.85/0.15 split;
       otherwise estimates pt1 via Clopper-Pearson at 0.15*delta."""
    n0, n1 = len(s1_c0), len(s1_c1)
    if p_lo is None or p_hi is None:
        d_pi, d1_e, d0_e = 0.15 * delta, 0.75 * delta, 0.10 * delta
        p_lo = cp_lower(n1, n_total, d_pi)
        p_hi = cp_upper(n1, n_total, d_pi)
    else:
        d1_e, d0_e = 0.85 * delta, 0.15 * delta
    if p_lo <= e_hi:
        return 1.0
    c_min = e_lo * (1.0 - p_hi) / (p_hi - e_lo)
    c_max = e_hi * (1.0 - p_lo) / (p_lo - e_hi)
    grid = np.linspace(1.0, 0.0, grid_size)
    S0 = np.searchsorted(s1_c0, grid, side='right')
    S1 = np.searchsorted(s1_c1, grid, side='right')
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


def load_cifar10_raw():
    def unpickle(fn):
        with open(fn, 'rb') as f:
            return pickle.load(f, encoding='bytes')
    Xtr, ytr = [], []
    for i in range(1, 6):
        d = unpickle(os.path.join(C10_DIR, f'data_batch_{i}'))
        Xtr.append(d[b'data'])
        ytr.extend(d[b'labels'])
    Xtr = np.vstack(Xtr).reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1).astype(np.float32) / 255.0
    ytr = np.array(ytr, dtype=int)
    dt = unpickle(os.path.join(C10_DIR, 'test_batch'))
    Xte = dt[b'data'].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1).astype(np.float32) / 255.0
    yte = np.array(dt[b'labels'], dtype=int)
    return Xtr, ytr, Xte, yte


def extract_hog_color_features(X):
    """Vectorized HOG (4x4 cells, 9 unsigned bins, 2x2 L2-Hys block norm) + opponent-color spatial stats."""
    N = X.shape[0]
    # Luminance + max gradient across RGB channels for sharper edges
    gray = 0.299 * X[..., 0] + 0.587 * X[..., 1] + 0.114 * X[..., 2]
    # Compute central-difference gradients on luminance (N, 32, 32)
    gx = np.zeros_like(gray); gy = np.zeros_like(gray)
    gx[:, :, 1:-1] = gray[:, :, 2:] - gray[:, :, :-2]
    gy[:, 1:-1, :] = gray[:, 2:, :] - gray[:, :-2, :]
    mag = np.sqrt(gx * gx + gy * gy + 1e-12)
    ang = (np.degrees(np.arctan2(gy, gx)) + 180.0) % 180.0  # unsigned [0, 180)
    # Soft bilinear voting into 9 bins over 8x8 grid of 4x4 cells
    nbins = 9; cell = 4; nc = 8
    bin_f = ang / (180.0 / nbins)
    b0 = np.floor(bin_f).astype(int) % nbins
    b1 = (b0 + 1) % nbins
    w1 = bin_f - np.floor(bin_f)
    w0 = 1.0 - w1
    # Reshape into (N, 8, 4, 8, 4) -> transpose (N, 8, 8, 16)
    def to_cells(arr):
        return arr.reshape(N, nc, cell, nc, cell).transpose(0, 1, 3, 2, 4).reshape(N, nc, nc, cell * cell)
    m_c, b0_c, b1_c, w0_c, w1_c = to_cells(mag), to_cells(b0), to_cells(b1), to_cells(w0), to_cells(w1)
    hog = np.zeros((N, nc, nc, nbins), dtype=np.float32)
    for b in range(nbins):
        hog[..., b] = (m_c * w0_c * (b0_c == b)).sum(axis=-1) + (m_c * w1_c * (b1_c == b)).sum(axis=-1)
    # 2x2 overlapping block normalization -> (N, 7, 7, 36)
    blocks = np.concatenate([hog[:, :-1, :-1], hog[:, :-1, 1:], hog[:, 1:, :-1], hog[:, 1:, 1:]], axis=-1)
    norm = np.sqrt((blocks * blocks).sum(axis=-1, keepdims=True) + 1e-6)
    blocks = np.clip(blocks / norm, 0.0, 0.2)
    norm2 = np.sqrt((blocks * blocks).sum(axis=-1, keepdims=True) + 1e-6)
    blocks = (blocks / norm2).reshape(N, -1)

    # Also coarse 8x8 cell HOG (4x4 grid of 8x8 cells, 9 bins = 144) + L2 norm
    hog2 = hog.reshape(N, 4, 2, 4, 2, nbins).sum(axis=(2, 4)).reshape(N, -1)
    hog2 /= np.sqrt((hog2 * hog2).sum(axis=-1, keepdims=True) + 1e-6)

    # Opponent color features on 4x4 grid of 8x8 blocks (mean & std of R, G, B + opp1, opp2)
    opp1 = X[..., 0] - X[..., 1]
    opp2 = 0.5 * (X[..., 0] + X[..., 1]) - X[..., 2]
    ch5 = np.stack([X[..., 0], X[..., 1], X[..., 2], opp1, opp2], axis=-1)  # (N,32,32,5)
    grid4 = ch5.reshape(N, 4, 8, 4, 8, 5).transpose(0, 1, 3, 2, 4, 5).reshape(N, 16, 64, 5)
    c_mean = grid4.mean(axis=2).reshape(N, -1)
    c_std = grid4.std(axis=2).reshape(N, -1)

    # Global 8-bin histograms per RGB channel (24) + 4 quadrants x 6-bin RGB (72)
    hists = []
    for ch in range(3):
        for q_r in range(2):
            for q_c in range(2):
                patch = X[:, q_r*16:(q_r+1)*16, q_c*16:(q_c+1)*16, ch].reshape(N, -1)
                idx = np.clip((patch * 6).astype(int), 0, 5)
                h = np.zeros((N, 6), dtype=np.float32)
                for b in range(6):
                    h[:, b] = (idx == b).mean(axis=1)
                hists.append(h)
    hists = np.concatenate(hists, axis=1)

    # Also coarse 2x2 HOG of color gradients? Already covered! Return float32.
    return np.concatenate([blocks, hog2, c_mean, c_std, hists], axis=1).astype(np.float32)


def train_fresh_cifar10_model():
    print("=" * 82)
    print("STEP A: TRAIN FRESH ZERO-OVERLAP CIFAR-10 CLASSIFIER (50k train -> 10k test)")
    print("=" * 82)
    t0 = time.time()
    Xtr, ytr, Xte, yte = load_cifar10_raw()
    # Confirm alignment with CIFAR-10H official test labels!
    orig = np.load(os.path.join(REAL_DIR, 'cifar10_orig.npy')).astype(int)
    assert np.array_equal(yte, orig), 'CIFAR-10 test batch labels do NOT match cifar10_orig.npy!'
    print("  Verified exact 10,000/10,000 label match between CIFAR-10 test_batch and cifar10_orig.npy.")

    # Horizontal-flip training augmentation (100,000 train vectors)
    print("  Extracting vectorized HOG + opponent-color features (train, flipped train, test, flipped test)...")
    Ftr = extract_hog_color_features(Xtr)
    Ftr_f = extract_hog_color_features(Xtr[:, :, ::-1, :])
    Fte = extract_hog_color_features(Xte)
    Fte_f = extract_hog_color_features(Xte[:, :, ::-1, :])
    print(f"  Feature dim = {Ftr.shape[1]} (done in {time.time()-t0:.1f}s)")

    sc = StandardScaler()
    Ftr_all = sc.fit_transform(np.vstack([Ftr, Ftr_f]))
    ytr_all = np.concatenate([ytr, ytr])
    Fte_s = sc.transform(Fte)
    Fte_fs = sc.transform(Fte_f)

    # PCA to 320 dims keeps ~90%+ variance, makes MLP fast & well-regularized on 8GB RAM
    pca = PCA(n_components=320, svd_solver='randomized', random_state=2026)
    Ztr = pca.fit_transform(Ftr_all)
    Zte = pca.transform(Fte_s)
    Zte_f = pca.transform(Fte_fs)
    print(f"  PCA-320 explained variance = {pca.explained_variance_ratio_.sum():.3f} ({time.time()-t0:.1f}s)")

    # Train 2 diverse random-seed MLPs and average (still strictly CIFAR-10 train -> test, zero CV overlap!)
    P_te_sum = np.zeros((len(yte), 10), dtype=np.float64)
    for seed in [42, 77]:
        mlp = MLPClassifier(hidden_layer_sizes=(512, 256), activation='relu', alpha=5e-3,
                            batch_size=256, learning_rate_init=1e-3, max_iter=35,
                            early_stopping=True, validation_fraction=0.08, n_iter_no_change=6,
                            random_state=seed, verbose=False)
        mlp.fit(Ztr, ytr_all)
        p1 = mlp.predict_proba(Zte)
        p2 = mlp.predict_proba(Zte_f)
        acc_s = ((0.5 * (p1 + p2)).argmax(1) == yte).mean()
        print(f"  MLP seed={seed} finished (iters={mlp.n_iter_}, test acc w/ flip TTA={acc_s:.4f})")
        P_te_sum += 0.5 * (p1 + p2)
    P_te = P_te_sum / 2.0
    acc = (P_te.argmax(1) == yte).mean()
    print(f"  Fresh 2-MLP ensemble CIFAR-10 test accuracy = {acc:.4f} (total {time.time()-t0:.1f}s)")
    np.save(C10_PROB_CACHE, P_te)
    return P_te, yte, acc


def run_alg2_openml():
    print("\n" + "=" * 82)
    print("STEP B: SESIA ET AL. ALGORITHM 2 (BOUNDED V) VS SEQDIM_PARTID ON 8 OPENML SETS")
    print("  (+-30% eta0 box, known pt1, alpha_V = 0 so zero alpha_V penalty for Alg 2!)")
    print("=" * 82)
    suite = load_openml_suite()
    alpha, delta, eta1 = 0.10, 0.05, 0.05
    rows = []
    for nm, did, X_df, y, num_cols, cat_cols in suite:
        rng = np.random.default_rng(400 + did)
        n = len(y); pi1 = float(y.mean()); pi0 = 1.0 - pi1
        eta0_star = (alpha / (1.0 - alpha)) * (pi1 / pi0) * (1.0 - eta1)
        eta0 = min(0.15, 1.5 * eta0_star)
        pt1 = pi0 * eta0 + pi1 * (1.0 - eta1)
        e_lo, e_hi = 0.7 * eta0, 1.3 * eta0
        pre = ColumnTransformer([
            ('num', StandardScaler(), num_cols),
            ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), cat_cols),
        ])
        rec = {m: dict(cov=[], fpr=[], qeq1=[]) for m in ['Sesia2024_Alg2', 'SeqDIM_PartID_KnownPi', 'SeqDIM_PartID_EstPi']}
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
            s1_ca = 1.0 - pipe.predict_proba(X_df.iloc[ca])[:, 1]
            s1_te = 1.0 - pipe.predict_proba(X_df.iloc[te])[:, 1]
            y_ca, y_te = y[ca], y[te]
            flip = np.where(y_ca == 1, rng.random(nc) < eta1, rng.random(nc) < eta0)
            yt_ca = np.where(flip, 1 - y_ca, y_ca)
            s1_c0 = np.sort(s1_ca[yt_ca == 0])
            s1_c1 = np.sort(s1_ca[yt_ca == 1])
            qa2 = sesia_alg2_binary_class1(s1_c0, s1_c1, e_lo, e_hi, pt1, pt1, alpha=alpha, alpha_V=0.0)
            qp_k = seqdim_partid_binary_class1(s1_c0, s1_c1, nc, e_lo, e_hi, p_lo=pt1, p_hi=pt1, alpha=alpha, delta=delta)
            qp_e = seqdim_partid_binary_class1(s1_c0, s1_c1, nc, e_lo, e_hi, p_lo=None, p_hi=None, alpha=alpha, delta=delta)
            t1, t0 = (y_te == 1), (y_te == 0)
            for m, q in [('Sesia2024_Alg2', qa2), ('SeqDIM_PartID_KnownPi', qp_k), ('SeqDIM_PartID_EstPi', qp_e)]:
                rec[m]['cov'].append(float(np.mean(s1_te[t1] <= q)))
                rec[m]['fpr'].append(float(np.mean(s1_te[t0] <= q)))
                rec[m]['qeq1'].append(float(q >= 1.0 - 1e-12))
        for m in rec:
            covs = np.array(rec[m]['cov'])
            rows.append(dict(dataset=nm, n=n, pi1=pi1, eta0=eta0, method=m,
                             mean_cov=covs.mean(), p_valid=(covs >= 0.90).mean(),
                             mean_fpr=np.mean(rec[m]['fpr']), q_eq1=np.mean(rec[m]['qeq1'])))
        print(f"  {nm:13s} | Alg2(uncond) FPR={np.mean(rec['Sesia2024_Alg2']['fpr']):.3f}(q1:{np.mean(rec['Sesia2024_Alg2']['qeq1'])*100:3.0f}%,c:{np.mean(rec['Sesia2024_Alg2']['cov']):.3f}) "
              f"| PartID_KP FPR={np.mean(rec['SeqDIM_PartID_KnownPi']['fpr']):.3f}(q1:{np.mean(rec['SeqDIM_PartID_KnownPi']['qeq1'])*100:3.0f}%,c:{np.mean(rec['SeqDIM_PartID_KnownPi']['cov']):.3f}) "
              f"| PartID_EP FPR={np.mean(rec['SeqDIM_PartID_EstPi']['fpr']):.3f}(q1:{np.mean(rec['SeqDIM_PartID_EstPi']['qeq1'])*100:3.0f}%)")
    df = pd.DataFrame(rows)
    df.to_csv(f'{OUT_DIR}/alg2_openml_bounded.csv', index=False)
    print("\n--- Mean across 8 OpenML sets (bounded +-30% eta0 box) ---")
    print(df.groupby('method')[['mean_cov', 'p_valid', 'mean_fpr', 'q_eq1']].mean().round(4).to_string())


def run_fresh_cifar10h_and_alg2(P_te, y_orig):
    print("\n" + "=" * 82)
    print("STEP C: FRESH ZERO-OVERLAP CIFAR-10H (BINARY, K=10, INST-DEP DIAG, AUDITED ALG 2)")
    print("=" * 82)
    c10h = np.load(os.path.join(REAL_DIR, 'cifar10h-counts.npy'))
    p_human = c10h / c10h.sum(1, keepdims=True)
    names = ['airplane', 'auto', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck']
    n_all = len(y_orig)

    # 1) Instance-dependence diagnostic on fresh model probabilities
    rows_diag = []
    disagree = 1.0 - p_human[np.arange(n_all), y_orig]
    p_low_d = float(P_te[np.arange(n_all), y_orig][disagree < 0.05].mean())
    p_hi_d = float(P_te[np.arange(n_all), y_orig][disagree >= 0.20].mean())
    print(f"  Fresh model mean p(orig): disagree<5% -> {p_low_d:.4f} vs >=20% -> {p_hi_d:.4f}")
    for k in range(10):
        s1 = 1.0 - P_te[:, k]; y = (y_orig == k).astype(int); p_yt1 = p_human[:, k]
        eta0 = float(p_yt1[y == 0].mean()); eta1 = float(1.0 - p_yt1[y == 1].mean())
        pt1 = 0.9 * eta0 + 0.1 * (1.0 - eta1)
        t = float(np.quantile(s1[y == 1], 0.95))
        M11 = float((s1[y == 1] <= t).mean()); M01 = float((s1[y == 0] <= t).mean())
        Mt11_r = float(np.sum(p_yt1 * (s1 <= t)) / np.sum(p_yt1))
        Mt01_r = float(np.sum((1 - p_yt1) * (s1 <= t)) / np.sum(1 - p_yt1))
        a1 = (1 - eta0) * pt1 / (pt1 - eta0); a0 = -eta0 * (1 - pt1) / (pt1 - eta0)
        eq1_bias = float(a1 * Mt11_r + a0 * Mt01_r - M11)
        rows_diag.append(dict(cls=names[k], eta0=eta0, eta1=eta1, t95=t, M01=M01, eq1_bias=eq1_bias,
                              p_low_d=p_low_d, p_hi_d=p_hi_d))
    df_d = pd.DataFrame(rows_diag)
    df_d.to_csv(f'{OUT_DIR}/fresh_cifar10_instdep.csv', index=False)
    print(f"  Fresh Eq.(1) bias range across 10 classes: {df_d['eq1_bias'].min():+.4f} to {df_d['eq1_bias'].max():+.4f} (cat={df_d.loc[3,'eq1_bias']:+.4f}, dog={df_d.loc[5,'eq1_bias']:+.4f})")

    # 2) Binary one-vs-rest (13 tasks)
    rng = np.random.default_rng(805)
    configs = [(k, names[k], 0.10, 0.05) for k in range(10)] + \
              [(5, 'dog_rare5', 0.05, 0.10), (3, 'cat_rare5', 0.05, 0.10), (2, 'bird_rare5', 0.05, 0.10)]
    methods = ['OracleClean', 'NaiveMondrian', 'Sesia2024_Alg8', 'Sesia2024_Alg1', 'SeqDIM_Opt']
    rows_bin = []
    for cls_id, label, pi_t, alpha in configs:
        eta0 = float(p_human[y_orig != cls_id, cls_id].mean())
        eta1 = float(1.0 - p_human[y_orig == cls_id, cls_id].mean())
        pt1 = (1 - pi_t) * eta0 + pi_t * (1 - eta1)
        W11 = pi_t * (1 - eta1) / pt1
        rec = {m: dict(cov=[], fpr=[], qeq1=[]) for m in methods}
        for _ in range(40):
            if abs(pi_t - 0.10) < 1e-9:
                perm = rng.permutation(n_all); ca, te = perm[:5000], perm[5000:]
            else:
                pos = rng.permutation(np.where(y_orig == cls_id)[0])
                neg = rng.permutation(np.where(y_orig != cls_id)[0])
                nk = int(round(len(neg) * pi_t / (1 - pi_t)))
                kept = rng.permutation(np.concatenate([pos[:nk], neg]))
                ca, te = kept[:len(kept)//2], kept[len(kept)//2:]
            yt_ca = (sample_human_votes(c10h[ca], rng) == cls_id).astype(int)
            y_ca = (y_orig[ca] == cls_id).astype(int); y_te = (y_orig[te] == cls_id).astype(int)
            s1_ca = 1.0 - P_te[ca, cls_id]; s1_te = 1.0 - P_te[te, cls_id]
            qs = calibrate_binary_revised(s1_ca, yt_ca, s1_ca[y_ca == 1], len(ca), eta0, pt1, alpha=alpha, delta=0.05)
            t1, t0 = (y_te == 1), (y_te == 0)
            for m in methods:
                q = qs[m]
                rec[m]['cov'].append(float(np.mean(s1_te[t1] <= q)))
                rec[m]['fpr'].append(float(np.mean(s1_te[t0] <= q)))
                rec[m]['qeq1'].append(float(q >= 1.0 - 1e-12))
        for m in methods:
            rows_bin.append(dict(cls=label, pi1=pi_t, alpha=alpha, W11=W11, method=m,
                                 mean_cov=np.mean(rec[m]['cov']), mean_fpr=np.mean(rec[m]['fpr']), q_eq1=np.mean(rec[m]['qeq1'])))
        if label in ('bird', 'cat', 'dog', 'horse', 'dog_rare5', 'cat_rare5', 'bird_rare5'):
            print(f"  {label:11s} (W11={W11:.3f}) | Naive {np.mean(rec['NaiveMondrian']['fpr']):.3f} | Alg8 {np.mean(rec['Sesia2024_Alg8']['fpr']):.3f} "
                  f"| Alg1 {np.mean(rec['Sesia2024_Alg1']['fpr']):.3f} | SeqOpt {np.mean(rec['SeqDIM_Opt']['fpr']):.3f} (cov={np.mean(rec['SeqDIM_Opt']['cov']):.3f}, q1={np.mean(rec['SeqDIM_Opt']['qeq1'])*100:.0f}%)")
    pd.DataFrame(rows_bin).to_csv(f'{OUT_DIR}/fresh_cifar10_binary.csv', index=False)

    # 3) Full K=10 CIFAR-10H (30 splits, 1-p & APS, alpha=0.10 & 0.05)
    T_pop = np.array([p_human[y_orig == k].mean(0) for k in range(10)])
    pi_pop = np.array([(y_orig == k).mean() for k in range(10)])
    pt_pop = pi_pop @ T_pop
    W_pop = (pi_pop[:, None] * T_pop).T / pt_pop[:, None]
    Winv_pop = np.linalg.inv(W_pop)
    rows_mc = []
    print("\n--- Fresh CIFAR-10H K=10 (30 splits, simultaneous delta/10) ---")
    for alpha in [0.10, 0.05]:
        for sc_name in ['1-p', 'APS']:
            rec = {m: dict(mean_cov=[], sz=[], q_eq1=[]) for m in methods}
            cls_cov = {m: np.zeros(10) for m in methods}
            for _ in range(30):
                perm = rng.permutation(n_all); ca, te = perm[:5000], perm[5000:]
                yt_ca = sample_human_votes(c10h[ca], rng)
                if sc_name == '1-p':
                    S_ca, S_te = 1.0 - P_te[ca], 1.0 - P_te[te]
                else:
                    S_ca, S_te = aps_scores(P_te[ca], rng), aps_scores(P_te[te], rng)
                qs = calibrate_multiclass_revised(S_ca, yt_ca, y_orig[ca], Winv_pop, alpha=alpha, delta=0.05)
                y_te = y_orig[te]
                for m, qv in qs.items():
                    cv = (S_te[np.arange(len(te)), y_te] <= qv[y_te])
                    cls_cov[m] += np.array([cv[y_te == k].mean() for k in range(10)]) / 30.0
                    rec[m]['mean_cov'].append(float(cv.mean()))
                    rec[m]['sz'].append(float((S_te <= qv[None, :]).sum(1).mean()))
                    rec[m]['q_eq1'].append(float((qv >= 1.0 - 1e-12).mean()))
            for m in methods:
                rows_mc.append(dict(alpha=alpha, score=sc_name, method=m,
                                     worst_avg_cls=float(cls_cov[m].min()), mean_cls_cov=np.mean(rec[m]['mean_cov']),
                                     mean_set_size=np.mean(rec[m]['sz']), q_eq1=np.mean(rec[m]['q_eq1'])))
            print(f"  a={alpha:.2f} {sc_name:3s} | " + " | ".join(
                f"{lbl}:sz={np.mean(rec[m]['sz']):.2f}(q1:{np.mean(rec[m]['q_eq1'])*100:4.1f}%,wavg={cls_cov[m].min():.3f})"
                for lbl, m in [('Naive','NaiveMondrian'),('Alg8','Sesia2024_Alg8'),('Alg1','Sesia2024_Alg1'),('SeqOpt','SeqDIM_Opt')]
            ))
    pd.DataFrame(rows_mc).to_csv(f'{OUT_DIR}/fresh_cifar10_k10.csv', index=False)

    # 4) Audited-negative dog_rare5: Alg 2 (bounded V, known pt1, alpha_V=0.025) vs SeqDIM_PartID (est pt1, delta=0.025)
    print("\n--- Fresh CIFAR-10H dog_rare5 Audited Negatives: Sesia Alg 2 vs SeqDIM_PartID (40 splits) ---")
    cls_id = 5
    eta0_t = float(p_human[y_orig != cls_id, cls_id].mean())
    eta1_t = float(1.0 - p_human[y_orig == cls_id, cls_id].mean())
    pt1_t = 0.95 * eta0_t + 0.05 * (1.0 - eta1_t)
    rows_aud = []
    for m_neg in [500, 1000, 2000]:
        rec = {m: dict(cov=[], fpr=[], qeq1=[]) for m in ['Sesia2024_Alg2_KP', 'SeqDIM_PartID_KP', 'SeqDIM_PartID_EP']}
        ehi_l = []
        for _ in range(40):
            pos = rng.permutation(np.where(y_orig == cls_id)[0])
            neg = rng.permutation(np.where(y_orig != cls_id)[0])
            nk = int(round(len(neg) * 0.05 / 0.95))
            kept = rng.permutation(np.concatenate([pos[:nk], neg]))
            ca, te = kept[:len(kept)//2], kept[len(kept)//2:]
            yt_ca = (sample_human_votes(c10h[ca], rng) == cls_id).astype(int)
            y_te = (y_orig[te] == cls_id).astype(int)
            s1_ca = 1.0 - P_te[ca, cls_id]; s1_te = 1.0 - P_te[te, cls_id]
            s1_c0, s1_c1 = np.sort(s1_ca[yt_ca == 0]), np.sort(s1_ca[yt_ca == 1])
            # Independent audit draw of m_neg negatives (two-sided 1 - 0.025 Clopper-Pearson CI on eta0)
            aud_idx = rng.choice(np.where(y_orig != cls_id)[0], size=m_neg, replace=False)
            aud_fp = int((sample_human_votes(c10h[aud_idx], rng) == cls_id).sum())
            e_lo = cp_lower(aud_fp, m_neg, 0.0125)
            e_hi = cp_upper(aud_fp, m_neg, 0.0125)
            ehi_l.append(e_hi)
            # Generous to Alg 2: give known pt1 so CI holds on eta0 alone with alpha_V=0.025 (unconditional CP)
            qa2 = sesia_alg2_binary_class1(s1_c0, s1_c1, e_lo, e_hi, pt1_t, pt1_t, alpha=0.10, alpha_V=0.025)
            qpk = seqdim_partid_binary_class1(s1_c0, s1_c1, len(ca), e_lo, e_hi, p_lo=pt1_t, p_hi=pt1_t, alpha=0.10, delta=0.025)
            qpe = seqdim_partid_binary_class1(s1_c0, s1_c1, len(ca), e_lo, e_hi, p_lo=None, p_hi=None, alpha=0.10, delta=0.025)
            t1, t0 = (y_te == 1), (y_te == 0)
            for m, q in [('Sesia2024_Alg2_KP', qa2), ('SeqDIM_PartID_KP', qpk), ('SeqDIM_PartID_EP', qpe)]:
                rec[m]['cov'].append(float(np.mean(s1_te[t1] <= q)))
                rec[m]['fpr'].append(float(np.mean(s1_te[t0] <= q)))
                rec[m]['qeq1'].append(float(q >= 1.0 - 1e-12))
        for m in rec:
            covs = np.array(rec[m]['cov'])
            rows_aud.append(dict(m_audit_neg=m_neg, mean_e_hi=np.mean(ehi_l), method=m,
                                 mean_cov=covs.mean(), p_valid=(covs >= 0.90).mean(),
                                 mean_fpr=np.mean(rec[m]['fpr']), q_eq1=np.mean(rec[m]['qeq1'])))
        print(f"  m={m_neg:4d} (e_hi={np.mean(ehi_l)*100:.2f}%) | "
              f"Alg2_KP fpr={np.mean(rec['Sesia2024_Alg2_KP']['fpr']):.3f}(q1:{np.mean(rec['Sesia2024_Alg2_KP']['qeq1'])*100:3.0f}%,pv:{(np.array(rec['Sesia2024_Alg2_KP']['cov'])>=0.9).mean():.2f}) | "
              f"PartID_KP fpr={np.mean(rec['SeqDIM_PartID_KP']['fpr']):.3f}(q1:{np.mean(rec['SeqDIM_PartID_KP']['qeq1'])*100:3.0f}%,pv:{(np.array(rec['SeqDIM_PartID_KP']['cov'])>=0.9).mean():.2f}) | "
              f"PartID_EP fpr={np.mean(rec['SeqDIM_PartID_EP']['fpr']):.3f}(q1:{np.mean(rec['SeqDIM_PartID_EP']['qeq1'])*100:3.0f}%,pv:{(np.array(rec['SeqDIM_PartID_EP']['cov'])>=0.9).mean():.2f})")
    pd.DataFrame(rows_aud).to_csv(f'{OUT_DIR}/fresh_cifar10_audited_alg2.csv', index=False)


if __name__ == '__main__':
    P_te, y_orig, acc = train_fresh_cifar10_model()
    run_alg2_openml()
    run_fresh_cifar10h_and_alg2(P_te, y_orig)
    print("\nALL #2 AND #3 EXPERIMENTS COMPLETE!")
