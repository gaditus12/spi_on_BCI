# mi_univariate_pipeline.py
# Batch MI univariate per-channel pipeline with patient looping.
# Features: domain MI + SPI-50 + SPI-States (theta & mu), logging + tqdm, Agg backend.
# Toggles: --binary (left/right), --feature_mode {all|spi_only|no_spi}, --include_gamma 0/1
# Patients: --patients all | "2,3,4" | "5", auto-reads from --data_dir with files "BCICIV_2a_{id}.csv"

import argparse, os, re, json, logging
from pathlib import Path

import mne
import numpy as np
import pandas as pd
from scipy import stats
from scipy.signal import butter, filtfilt, welch
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, roc_curve, auc
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression

# ---- matplotlib: force non-GUI backend to avoid Tk crashes ----
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---- progress bars ----
try:
    from tqdm.auto import tqdm
except Exception:
    def tqdm(x, **k): return x  # fallback no-op

# -------------------- DSP helpers --------------------
def infer_fs(times: np.ndarray) -> float:
    times = np.sort(np.unique(times))
    dt = np.diff(times).mean()
    fs = 1.0 / dt
    return float(np.round(fs))

def fir_bandpass_mne_waveform(x, fs, fmin, fmax):
    """
    Short zero-phase FIR for short epochs to avoid 'filter_length > signal'.
    Uses MNE's firwin (Hamming) design.
    """
    if len(x) < int(3 * fs):
        fl = max(31, min(len(x) - 1, int(0.2 * fs)))  # ~0.2 s of taps
    else:
        fl = 'auto'
    xf = mne.filter.filter_data(
        x[np.newaxis, :], sfreq=fs, l_freq=fmin, h_freq=fmax,
        filter_length=fl, fir_design='firwin', fir_window='hamming',
        verbose=False
    )[0]
    return xf

def bandpass_waveform_auto(x, fs, fmin, fmax):
    """
    Auto filter choice:
    - short epochs  → IIR (Butterworth + filtfilt)
    - longer epochs → FIR (MNE firwin + zero-phase)
    """
    if len(x) < int(3 * fs):
        b, a = butter(4, [fmin/(0.5*fs), fmax/(0.5*fs)], btype='band')
        return filtfilt(b, a, x)
    else:
        return fir_bandpass_mne_waveform(x, fs, fmin, fmax)



def butter_bandpass(low, high, fs, order=4):
    ny = 0.5 * fs
    return butter(order, [low/ny, high/ny], btype='band')

def bandpass_waveform(x, fs, fmin, fmax, order=4):
    b, a = butter_bandpass(fmin, fmax, fs, order)
    return filtfilt(b, a, x)

def hjorth_params(x):
    dx = np.diff(x); ddx = np.diff(dx)
    var_x = np.var(x); var_dx = np.var(dx) if dx.size else 0.0; var_ddx = np.var(ddx) if ddx.size else 0.0
    mobility = np.sqrt(var_dx / var_x) if var_x > 0 else 0.0
    complexity = np.sqrt(var_ddx / var_dx) / mobility if (var_dx > 0 and mobility > 0) else 0.0
    return float(mobility), float(complexity)

# -------------------- SPI-50 (binary, median) --------------------
def spi50_waveform(x, fs, fmin, fmax):
    """
    Exact SPI-50 implementation matching feat_spi_alpha:
    - FIR filter via mne.filter.filter_data (zero-phase, 'firwin' design, Hamming window)
    - Median binarization
    - Run-length coefficient of variation (population std, ddof=0)
    """
    # 1) Band-pass with MNE using defaults that feat_spi_alpha relies on
    #    (method='fir', fir_design='firwin', fir_window='hamming', phase='zero-double')
    xb = bandpass_waveform_auto(x, fs, fmin, fmax)


    # 2) Median split → binary states
    states = (xb > np.median(xb)).astype(np.int8)

    # 3) Run-lengths (segment durations between switches)
    switches = np.diff(states).nonzero()[0] + 1
    if switches.size < 1:
        return float('nan')
    seg_starts = np.r_[0, switches, states.size]
    durations = np.diff(seg_starts)

    # 4) SPI = sigma / mu (population std to match np.std default in the reference)
    mu = durations.mean()
    sigma = durations.std(ddof=0)
    return float(sigma / mu) if mu > 0 else float('nan')

    # -------------------- SPI-States (quartiles; per-state run-length CV) --------------------
def spi_states_waveform(x, fs, fmin, fmax, prefix):
    """
    Quartile states on FIR-bandpassed waveform (same filter as SPI-50).
    Outputs {f"{prefix}_s{k}_cv": ...} for k=0..3.
    """
    xb = bandpass_waveform_auto(x, fs, fmin, fmax)
    if xb.size == 0:
        return {f"{prefix}_s{k}_cv": np.nan for k in range(4)}
    q1, q2, q3 = np.quantile(xb, [0.25, 0.50, 0.75])
    s = np.empty_like(xb, dtype=np.int8)
    s[xb <= q1] = 0
    s[(xb > q1) & (xb <= q2)] = 1
    s[(xb > q2) & (xb <= q3)] = 2
    s[xb > q3] = 3
    diffs = np.diff(s)
    change_idx = np.where(diffs != 0)[0] + 1
    starts = np.r_[0, change_idx]
    ends = np.r_[change_idx, len(s)]
    run_states = s[starts]
    run_lengths = ends - starts
    out = {}
    for k in range(4):
        rl_k = run_lengths[run_states == k]
        if rl_k.size < 2:
            out[f"{prefix}_s{k}_cv"] = np.nan
        else:
            mu = rl_k.mean(); sd = rl_k.std(ddof=0)
            out[f"{prefix}_s{k}_cv"] = float(sd / mu) if mu > 0 else np.nan
    return out

# -------------------- Feature extraction per epoch & channel --------------------
def extract_features_for_epoch(x, fs, include_gamma=True, spi_bands=None, feature_mode='all'):
    # MI bands for domain features
    bands = {"theta": (4,8), "mu": (8,13), "beta": (13,30)}
    if include_gamma:
        bands["gamma"] = (30,45)

    feats = {}

    if feature_mode != "spi_only":
        # ----- Domain features (unchanged): computed for all bands in `bands`
        f, Pxx = welch(x, fs=fs, nperseg=min(256, len(x)), noverlap=None)
        mask_total = (f >= 4) & (f <= 45)
        total_pow = np.trapz(Pxx[mask_total], f[mask_total]) + 1e-12

        for name,(lo,hi) in bands.items():
            m = (f>=lo)&(f<=hi)
            bp = np.trapz(Pxx[m], f[m]) + 1e-12
            feats[f"logvar_{name}"] = float(np.log(bp))

        for name,(lo,hi) in bands.items():
            m = (f>=lo)&(f<=hi)
            bp = np.trapz(Pxx[m], f[m]) + 1e-12
            feats[f"rel_{name}"] = float(bp/total_pow)

        mob, comp = hjorth_params(x)
        feats["hjorth_mob"] = mob
        feats["hjorth_comp"] = comp

        if "gamma" not in bands:
            feats["ratio_mu_beta"]  = float(feats["rel_mu"]  / (feats["rel_beta"]  + 1e-12))
            feats["ratio_mu_theta"] = float(feats["rel_mu"]  / (feats["rel_theta"] + 1e-12))

    # ----- SPI features: only for requested `spi_bands`
    # if None → default to all available bands
    if spi_bands is None:
        spi_bands = set(bands.keys())

    # SPI-50
    for name,(lo,hi) in bands.items():
        if name in spi_bands:
            feats[f"spi50_{name}"] = spi50_waveform(x, fs, lo, hi)

    # SPI-States
    for name,(lo,hi) in bands.items():
        if name in spi_bands:
            feats.update(spi_states_waveform(x, fs, lo, hi, prefix=f"spi_states_{name}"))

    return feats

def build_feature_table(raw_df, include_gamma=True, use_tqdm=True, spi_bands=None, feature_mode='all'):
    chan_cols = [c for c in raw_df.columns if c.startswith("EEG-")]
    labels_by_epoch = raw_df[["epoch","label"]].drop_duplicates().set_index("epoch")["label"]
    fs = infer_fs(raw_df["time"].values)
    epochs = list(raw_df["epoch"].unique())
    rows = []
    it_epochs = tqdm(epochs, desc="Extracting features (epochs)", leave=False) if use_tqdm else epochs
    for ep in it_epochs:
        seg = raw_df[raw_df["epoch"]==ep]
        it_ch = tqdm(chan_cols, desc=f" epoch {ep} channels", leave=False) if use_tqdm else chan_cols
        for ch in it_ch:
            x = seg[ch].to_numpy()
            feats = extract_features_for_epoch(
                x, fs,
                include_gamma=include_gamma,
                spi_bands=spi_bands, 
                feature_mode=feature_mode)
            rows.append({"epoch": int(ep), "channel": ch, "label": labels_by_epoch.loc[ep], **feats})
    feat_df = pd.DataFrame(rows)
    return feat_df, fs


# -------------------- Models + utils --------------------
def get_models():
    return {
        "RandomForest": RandomForestClassifier(
            n_estimators=80, max_depth=3, min_samples_leaf=2,
            class_weight="balanced_subsample", random_state=42),
        "SVM(linear)": SVC(kernel="linear", C=1.0, class_weight="balanced",
                           probability=False, random_state=42,
                           decision_function_shape="ovr"),
        "ElasticNetLogReg": LogisticRegression(
            penalty="elasticnet", solver="saga", l1_ratio=0.5, C=0.5,
            max_iter=4000, class_weight="balanced",
            random_state=42)
    }

def build_pipelines(models):
    pipes = {}
    for name, clf in models.items():
        steps = [("imputer", SimpleImputer(strategy="median"))]
        if name != "RandomForest":
            steps.append(("scaler", StandardScaler()))
        steps.append(("fs", SelectKBest(score_func=f_classif, k=10)))  # tune k only
        steps.append(("clf", clf))
        pipes[name] = Pipeline(steps)
    return pipes

def binomial_p_value(n_correct, n_total, p0):
    return float(stats.binom.sf(n_correct-1, n_total, p0))

def plot_confusion(cm, classes, out_png, title="Confusion matrix"):
    fig, ax = plt.subplots(figsize=(4.8, 4.2), dpi=140)
    im = ax.imshow(cm, interpolation="nearest")
    ax.set_title(title)
    ax.set_xticks(range(len(classes))); ax.set_xticklabels(classes, rotation=45, ha="right")
    ax.set_yticks(range(len(classes))); ax.set_yticklabels(classes)
    thresh = cm.max()/2 if cm.max()>0 else 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, int(cm[i,j]), ha="center", va="center",
                    color="white" if cm[i,j] > thresh else "black")
    ax.set_ylabel("True"); ax.set_xlabel("Predicted")
    fig.tight_layout(); fig.savefig(out_png); plt.close(fig)

def plot_roc_ovr(y_true_int, y_score, classes, out_png, title="ROC"):
    """
    Works for both multiclass (OvR) and binary.
    Returns (macro_auc, micro_auc) for multiclass; (auc_bin, auc_bin) for binary.
    """
    from sklearn.preprocessing import label_binarize
    n_classes = len(classes)

    if y_score is None or (isinstance(y_score, np.ndarray) and y_score.size == 0):
        fig, ax = plt.subplots(figsize=(5.0, 4.0), dpi=150)
        ax.text(0.5, 0.5, "Scores unavailable", ha="center", va="center"); ax.set_axis_off()
        fig.savefig(out_png); plt.close(fig)
        return float("nan"), float("nan")

    fig, ax = plt.subplots(figsize=(5.2, 4.2), dpi=140)

    if n_classes == 2:
        pos_idx = 1
        if y_score.ndim == 2 and y_score.shape[1] == 2:
            score_pos = y_score[:, pos_idx]
        else:
            score_pos = np.squeeze(y_score)
        y_true_bin = (y_true_int == pos_idx).astype(int)
        fpr, tpr, _ = roc_curve(y_true_bin, score_pos)
        auc_bin = auc(fpr, tpr)
        ax.plot(fpr, tpr, label=f"AUC = {auc_bin:.3f}")
        ax.plot([0,1],[0,1], linestyle="--")
        ax.set_title(title + " (binary)")
        ax.set_xlabel("FPR"); ax.set_ylabel("TPR"); ax.legend(loc="lower right", fontsize=9)
        fig.tight_layout(); fig.savefig(out_png); plt.close(fig)
        return float(auc_bin), float(auc_bin)

    # multiclass
    y_true_bin = label_binarize(y_true_int, classes=list(range(n_classes)))
    if y_score.ndim == 1:
        ax.text(0.5, 0.5, "Scores unavailable", ha="center", va="center"); ax.set_axis_off()
        fig.savefig(out_png); plt.close(fig); return float("nan"), float("nan")

    # micro
    fpr, tpr, _ = roc_curve(y_true_bin.ravel(), y_score.ravel())
    auc_micro = auc(fpr, tpr); ax.plot(fpr, tpr, label=f"micro-AUC = {auc_micro:.3f}")
    # per-class + macro
    aucs = []
    for i in range(n_classes):
        f_i, t_i, _ = roc_curve(y_true_bin[:, i], y_score[:, i])
        a_i = auc(f_i, t_i); aucs.append(a_i)
        ax.plot(f_i, t_i, alpha=0.6, label=f"{classes[i]} AUC = {a_i:.3f}")
    auc_macro = float(np.mean(aucs))
    ax.plot([0,1],[0,1], linestyle="--")
    ax.set_title(title + f" | macro-AUC={auc_macro:.3f}")
    ax.set_xlabel("FPR"); ax.set_ylabel("TPR"); ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout(); fig.savefig(out_png); plt.close(fig)
    return auc_macro, float(auc_micro)

def agg_feature_importance(pipeline, feature_names):
    fs = pipeline.named_steps["fs"]; mask = fs.get_support()
    selected = [n for n, m in zip(feature_names, mask) if m]
    clf = pipeline.named_steps["clf"]
    if hasattr(clf, "feature_importances_"):
        vals = clf.feature_importances_; s = pd.Series(vals, index=selected)
    elif hasattr(clf, "coef_"):
        coefs = clf.coef_; vals = np.mean(np.abs(coefs), axis=0); s = pd.Series(vals, index=selected)
    else:
        s = pd.Series(np.ones(len(selected)), index=selected)
    full = pd.Series(0.0, index=feature_names, dtype=float); full.update(s); return full

def plot_feature_importance(mean_importance, out_png, top_n=12, title="Feature importance"):
    s = mean_importance.sort_values(ascending=False).head(top_n)
    fig, ax = plt.subplots(figsize=(6.0, 4.2), dpi=140)
    ax.barh(s.index[::-1], s.values[::-1])
    ax.set_title(title); ax.set_xlabel("importance (avg across outer folds)")
    fig.tight_layout(); fig.savefig(out_png); plt.close(fig)

# -------------------- Feature column selection mode --------------------
def select_feature_columns(feat_df, feature_mode):
    meta = ["epoch","channel","label"]
    all_cols = [c for c in feat_df.columns if c not in meta]
    spi_cols = [c for c in all_cols if c.startswith("spi50_") or c.startswith("spi_states_")]
    non_spi_cols = [c for c in all_cols if c not in spi_cols]
    if feature_mode == "spi_only":
        chosen = spi_cols
    elif feature_mode == "spi_50":
        chosen=[c for c in all_cols if c.startswith("spi50_")]
    elif feature_mode == "no_spi":
        chosen = non_spi_cols
    elif feature_mode == "domain_spi_50":
        chosen = non_spi_cols + [c for c in all_cols if c.startswith("spi50_")]


    else:
        chosen = non_spi_cols + spi_cols
    if len(chosen) == 0:
        raise ValueError(f"No features selected for mode '{feature_mode}'.")
    return chosen, spi_cols, non_spi_cols

def choose_outer_splits(y, max_splits=5):
    _, counts = np.unique(y, return_counts=True)
    min_per_class = counts.min()
    n_splits = max(2, min(max_splits, int(min_per_class)))
    return n_splits

# -------------------- SPI bands arg parsing --------------------
def parse_spi_bands_arg(arg_str: str, include_gamma: bool):
    """
    Returns a set like {'theta','mu','beta','gamma'} controlling which bands
    get SPI features. If arg_str is empty/'all'/'auto', returns all available
    (theta, mu, beta, and gamma iff include_gamma=True).
    """
    allowed = {"theta", "mu", "beta", "gamma"}
    if not arg_str or arg_str.strip().lower() in {"all", "auto"}:
        chosen = {"theta", "mu", "beta"}
        if include_gamma:
            chosen.add("gamma")
        return chosen

    toks = [t.strip().lower() for t in arg_str.split(",") if t.strip()]
    chosen = {t for t in toks if t in allowed}
    if "gamma" in chosen and not include_gamma:
        logging.warning("`--spi_bands` includes 'gamma' but --include_gamma=0; ignoring 'gamma'.")
        chosen.discard("gamma")

    if not chosen:
        logging.warning("No valid SPI bands chosen for SPI features; SPI will be skipped.")
    return chosen


# -------------------- Univariate per-channel with nested CV (k only) --------------------
def run_univariate_channel(feat_df, channel, out_dir, label_encoder, feature_cols, p0, k_grid=(5,8,10), use_tqdm=True):
    ch_df = feat_df[feat_df["channel"] == channel].reset_index(drop=True)
    X = ch_df[feature_cols].values
    feature_names = feature_cols
    y = label_encoder.transform(ch_df["label"].values)

    # clip k_grid to n_features
    n_feats = X.shape[1]
    k_grid = sorted([k for k in k_grid if k <= n_feats]) or [min(5, n_feats)]

    models = get_models(); pipes = build_pipelines(models)
    n_splits = choose_outer_splits(y, max_splits=5)
    outer = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

    results = []
    fold_iter = list(outer.split(X, y))
    pbar = tqdm(range(len(pipes)), desc=f"{channel} models", leave=False) if use_tqdm else range(len(pipes))
    for idx, (model_name, pipe) in zip(pbar, pipes.items()):
        logging.info(f"[{channel}] Model={model_name} • features={n_feats} • outer={n_splits} • k∈{k_grid}")

        y_true_all, y_pred_all = [], []
        cm_sum = np.zeros((len(label_encoder.classes_), len(label_encoder.classes_)), dtype=int)
        scores_list, fold_importances = [], []

        folds = tqdm(fold_iter, desc=f"{channel} {model_name} CV", leave=False) if use_tqdm else fold_iter
        for fold_id, (tr, te) in enumerate(folds, 1):
            inner = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
            gs = GridSearchCV(pipe, {"fs__k": list(k_grid)}, cv=inner,
                              scoring="accuracy", n_jobs=-1, refit=True)
            gs.fit(X[tr], y[tr]); best_pipe = gs.best_estimator_

            y_pred = best_pipe.predict(X[te])
            y_true_all.extend(y[te].tolist()); y_pred_all.extend(y_pred.tolist())
            cm_sum += confusion_matrix(y[te], y_pred, labels=list(range(len(label_encoder.classes_))))

            # probabilities or decision function
            y_score = None
            clf = best_pipe.named_steps["clf"]
            if hasattr(clf, "predict_proba"):
                y_score = best_pipe.predict_proba(X[te])
            elif hasattr(clf, "decision_function"):
                dfun = best_pipe.decision_function(X[te])
                y_score = dfun if dfun.ndim == 2 else np.c_[ -dfun, dfun ]
            scores_list.append(y_score)

            imp_full = agg_feature_importance(best_pipe, feature_names)
            fold_importances.append(imp_full)

            logging.debug(f"[{channel}][{model_name}] fold {fold_id}: best k={best_pipe.named_steps['fs'].k}")

        # metrics
        acc = accuracy_score(y_true_all, y_pred_all)
        f1m = f1_score(y_true_all, y_pred_all, average="macro")
        n_total = len(y_true_all)
        n_correct = int(np.sum(np.array(y_true_all) == np.array(y_pred_all)))
        pval = binomial_p_value(n_correct, n_total, p0=p0)

        y_score_all = np.vstack([s for s in scores_list if s is not None]) if any(s is not None for s in scores_list) else None

        ch_dir = Path(out_dir) / f"model={model_name}" / f"channel={channel}"
        ch_dir.mkdir(parents=True, exist_ok=True)
        plot_confusion(cm_sum, classes=list(label_encoder.classes_), out_png=ch_dir/"confusion_matrix.png",
                       title=f"{channel} • {model_name} • Confusion")
        macro_auc, micro_auc = plot_roc_ovr(np.array(y_true_all), y_score_all,
                                            list(label_encoder.classes_), ch_dir/"roc_ovr.png",
                                            title=f"{channel} • {model_name}")

        if fold_importances:
            mean_imp = pd.concat(fold_importances, axis=1).mean(axis=1)
            plot_feature_importance(mean_imp, ch_dir/"feature_importance.png", top_n=12,
                                    title=f"{channel} • {model_name} • Feature importance")
            mean_imp.sort_values(ascending=False).to_csv(ch_dir/"feature_importance.csv")

        report = {
            "channel": channel, "model": model_name,
            "n_test_total_outer": n_total, "n_correct": n_correct,
            "accuracy": acc, "f1_macro": f1m,
            "auc_macro": macro_auc, "auc_micro": micro_auc,
            "p_value_vs_chance": pval, "chance_level": p0,
            "classes": list(label_encoder.classes_)
        }
        with open(ch_dir/"report.json", "w") as f:
            json.dump(report, f, indent=2)

        logging.info(f"[{channel}] {model_name}: acc={acc:.3f}, f1_macro={f1m:.3f}, p@chance={pval:.3g}")
        results.append({
            "channel": channel, "model": model_name,
            "accuracy": acc, "f1_macro": f1m,
            "auc_macro": macro_auc, "auc_micro": micro_auc,
            "n_test": n_total, "n_correct": n_correct, "p_value": pval,
            "n_features_used": n_feats
        })
    return results

# -------------------- Patient utilities --------------------
def list_available_patients(data_dir: Path):
    pats = []
    for p in data_dir.glob("BCICIV_2a_*.csv"):
        m = re.search(r"BCICIV_2a_(\d+)\.csv$", p.name)
        if m:
            pats.append(int(m.group(1)))
    return sorted(pats)

def parse_patients_arg(arg_str: str, data_dir: Path):
    if arg_str.lower() == "all":
        return list_available_patients(data_dir)
    # accept "2,3,4" or " 5 "
    ids = []
    for tok in arg_str.split(","):
        tok = tok.strip()
        if tok:
            ids.append(int(tok))
    return sorted(set(ids))

def mode_label(feature_mode: str):
    return {"all":"combi", "spi_only":"spi_only", "no_spi":"no_spi", "spi_50": "spi_50", "domain_spi_50": "domain_spi_50"}[feature_mode]

def patient_out_dir(root_out: Path, pid: int, binary: bool, feature_mode: str):
    tag = f"p{pid}_{'binary' if binary else 'multiclass'}_{mode_label(feature_mode)}"
    d = root_out / tag
    d.mkdir(parents=True, exist_ok=True)
    return d, tag

# -------------------- Main --------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", type=str, default="patient_data",
                    help="Folder containing BCICIV_2a_{id}.csv files")
    ap.add_argument("--patients", type=str, required=True,
                    help="'all' or a comma-separated list like '2,3,4' or '5'")
    ap.add_argument("--out", type=str, default="out_mi",
                    help="Output root folder")
    ap.add_argument("--include_gamma", type=int, default=1,
                    help="Include gamma band features/SPI (1/0)")
    ap.add_argument("--feature_mode", type=str, default="all",
                    choices=["all","spi_only","no_spi", "domain_spi_50", "spi_50"],
                    help="Feature set: all = domain+SPI, spi_only = SPI only, no_spi = domain only")
    ap.add_argument("--binary", action="store_true",
                    help="If set, restrict to 'left' vs 'right' (binary task).")
    ap.add_argument("--verbose", action="store_true", help="Verbose logging (DEBUG)")
    ap.add_argument("--no_tqdm", action="store_true", help="Disable progress bars")
    ap.add_argument("--spi_bands", type=str, default="",
                help="Comma-separated bands to use for SPI only (theta,mu,beta,gamma). "
                     "Examples: 'mu', 'mu,beta'. Default: all available (theta,mu,beta[,gamma]).")

    args = ap.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S"
    )

    data_dir = Path(args.data_dir)
    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)

    pats = parse_patients_arg(args.patients, data_dir)
    if not pats:
        raise SystemExit("No patients resolved from --patients. Check names/patterns.")
    # resolve SPI bands set for this run
    chosen_spi_bands = parse_spi_bands_arg(args.spi_bands, include_gamma=bool(args.include_gamma))


    logging.info(f"=== Batch MI pipeline ===")
    logging.info(f"Data dir: {data_dir.resolve()}")
    logging.info(f"Patients: {pats}")
    logging.info(f"Binary task: {args.binary}")
    logging.info(f"Feature mode: {args.feature_mode} -> label '{mode_label(args.feature_mode)}'")
    logging.info(f"Include gamma: {bool(args.include_gamma)}")
    logging.info(f"SPI bands: {sorted(chosen_spi_bands) if chosen_spi_bands else 'none (SPI disabled)'}")


    all_rows = []  # cross-patient summary rows

    for pid in tqdm(pats, desc="Patients", leave=True) if not args.no_tqdm else pats:
        csv_path = data_dir / f"BCICIV_2a_{pid}.csv"
        if not csv_path.exists():
            logging.warning(f"Missing file: {csv_path}, skipping.")
            continue

        # output path for this patient
        patient_dir, tag = patient_out_dir(out_root, pid, args.binary, args.feature_mode)
        logging.info(f"\n--- Patient {pid} → {csv_path.name} → out: {patient_dir.name} ---")

        # load
        raw = pd.read_csv(csv_path)

        # filter to binary if requested
        if args.binary:
            keep = {"left", "right"}
            raw = raw[raw["label"].isin(keep)].copy()
            logging.info(f"[p{pid}] Binary filter applied. Remaining classes: {raw['label'].unique().tolist()}")

        # feature build
        feat_df, fs = build_feature_table(raw, include_gamma=bool(args.include_gamma), use_tqdm=not args.no_tqdm, spi_bands=chosen_spi_bands, feature_mode=args.feature_mode)
        (patient_dir / "features.csv").write_text(feat_df.to_csv(index=False))

        # select columns per mode
        feature_cols, spi_cols, non_spi_cols = select_feature_columns(feat_df, args.feature_mode)
        logging.info(f"[p{pid}] Selected {len(feature_cols)} features (SPI={len(spi_cols)}, Non-SPI={len(non_spi_cols)})")

        # labels, chance
        le = LabelEncoder().fit(feat_df["label"])
        classes = list(le.classes_); p0 = 1.0 / len(classes)
        logging.info(f"[p{pid}] Classes={classes} • chance={p0:.3f}")

        # channels
        channels = feat_df["channel"].unique().tolist()
        logging.info(f"[p{pid}] Channels: {len(channels)}")

        # per-channel modeling
        summary_rows = []
        ch_iter = tqdm(channels, desc=f"p{pid} modeling", leave=False) if not args.no_tqdm else channels
        for ch in ch_iter:
            ch_res = run_univariate_channel(
                feat_df, ch, patient_dir, le, feature_cols=feature_cols,
                p0=p0, k_grid=(5,8,10), use_tqdm=not args.no_tqdm
            )
            for row in ch_res:
                row["patient"] = pid
                row["task"] = "binary" if args.binary else "multiclass"
                row["feature_mode"] = args.feature_mode
                summary_rows.append(row)
                all_rows.append(row)

        # patient summary
        pd.DataFrame(summary_rows).sort_values(["model","accuracy"], ascending=[True, False]) \
            .to_csv(patient_dir / "summary.csv", index=False)

    # cross-patient summary at root
    if all_rows:
        pd.DataFrame(all_rows).sort_values(["patient","model","accuracy"], ascending=[True, True, False]) \
            .to_csv(out_root / "summary_all_patients.csv", index=False)

    logging.info("=== All done. See per-patient folders like pN_binary_spi_only under the output root. ===")

if __name__ == "__main__":
    main()
