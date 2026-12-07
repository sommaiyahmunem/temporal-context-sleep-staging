"""p2_common.py - Phase 2 shared code (Wafa): features, RF CV with probabilities,
HMM/Viterbi smoothing, evaluation, corruptions, robustness runner.
Feature definitions are copied from Phase 1 notebook 01 so results stay identical."""
import re
import time
import zlib
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import welch
from scipy.stats import kurtosis
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix, f1_score

SEED = 42
STAGES = ["W", "N1", "N2", "N3", "REM"]
N_CLASSES = 5
LABELS = list(range(N_CLASSES))
GROUPS = ["healthy", "patient", "all"]
EPOCH_MIN = 0.5
SCALP_ORDER = ["F3", "C3", "O1", "F4", "C4", "O2"]
SINGLE_PREFERENCE = ["C4", "C3"]
PROBA_COLS = [f"p{k}" for k in range(N_CLASSES)]

# ----------------------------------------------------------------- data loading
def _electrode(name):
    n = str(name).upper().replace("EEG", "").strip()
    m = re.match(r"^([A-Z]+\d+)", n)
    return m.group(1) if m else ""


def select_channels(ch_names, config):
    elec = [_electrode(c) for c in ch_names]
    config = config.upper()
    if config == "SINGLE":
        for want in SINGLE_PREFERENCE:
            if want in elec:
                return [elec.index(want)]
        raise ValueError(f"No C4 or C3 in {list(ch_names)}")
    idx = [elec.index(e) for e in SCALP_ORDER if e in elec]
    if len(idx) != 6:
        raise ValueError(f"MULTI needs six derivations in {list(ch_names)}")
    return idx


def load_subject(sid, data_dir):
    with np.load(Path(data_dir) / f"{sid}.npz", allow_pickle=True) as z:
        d = {k: z[k] for k in z.files}
    d["ch_names"] = [str(c) for c in d["ch_names"]]
    d["labels"] = d["labels"].astype(int)
    d["sfreq"] = float(d["sfreq"])
    return d


def load_splits(data_dir):
    sp = pd.read_csv(Path(data_dir) / "splits.csv", dtype={"subject_id": str})
    if "group" not in sp.columns:
        subj = pd.read_csv(Path(data_dir) / "subjects.csv", dtype={"subject_id": str})
        sp = sp.merge(subj[["subject_id", "group"]], on="subject_id", how="left")
    return sp.sort_values("subject_id").reset_index(drop=True)


def load_labels(splits, data_dir):
    out = {}
    for sid in splits["subject_id"]:
        with np.load(Path(data_dir) / f"{sid}.npz", allow_pickle=False) as z:
            out[sid] = z["labels"].astype(int)
    return out

# ------------------------------------------------------------------- features
BANDS = {"delta": (0.5, 4.0), "theta": (4.0, 8.0), "alpha": (8.0, 13.0), "beta": (13.0, 30.0)}
TOTAL_BAND = (0.5, 30.0)
FEATURES_PER_CHANNEL = [f"rel_{b}" for b in BANDS] + ["variance", "hjorth_mobility",
                                                       "hjorth_complexity", "kurtosis"]


def band_powers(x, sfreq):
    freqs, psd = welch(x, fs=sfreq, nperseg=int(2 * sfreq), noverlap=int(sfreq), axis=-1)
    df = freqs[1] - freqs[0]
    tm = (freqs >= TOTAL_BAND[0]) & (freqs < TOTAL_BAND[1])
    total = psd[..., tm].sum(-1) * df
    total = np.where(total > 0, total, np.nan)
    out = []
    for lo, hi in BANDS.values():
        m = (freqs >= lo) & (freqs < hi)
        out.append(psd[..., m].sum(-1) * df / total)
    return np.stack(out, axis=-1)


def hjorth(x):
    dx = np.diff(x, axis=-1)
    ddx = np.diff(dx, axis=-1)
    vx, vdx, vddx = x.var(-1), dx.var(-1), ddx.var(-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        mob = np.sqrt(vdx / vx)
        comp = np.sqrt(vddx / vdx) / mob
    return vx, mob, comp


def extract_features(epochs, sfreq, ch_roles):
    x = epochs.astype(np.float64, copy=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rel = band_powers(x, sfreq)
        act, mob, comp = hjorth(x)
        kurt = kurtosis(x, axis=-1, fisher=True)
    feats = np.concatenate([rel, act[..., None], mob[..., None], comp[..., None], kurt[..., None]], -1)
    X = feats.reshape(len(x), -1).astype(np.float32)
    names = [f"{ch}_{f}" for ch in ch_roles for f in FEATURES_PER_CHANNEL]
    return X, names


def _roles(chans):
    return [c.upper().replace("EEG", "").strip().split("-")[0] for c in chans]


def clean_X(X):
    return np.where(np.isfinite(X), X, np.nan)


def subject_features(sid, config, data_dir, cache_dir):
    src = Path(data_dir) / f"{sid}.npz"
    cache = Path(cache_dir) / config.upper() / f"{sid}.npz"
    if cache.exists() and cache.stat().st_mtime >= src.stat().st_mtime:
        with np.load(cache, allow_pickle=True) as z:
            return z["X"], z["y"]
    d = load_subject(sid, data_dir)
    idx = select_channels(d["ch_names"], config)
    X, _ = extract_features(d["epochs"][:, idx, :], d["sfreq"], _roles([d["ch_names"][i] for i in idx]))
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, X=X, y=d["labels"])
    return X, d["labels"]


def load_all(splits, config, data_dir, cache_dir):
    """dict sid -> (X, y, epoch_idx), same filtering as Phase 1."""
    data = {}
    for sid in splits["subject_id"]:
        X, y = subject_features(sid, config, data_dir, cache_dir)
        X = clean_X(X)
        keep = (y >= 0) & (y < N_CLASSES)
        data[sid] = (X[keep], y[keep], np.flatnonzero(keep))
    return data


def build_X(X, k, add_z):
    """Context features: epochs t-k..t+k (edge-padded) [+ per-subject whole-night z-score].
    MUST match Sommaiyah's notebook 04 (baseline k=0 uses add_z=False)."""
    n = len(X)
    parts = [X[np.clip(np.arange(n) + o, 0, n - 1)] for o in range(-k, k + 1)]
    if add_z:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            mu, sd = np.nanmean(X, 0), np.nanstd(X, 0)
        sd = np.where(np.isfinite(sd) & (sd > 0), sd, 1.0)
        parts.append((X - mu) / sd)
    return np.concatenate(parts, 1)

# ------------------------------------------------------------------------ RF
def build_rf(n_estimators=500, n_jobs=-1):
    return make_pipeline(SimpleImputer(strategy="median"),
                         RandomForestClassifier(n_estimators=n_estimators, class_weight="balanced",
                                                random_state=SEED, n_jobs=n_jobs))


def _proba(model, X):
    p = np.zeros((len(X), N_CLASSES))
    p[:, model[-1].classes_] = model.predict_proba(X)
    return p


def rf_cv_proba(data, splits, k=0, add_z=None, n_estimators=500, n_jobs=-1):
    """Subject-wise CV; returns subject_id, epoch_idx, y_true, y_pred, p0..p4."""
    add_z = (k > 0) if add_z is None else add_z
    rows = []
    for fold in sorted(splits["fold"].unique()):
        te = splits.loc[splits["fold"] == fold, "subject_id"].tolist()
        tr = splits.loc[splits["fold"] != fold, "subject_id"].tolist()
        t0 = time.time()
        Xtr = np.concatenate([build_X(data[s][0], k, add_z) for s in tr])
        ytr = np.concatenate([data[s][1] for s in tr])
        model = build_rf(n_estimators, n_jobs).fit(Xtr, ytr)
        for s in te:
            X, y, ep = data[s]
            p = _proba(model, build_X(X, k, add_z))
            df = pd.DataFrame(p, columns=PROBA_COLS)
            df.insert(0, "y_pred", p.argmax(1)); df.insert(0, "y_true", y)
            df.insert(0, "epoch_idx", ep); df.insert(0, "subject_id", s)
            rows.append(df)
        print(f"  fold {fold}: test {te} ({time.time() - t0:.0f}s)")
    return pd.concat(rows, ignore_index=True)

# ------------------------------------------------------------------------ HMM
def fit_hmm(label_seqs, alpha=1.0):
    """Transition matrix, initial dist and class prior from TRAINING subjects only."""
    A = np.full((N_CLASSES, N_CLASSES), alpha)
    pi = np.full(N_CLASSES, alpha)
    prior = np.full(N_CLASSES, alpha)
    for y in label_seqs:
        np.add.at(A, (y[:-1], y[1:]), 1)
        pi[y[0]] += 1
        prior += np.bincount(y, minlength=N_CLASSES)
    return {"A": A / A.sum(1, keepdims=True), "pi": pi / pi.sum(), "prior": prior / prior.sum()}


def viterbi(log_emit, logA, logpi):
    n, K = log_emit.shape
    delta = np.empty((n, K)); psi = np.zeros((n, K), dtype=int)
    delta[0] = logpi + log_emit[0]
    for t in range(1, n):
        s = delta[t - 1][:, None] + logA
        psi[t] = s.argmax(0)
        delta[t] = s.max(0) + log_emit[t]
    path = np.empty(n, dtype=int); path[-1] = delta[-1].argmax()
    for t in range(n - 1, 0, -1):
        path[t - 1] = psi[t, path[t]]
    return path


def hmm_smooth(proba, hmm, prior_power=1.0):
    """Scaled likelihood = p(y|x) / prior^prior_power, then Viterbi."""
    le = np.log(np.clip(proba, 1e-6, 1.0)) - prior_power * np.log(hmm["prior"])
    return viterbi(le, np.log(hmm["A"]), np.log(hmm["pi"]))


def apply_hmm(proba_df, splits, labels, prior_power=1.0):
    """Viterbi per test subject; transitions fitted on the training folds only."""
    out = []
    for fold in sorted(splits["fold"].unique()):
        te = splits.loc[splits["fold"] == fold, "subject_id"].tolist()
        tr = splits.loc[splits["fold"] != fold, "subject_id"].tolist()
        assert not set(te) & set(tr)
        hmm = fit_hmm([labels[s] for s in tr])
        for s in te:
            sub = proba_df[proba_df.subject_id == s].sort_values("epoch_idx")
            path = hmm_smooth(sub[PROBA_COLS].to_numpy(), hmm, prior_power)
            out.append(pd.DataFrame({"subject_id": s, "epoch_idx": sub.epoch_idx.values,
                                     "y_true": sub.y_true.values, "y_pred": path}))
    return pd.concat(out, ignore_index=True)

# ------------------------------------------------------------------ evaluation
def safe_kappa(a, b):
    return cohen_kappa_score(a, b, labels=LABELS) if len(np.unique(np.r_[a, b])) > 1 else np.nan


def sens_spec(cm):
    tp = np.diag(cm).astype(float); fn = cm.sum(1) - tp; fp = cm.sum(0) - tp
    tn = cm.sum() - tp - fn - fp
    with np.errstate(invalid="ignore", divide="ignore"):
        return tp / (tp + fn), tn / (tn + fp)


def evaluate_pred(pred, splits, model):
    """Phase 1 metric columns for healthy / patient / all. Returns (metrics, cms, per_subject)."""
    pred = pred.copy()
    pred["group"] = pred.subject_id.map(splits.set_index("subject_id")["group"])
    rows, cms, subj = [], {}, []
    for g in GROUPS:
        sel = pred if g == "all" else pred[pred.group == g]
        yt, yp = sel.y_true.to_numpy(), sel.y_pred.to_numpy()
        ks = pd.DataFrame([(s, safe_kappa(d.y_true, d.y_pred)) for s, d in sel.groupby("subject_id")],
                          columns=["subject_id", "kappa"])
        cm = confusion_matrix(yt, yp, labels=LABELS)
        se, sp = sens_spec(cm)
        diff = yp.astype(float) - yt
        row = {"model": model, "group": g, "n_subjects": sel.subject_id.nunique(), "n_epochs": len(sel),
               "kappa_mean": ks.kappa.mean(), "kappa_sd": ks.kappa.std(ddof=1),
               "kappa_pooled": safe_kappa(yt, yp), "accuracy": accuracy_score(yt, yp),
               "macro_f1": f1_score(yt, yp, labels=LABELS, average="macro", zero_division=0),
               "stage_MAE": np.abs(diff).mean(), "stage_RMSE": np.sqrt((diff ** 2).mean())}
        for i, s in enumerate(STAGES):
            row[f"sens_{s}"] = se[i]; row[f"spec_{s}"] = sp[i]
        rows.append(row); cms[g] = cm
        if g != "all":
            ks.insert(0, "model", model); ks["group"] = g; subj.append(ks)
    return pd.DataFrame(rows), cms, pd.concat(subj, ignore_index=True)


def flicker_stats(pred):
    """Transitions per night and isolated one-epoch flickers (y[t-1]==y[t+1]!=y[t])."""
    tr, fl, n = 0, 0, 0
    for _, d in pred.sort_values(["subject_id", "epoch_idx"]).groupby("subject_id"):
        y = d.y_pred.to_numpy()
        tr += int((y[1:] != y[:-1]).sum())
        fl += int(((y[:-2] == y[2:]) & (y[1:-1] != y[:-2])).sum())
        n += 1
    return {"transitions_per_night": tr / n, "flickers_per_night": fl / n}

# -------------------------------------------------------------- corruptions
def _electrode_loss(ep, frac, rng, independent=True):
    """Set random contiguous segments (2-15 min) flat/zero until `frac` of the night is lost.
    independent=True: each channel loses contact in its own segments."""
    n, c, t = ep.shape
    sf = t / 30.0
    total = n * t
    cont = ep.transpose(1, 0, 2).reshape(c, total).copy()
    target = int(round(frac * total))

    def make_mask():
        m = np.zeros(total, bool)
        while m.sum() < target:
            L = int(rng.randint(int(2 * 60 * sf), int(15 * 60 * sf) + 1))
            L = min(L, target - int(m.sum()), total)
            s = int(rng.randint(0, total - L + 1))
            m[s:s + L] = True
        return m

    shared = None if independent else make_mask()
    for ch in range(c):
        cont[ch, make_mask() if independent else shared] = 0.0
    return cont.reshape(c, n, t).transpose(1, 0, 2)


def _channel_dropout(ep, n_drop, rng):
    out = ep.copy()
    chs = rng.choice(ep.shape[1], size=n_drop, replace=False)
    out[:, chs, :] = 0.0
    return out


def corrupt(epochs, kind, level, rng):
    """epochs: (n_epochs, n_ch, n_times). Returns corrupted copy.
    Wafa: electrode_loss (level = fraction, e.g. 0.1), channel_dropout (level = #channels).
    Sommaiyah: noise, saturation - paste her functions into the two branches below."""
    if kind == "clean" or level == 0:
        return epochs
    if kind == "electrode_loss":
        return _electrode_loss(epochs, level, rng)
    if kind == "channel_dropout":
        return _channel_dropout(epochs, int(level), rng)
    if kind in ("noise", "saturation"):
        raise NotImplementedError("Paste Sommaiyah's function for " + kind)
    raise ValueError(kind)


def cond_seed(sid, kind, level):
    return (SEED + zlib.crc32(f"{sid}|{kind}|{level}".encode())) % (2 ** 32)

# ----------------------------------------------------------- robustness runner
def run_robustness(config, ks, splits, data, labels, conditions, data_dir,
                   prior_power=1.0, n_estimators=500, n_jobs=-1):
    """Train on clean data per fold, corrupt ONLY test signals, re-extract features, predict.
    conditions: list of (kind, level). Returns per-epoch predictions (RF and RF+HMM)."""
    out = []
    for fold in sorted(splits["fold"].unique()):
        te = splits.loc[splits["fold"] == fold, "subject_id"].tolist()
        tr = splits.loc[splits["fold"] != fold, "subject_id"].tolist()
        t0 = time.time()
        hmm = fit_hmm([labels[s] for s in tr])
        models = {}
        for k in ks:
            Xtr = np.concatenate([build_X(data[s][0], k, k > 0) for s in tr])
            ytr = np.concatenate([data[s][1] for s in tr])
            models[k] = build_rf(n_estimators, n_jobs).fit(Xtr, ytr)
        for s in te:
            d = load_subject(s, data_dir)
            idx = select_channels(d["ch_names"], config)
            roles = _roles([d["ch_names"][i] for i in idx])
            raw = d["epochs"][:, idx, :]
            _, y, ep = data[s]
            for kind, level in conditions:
                if kind == "channel_dropout" and config == "SINGLE":
                    continue
                if kind == "clean" or level == 0:
                    X0 = data[s][0]
                else:
                    c = corrupt(raw, kind, level, np.random.RandomState(cond_seed(s, kind, level)))
                    X0 = clean_X(extract_features(c, d["sfreq"], roles)[0])[ep]
                for k in ks:
                    p = _proba(models[k], build_X(X0, k, k > 0))
                    sm = hmm_smooth(p, hmm, prior_power)
                    out.append(pd.DataFrame({"config": config, "k": k, "kind": kind, "level": level,
                                             "subject_id": s, "epoch_idx": ep, "y_true": y,
                                             "rf": p.argmax(1), "rf_hmm": sm}))
        print(f"  [{config}] fold {fold} done ({time.time() - t0:.0f}s)")
    return pd.concat(out, ignore_index=True)


def summarize_robustness(raw, splits):
    """Long table: kappa per (config, k, method, kind, level, group) + drop vs clean."""
    rows = []
    for (cfg, k, kind, level), g in raw.groupby(["config", "k", "kind", "level"]):
        for method in ["rf", "rf_hmm"]:
            m, _, _ = evaluate_pred(g.assign(y_pred=g[method])[["subject_id", "epoch_idx", "y_true", "y_pred"]],
                                    splits, f"{cfg}_k{k}_{method}")
            for r in m.itertuples(index=False):
                rows.append({"config": cfg, "k": k, "method": method, "kind": kind, "level": level,
                             "group": r.group, "kappa_mean": r.kappa_mean, "kappa_sd": r.kappa_sd,
                             "kappa_pooled": r.kappa_pooled, "accuracy": r.accuracy,
                             "macro_f1": r.macro_f1, "sens_N1": r.sens_N1, "sens_REM": r.sens_REM})
    df = pd.DataFrame(rows)
    clean = (df[df.kind == "clean"].set_index(["config", "k", "method", "group"])["kappa_mean"]
             .rename("kappa_clean"))
    df = df.join(clean, on=["config", "k", "method", "group"])
    df["kappa_drop"] = df["kappa_clean"] - df["kappa_mean"]
    return df
