"""
IoT sensor anomaly detection on a real industrial machine-temperature stream.

Dataset: Numenta Anomaly Benchmark (NAB), realKnownCause/machine_temperature_system_failure.csv
  - Temperature sensor on a large industrial machine, one reading every 5 minutes (Dec 2013 - Feb 2014)
  - 4 labelled anomaly windows, including a planned shutdown and a catastrophic failure

Three unsupervised detectors are compared, from simplest to most complex:
  1. Rolling z-score (statistical baseline)
  2. Isolation Forest on sliding-window features
  3. Autoencoder (small neural net) that flags windows it cannot reconstruct

All models are trained ONLY on the first week of data (assumed normal), mimicking a
device that learns "normal" after installation. Each is also measured for model size
and inference time, which matter for edge deployment.
"""
import json, pickle, time
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import IsolationForest
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)
FILE = "realKnownCause/machine_temperature_system_failure.csv"

WINDOW = 12            # 12 readings x 5 min = 1 hour of context
TRAIN_DAYS = 7         # learn "normal" from the first week
THRESH_PCT = 99.5      # alert when score exceeds 99.5th percentile of training scores
MERGE_GAP = 12         # alerts within 1 hour of each other count as one event


def load():
    df = pd.read_csv(DATA / "machine_temperature_system_failure.csv", parse_dates=["timestamp"])
    windows = json.load(open(DATA / "combined_windows.json"))[FILE]
    df["label"] = 0
    for start, end in windows:
        df.loc[df.timestamp.between(pd.Timestamp(start), pd.Timestamp(end)), "label"] = 1
    return df, [(pd.Timestamp(s), pd.Timestamp(e)) for s, e in windows]


def sliding_windows(x, w):
    """Shape (n - w + 1, w): each row is the last w readings ending at that point."""
    return np.lib.stride_tricks.sliding_window_view(x, w)


def window_features(win):
    """Summary features per window: level, spread, trend, range, last change."""
    return np.column_stack([
        win.mean(1), win.std(1), win[:, -1] - win[:, 0],
        win.max(1) - win.min(1), win[:, -1] - win[:, -2],
    ])


# ---------- detectors: each returns (scores for every window, fitted model) ----------

def zscore_detector(values, train_mask):
    s = pd.Series(values)
    mean = s.rolling(288, min_periods=WINDOW).mean()   # 1-day rolling mean
    std = s.rolling(288, min_periods=WINDOW).std()
    z = ((s - mean) / std).abs().fillna(0).to_numpy()
    return z[WINDOW - 1:], {"mean_std_window": 288}


def iforest_detector(feats, train_mask):
    scaler = StandardScaler().fit(feats[train_mask])
    model = IsolationForest(n_estimators=100, random_state=42).fit(scaler.transform(feats[train_mask]))
    scores = -model.score_samples(scaler.transform(feats))   # higher = more anomalous
    return scores, (scaler, model)


def autoencoder_detector(win, train_mask):
    scaler = StandardScaler().fit(win[train_mask])
    X = scaler.transform(win)
    # 12 -> 6 -> 3 -> 6 -> 12 bottleneck: must compress an hour of readings into 3 numbers
    model = MLPRegressor(hidden_layer_sizes=(6, 3, 6), max_iter=500, random_state=42)
    model.fit(X[train_mask], X[train_mask])
    errors = ((model.predict(X) - X) ** 2).mean(1)            # reconstruction error
    return errors, (scaler, model)


# ---------- evaluation ----------

def to_events(flags, times):
    """Group flagged points into alert events (gaps shorter than MERGE_GAP are merged)."""
    idx = np.flatnonzero(flags)
    if len(idx) == 0:
        return []
    events, start, prev = [], idx[0], idx[0]
    for i in idx[1:]:
        if i - prev > MERGE_GAP:
            events.append((times[start], times[prev])); start = i
        prev = i
    events.append((times[start], times[prev]))
    return events


def evaluate(flags, times, labels, windows):
    events = to_events(flags, times)
    detected, early_hours = 0, []
    for ws, we in windows:
        hits = [s for s, e in events if s <= we and e >= ws]
        if hits:
            detected += 1
            early_hours.append((min(hits) - ws).total_seconds() / 3600)
    false_events = sum(not any(s <= we and e >= ws for ws, we in windows) for s, e in events)
    tp = int((flags & (labels == 1)).sum())
    precision = tp / max(flags.sum(), 1)
    recall = tp / max((labels == 1).sum(), 1)
    return {
        "windows_detected": f"{detected}/{len(windows)}",
        "false_alarm_events": int(false_events),
        "point_precision": round(precision, 3),
        "point_recall": round(recall, 3),
        "hours_from_window_start_to_first_alert": [round(h, 1) for h in early_hours],
    }


def edge_profile(predict_fn, X, model_obj):
    size_kb = len(pickle.dumps(model_obj)) / 1024
    t0 = time.perf_counter()
    for _ in range(200):
        predict_fn(X[-1:])                                     # one window at a time, as on a device
    latency_ms = (time.perf_counter() - t0) / 200 * 1000
    return round(size_kb, 1), round(latency_ms, 3)


def main():
    df, windows = load()
    values = df.value.to_numpy()
    times = df.timestamp.iloc[WINDOW - 1:].reset_index(drop=True)
    labels = df.label.iloc[WINDOW - 1:].to_numpy()
    win = sliding_windows(values, WINDOW)
    feats = window_features(win)
    train_mask = (times < times.iloc[0] + pd.Timedelta(days=TRAIN_DAYS)).to_numpy()
    print(f"{len(df)} readings, training on first {train_mask.sum()} windows ({TRAIN_DAYS} days)")
    assert labels[train_mask].sum() == 0, "training period must contain no labelled anomalies"

    results, all_scores = {}, {}
    z_scores, z_obj = zscore_detector(values, train_mask)
    if_scores, if_obj = iforest_detector(feats, train_mask)
    ae_scores, ae_obj = autoencoder_detector(win, train_mask)

    runs = {
        "Rolling z-score": (z_scores, z_obj, lambda x: np.abs((x - x.mean()) / (x.std() + 1e-9)), win),
        "Isolation Forest": (if_scores, if_obj, lambda x: if_obj[1].score_samples(if_obj[0].transform(x)), feats),
        "Autoencoder": (ae_scores, ae_obj, lambda x: ae_obj[1].predict(ae_obj[0].transform(x)), win),
    }
    for name, (scores, obj, fn, X) in runs.items():
        thresh = np.percentile(scores[train_mask], THRESH_PCT)
        flags = scores > thresh
        flags[train_mask] = False                              # only evaluate after training period
        res = evaluate(flags, times, labels, windows)
        res["model_size_kb"], res["latency_ms_per_window"] = edge_profile(fn, X, obj)
        results[name] = res
        all_scores[name] = (scores, thresh, flags)

    print(json.dumps(results, indent=2))
    json.dump(results, open(OUT / "metrics.json", "w"), indent=2)
    plot(df, times, windows, all_scores, train_mask)


def plot(df, times, windows, all_scores, train_mask):
    fig, axes = plt.subplots(4, 1, figsize=(14, 11), sharex=True)
    axes[0].plot(df.timestamp, df.value, lw=0.6, color="#333")
    axes[0].set_ylabel("Temperature")
    axes[0].set_title("Industrial machine temperature: labelled failure windows (red) and detector alerts")
    axes[0].axvspan(times.iloc[0], times[train_mask].iloc[-1], color="#4a90d9", alpha=0.12, label="training (normal)")
    for ax, (name, (scores, thresh, flags)) in zip(axes[1:], all_scores.items()):
        ax.plot(times, scores, lw=0.6, color="#555")
        ax.axhline(thresh, color="orange", ls="--", lw=1, label="threshold")
        ax.scatter(times[flags], scores[flags], s=4, color="crimson", zorder=3, label="alert")
        ax.set_ylabel(name, fontsize=9)
        ax.set_yscale("symlog") if name == "Autoencoder" else None
    for ax in axes:
        for s, e in windows:
            ax.axvspan(s, e, color="red", alpha=0.1)
    axes[0].legend(loc="lower left"); axes[1].legend(loc="upper left")
    plt.tight_layout()
    plt.savefig(OUT / "detections.png", dpi=130)
    print(f"Saved {OUT / 'detections.png'}")


if __name__ == "__main__":
    main()
