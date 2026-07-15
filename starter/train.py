"""Skeleton: prosodic features + classifier. Runs as-is, scores poorly ON
PURPOSE. Your hour goes into extract_features() and what you learn from
your errors.

    python train.py --data_dir eot_data/english --out predictions.csv

Ideas worth testing (this is the assignment, not a checklist):
  - F0 slope over the last voiced region (statements fall, continuations
    often stay level or rise)
  - final-syllable lengthening: last voiced stretch duration vs the
    speaker's average
  - energy decay rate into the pause
  - speaking-rate context, position of the pause within the turn so far
  - anything you discover by LISTENING to your misclassified pauses
"""
import argparse
import csv
import os
import joblib
import librosa
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupShuffleSplit
from sklearn.ensemble import RandomForestClassifier

from features import load_wav, speech_before, frame_energy_db, f0_contour


def extract_features(x, sr, pause_start):
    """Features from audio STRICTLY BEFORE pause_start."""
    seg = speech_before(x, sr, pause_start, window_s=1.5)
    
    # 1. Fallback size increased to 13 (8 base features + 5 MFCCs)
    if len(seg) < sr // 10:
        return np.zeros(13, dtype=np.float32)

    e = frame_energy_db(seg, sr)
    f0 = f0_contour(seg, sr)
    voiced_idx = np.where(f0 > 0)[0]

    final_energy = e[-5:].mean() if len(e) >= 5 else 0.0
    if len(e) >= 2:
        energy_slope = np.polyfit(np.arange(min(15, len(e))), e[-15:], 1)[0]
    else:
        energy_slope = 0.0

    if len(voiced_idx) >= 4:
        gaps = np.diff(voiced_idx)
        split_points = np.where(gaps > 2)[0] 
        if len(split_points) > 0:
            last_block_idx = voiced_idx[split_points[-1] + 1:]
        else:
            last_block_idx = voiced_idx
            
        if len(last_block_idx) < 3:
            last_block_idx = voiced_idx[-5:]
            
        last_f0 = f0[last_block_idx]
        
        f0_slope = np.polyfit(np.arange(len(last_f0)), last_f0, 1)[0]
        final_voiced_len = len(last_block_idx)
        f0_drop = last_f0[0] - last_f0[-1]
        
        # NEW: Pitch Variance (Low variance = filler word like "um")
        f0_variance = np.var(last_f0)
    else:
        f0_slope = 0.0
        final_voiced_len = 0.0
        f0_drop = 0.0
        f0_variance = 0.0
        
    context = len(seg) / sr
    zcr = librosa.feature.zero_crossing_rate(seg)[0]
    tempo_proxy = zcr.mean() if len(zcr) > 0 else 0.0

    # NEW: MFCCs (Captures the acoustic shape/timbre of the voice)
    mfccs = librosa.feature.mfcc(y=seg, sr=sr, n_mfcc=5)
    mfcc_means = mfccs.mean(axis=1)

    # Compile array
    base_features = [
        final_energy,        
        energy_slope,        
        f0_slope,            
        f0_drop,             
        final_voiced_len,    
        context,
        tempo_proxy,
        f0_variance          # Added variance
    ]
    
    # Return the 8 base features combined with the 5 MFCCs
    return np.concatenate((base_features, mfcc_means)).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--out", default="predictions.csv")
    args = ap.parse_args()

    rows = list(csv.DictReader(open(os.path.join(args.data_dir, "labels.csv"))))
    cache = {}
    X, y, groups, keys = [], [], [], []
    for r in rows:
        path = os.path.join(args.data_dir, r["audio_file"])
        if path not in cache:
            cache[path] = load_wav(path)
        x, sr = cache[path]
        X.append(extract_features(x, sr, float(r["pause_start"])))
        y.append(1 if r["label"] == "eot" else 0)
        groups.append(r["turn_id"])
        keys.append((r["turn_id"], r["pause_index"]))
    X, y = np.array(X), np.array(y)

    # quick sanity check on held-out TURNS (never split a turn across sets)
    tr, te = next(GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=0)
                  .split(X, y, groups))
    # Tuned hyperparameters for better edge-case detection
    clf = RandomForestClassifier(
        n_estimators=200, 
        max_depth=10, 
        min_samples_leaf=2, 
        class_weight="balanced", 
        random_state=42
    )
    clf.fit(X[tr], y[tr])
    print(f"held-out turn accuracy: {clf.score(X[te], y[te]):.3f} "
          f"(chance ~ {max(np.mean(y), 1-np.mean(y)):.3f})")

    # refit on everything, write predictions for the scorer
    clf.fit(X, y)
    
    joblib.dump(clf, 'eot_model.pkl')  # <--- ADD THIS EXACT LINE HERE
    
    p = clf.predict_proba(X)[:, 1]
    with open(args.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["turn_id", "pause_index", "p_eot"])
        for (tid, pi), pi_p in zip(keys, p):
            w.writerow([tid, pi, f"{pi_p:.4f}"])
    print(f"wrote {len(keys)} predictions -> {args.out}")
    print("NOTE for your final predict.py: it must load a SAVED model and "
          "predict on unseen data, not refit like this sanity script.")


if __name__ == "__main__":
    main()

    