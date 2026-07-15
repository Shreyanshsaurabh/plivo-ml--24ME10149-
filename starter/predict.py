import argparse
import csv
import os
import joblib
import numpy as np
import librosa
from features import load_wav, speech_before, frame_energy_db, f0_contour

# --- COPY YOUR EXACT extract_features FUNCTION HERE ---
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
# ------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--out", default="predictions.csv")
    args = ap.parse_args()

    # 1. Load the pre-trained model
    clf = joblib.load('eot_model.pkl')

    # 2. Process the target directory
    rows = list(csv.DictReader(open(os.path.join(args.data_dir, "labels.csv"))))
    cache = {}
    keys = []
    X = []
    
    for r in rows:
        path = os.path.join(args.data_dir, r["audio_file"])
        if path not in cache:
            cache[path] = load_wav(path)
        x, sr = cache[path]
        
        # Extract features ensuring causality
        features = extract_features(x, sr, float(r["pause_start"]))
        X.append(features)
        keys.append((r["turn_id"], r["pause_index"]))
        
    # 3. Predict and write output
    X = np.array(X)
    p = clf.predict_proba(X)[:, 1]
    
    with open(args.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["turn_id", "pause_index", "p_eot"])
        for (tid, pi), pi_p in zip(keys, p):
            w.writerow([tid, pi, f"{pi_p:.4f}"])
            
    print(f"wrote {len(keys)} predictions -> {args.out}")

if __name__ == "__main__":
    main()