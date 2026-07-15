# Run Log

| Run | Model / Changes | English Delay (ms) | English Cutoffs | English AUC | Notes |
|-----|-----------------|--------------------|-----------------|-------------|-------|
| 1   | baseline.py     | 1600               | 0.0%            | 0.514       | Naive silence-only baseline. Agent relies entirely on the 1.6s timeout. 

| 2   | Added F0 slope, F0 drop, energy decay, and syllable length to extract_features | 1252               | 5.0%            | 0.596       | Model learned to fire early (1000ms delay) on falling pitch/energy, reducing wait time by 348ms. 
| 3   | Switched to RandomForestClassifier; added librosa zero-crossing rate (tempo) and absolute pause_start timing | 640               | 5.0%            | 0.970       | Massive improvement. RF handled the non-linear features perfectly. Ready for final submission. |