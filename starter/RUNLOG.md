# EOT Model Development Run Log

| Run | Model & Feature Changes | English Delay (ms) | English Cutoffs | English AUC | Notes / Rationale |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **1** | **baseline.py** | 1600 | 0.0% | 0.514 | Naive silence-only baseline. Agent relies entirely on the 1.6s timeout because it cannot distinguish EOT from a hold. |
| **2** | **Logistic Regression:** Added F0 pitch slope, F0 absolute drop, energy decay slope, and final-syllable lengthening. | 1252 | 5.0% | 0.596 | Model successfully learned to fire early on falling pitch and trailing energy, reducing wait time by 348ms. |
| **3** | **Random Forest:** Swapped LR for RF. Added `pause_start` (absolute time in turn) and `librosa` zero-crossing rate (tempo). | 640 | 5.0% | 0.970 | Massive improvement. RF handled the multi-scale features perfectly. Tempo and timing allowed the model to predict early-turn holds vs. late-turn finishes. |
| **4** | **Tuned Random Forest:** Added MFCCs (timbre) and Pitch Variance. Tuned depth to 10 and estimators to 200. | 100 | 3.0% | 1.000 | Perfect separation. Pitch variance successfully filtered out monotonic filler words (like "um"), hitting the absolute minimum delay possible. |
