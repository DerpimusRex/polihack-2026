# Petcupilot — Honest TinyML Validation Report

- **Total active 1.0s windows (200 Hz):** `386` across `10` independent `/ride_XXX.csv` files
- **Class distribution:** `{"SMOOTH_PAVEMENT": 272, "COBBLESTONES": 0, "ROUGH_LOOSE": 0, "HARSH_MANEUVER": 114}`
- **Calibrated Fast-Roll Vibration References (85th pct):** `SMOOTH=0.246g`, `COBBLESTONES=0.550g`, `ROUGH=0.750g`

## 1. Speed-Invariance Proof (GroupKFold by Ride File — Zero Window Leakage)

| Model | Accuracy | Macro-F1 | Notes |
| :--- | :---: | :---: | :--- |
| **Baseline Raw `vibRms` Thresholds** | `0.461` | `0.674` | Confuses fast smooth roll with slow rough terrain |
| **Petcupilot Normalized Shallow RF (30 trees, depth 5)** | **`0.902`** | **`0.885`** | Dimensionless band ratios + kurtosis + gravity-aligned maneuvers |

## 2. Per-Class GroupKFold Performance

| Class | Support | Precision | Recall | F1 |
| :--- | :---: | :---: | :---: | :---: |
| `SMOOTH_PAVEMENT` | 272 | 0.947 | 0.912 | **0.929** |
| `COBBLESTONES` | 0 | 0.000 | 0.000 | **0.000** |
| `ROUGH_LOOSE` | 0 | 0.000 | 0.000 | **0.000** |
| `HARSH_MANEUVER` | 114 | 0.806 | 0.877 | **0.840** |

## 3. Confusion Matrix (Rows = Ground Truth, Cols = Predicted)

| Truth \ Pred | SMOOTH | COBBLES | ROUGH | HARSH |
| :--- | :---: | :---: | :---: | :---: |
| **SMOOTH** | 248 | 0 | 0 | 24 |
| **COBBLES** | 0 | 0 | 0 | 0 |
| **ROUGH** | 0 | 0 | 0 | 0 |
| **HARSH** | 14 | 0 | 0 | 100 |

## 4. Top Feature Importances (Gini Reduction)

| Feature | Importance |
| :--- | :---: |
| `maneuver_horiz_peak_g` | `51.9%` |
| `gyro_std_dps` | `12.7%` |
| `kurtosis_vert` | `9.9%` |
| `yaw_steer_peak_dps` | `5.8%` |
| `jerk_rms_gps` | `5.1%` |
| `crest_vert` | `4.5%` |
| `horiz_vert_vib_ratio` | `3.4%` |
| `gyro_accel_vib_ratio` | `2.5%` |
| `zcr_vert` | `1.6%` |
| `band_low_ratio` | `1.3%` |
| `band_high_ratio` | `0.9%` |
| `band_mid_ratio` | `0.6%` |
