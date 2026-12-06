#pragma once
#include <math.h>

// ============================================================================
// Petcupilot — Pluggable Edge-AI Model Header (model_rf.h)
//
// Feature order in feat[12] (computed over 1.0 s = 200 samples @ 200 Hz):
//   [0] band_low_ratio        : 4-12 Hz vertical energy / total 4-100 Hz energy
//   [1] band_mid_ratio        : 12-35 Hz vertical energy / total 4-100 Hz energy
//   [2] band_high_ratio       : 35-100 Hz vertical energy / total 4-100 Hz energy
//   [3] zcr_vert              : Zero-crossing rate of high-pass vertical accel (0..1)
//   [4] crest_vert            : Peak |v_hp| / RMS(v_hp)
//   [5] kurtosis_vert         : Excess kurtosis of v_hp (clamped to [-2, 20])
//   [6] horiz_vert_vib_ratio  : RMS(h_hp) / RMS(v_hp)
//   [7] gyro_accel_vib_ratio  : RMS(gyro_hp) / (100 * RMS(v_hp))
//   [8] maneuver_horiz_peak_g : Peak sustained (<4 Hz) horizontal accel (g)
//   [9] jerk_rms_gps          : 3D RMS jerk (g/s)
//  [10] yaw_steer_peak_dps    : Peak sustained (<4 Hz) angular rate (deg/s)
//  [11] gyro_std_dps          : Angular rate standard deviation (deg/s)
//
// Class indices:
//   0 = SMOOTH_PAVEMENT
//   1 = COBBLESTONES
//   2 = ROUGH_LOOSE
//   3 = HARSH_MANEUVER
//
// NOTE: Before ML training, MODEL_IS_TRAINED = 0 provides a clean normalized
// shape + kinematics baseline so you can test hardware, alerts, and SD logging
// immediately. Running `train_and_export.py` overwrites this file with the
// trained Shallow Random Forest trees and calibrated speed-proxy references.
// ============================================================================

#define MODEL_IS_TRAINED 0

// Per-surface reference RMS(v_hp) [g] corresponding to "fast" toy-wheel roll
// (calibrated automatically from training data by train_and_export.py)
static constexpr float SURFACE_FAST_VIB_G[3] = {
  0.22f,  // 0: SMOOTH_PAVEMENT fast-roll vertical HP RMS (g)
  0.55f,  // 1: COBBLESTONES fast-roll vertical HP RMS (g)
  0.75f   // 2: ROUGH_LOOSE fast-roll vertical HP RMS (g)
};

static inline void predictModelProbs(const float feat[12], float probs[4]) {
  const float lowRatio   = feat[0];
  const float midRatio   = feat[1];
  const float highRatio  = feat[2];
  const float crest      = feat[4];
  const float kurt       = feat[5];
  const float hvRatio    = feat[6];
  const float manPeakG   = feat[8];
  const float jerkRms    = feat[9];
  const float steerPeak  = feat[10];

  // Baseline unnormalized scores using dimensionless spectral/shape features
  // (replaced by generated Random Forest C trees once CSVs are collected)
  float sSmooth = 1.4f * (1.0f - fabsf(crest - 2.6f) * 0.25f) - 0.15f * fmaxf(0.0f, kurt - 1.0f);
  float sCobble = 1.5f * (lowRatio + 0.5f * midRatio) + 0.18f * fmaxf(0.0f, kurt) + 0.12f * fmaxf(0.0f, crest - 3.0f);
  float sRough  = 1.6f * highRatio + 0.55f * hvRatio + 0.15f * fmaxf(0.0f, crest - 3.2f);
  float sHarsh  = 3.2f * fmaxf(0.0f, manPeakG - 0.22f)
                + 0.015f * fmaxf(0.0f, steerPeak - 45.0f)
                + 0.04f * fmaxf(0.0f, jerkRms - 8.0f);

  float logits[4] = { sSmooth, sCobble, sRough, sHarsh };
  float maxL = logits[0];
  for (int i = 1; i < 4; i++) {
    if (logits[i] > maxL) maxL = logits[i];
  }

  float sumExp = 0.0f;
  for (int i = 0; i < 4; i++) {
    probs[i] = expf(logits[i] - maxL);
    sumExp += probs[i];
  }
  for (int i = 0; i < 4; i++) {
    probs[i] /= (sumExp + 1e-6f);
  }
}
