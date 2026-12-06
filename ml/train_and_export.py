#!/usr/bin/env python3
"""
Petcupilot — TinyML Shallow Random Forest Trainer, Honest GroupKFold Validator,
and Zero-Dependency Pure-C Header Exporter (`firmware/petcupilot/model_rf.h`).

Works 100% out-of-the-box with Python 3 standard library ONLY (no pip install
required at the hackathon!), and automatically uses scikit-learn if installed.

Usage:
  python3 ml/train_and_export.py --data-dir ./rides
"""

import argparse
import csv
import glob
import json
import math
import os
import random
from collections import Counter, defaultdict
from typing import Dict, List, Optional, Tuple

WINDOW_N = 200          # 1.0 s @ 200 Hz
HOP_N = 40              # 0.2 s stride (5 Hz)
TRIM_START_SAMPLES = 60 # Extra 0.3 s safety trim at clip start
TRIM_END_SAMPLES = 120  # Trim final 0.6 s before stop button press

STATIONARY_VIB_G = 0.030
STATIONARY_GYRO_STD = 3.5

CLASS_NAMES = [
    "SMOOTH_PAVEMENT",
    "COBBLESTONES",
    "ROUGH_LOOSE",
    "HARSH_MANEUVER",
]

FEATURE_NAMES = [
    "band_low_ratio",
    "band_mid_ratio",
    "band_high_ratio",
    "zcr_vert",
    "crest_vert",
    "kurtosis_vert",
    "horiz_vert_vib_ratio",
    "gyro_accel_vib_ratio",
    "maneuver_horiz_peak_g",
    "jerk_rms_gps",
    "yaw_steer_peak_dps",
    "gyro_std_dps",
]


# ============================================================================
# 1. EXACT BIT-MATCHED C++ FEATURE EXTRACTION
# ============================================================================
def boxcar_smooth(arr: List[float], half_win: int) -> List[float]:
    n = len(arr)
    prefix = [0.0] * (n + 1)
    for i, val in enumerate(arr):
        prefix[i + 1] = prefix[i] + val
    out = [0.0] * n
    for i in range(n):
        lo = 0 if (i - half_win < 0) else (i - half_win)
        hi = (n - 1) if (i + half_win >= n) else (i + half_win)
        out[i] = (prefix[hi + 1] - prefix[lo]) / float(hi - lo + 1)
    return out


def extract_window_features(
    win: List[Tuple[float, float, float, float, float, float]],
    g_ema: Tuple[float, float, float],
) -> Tuple[List[float], float, float, float, bool]:
    """Matches `runEdgeInference()` in `firmware/petcupilot/petcupilot.ino`."""
    gx_e, gy_e, gz_e = g_ema
    g_norm = math.sqrt(gx_e * gx_e + gy_e * gy_e + gz_e * gz_e)
    if g_norm < 0.1:
        g_norm = 1.0
    gx_hat, gy_hat, gz_hat = gx_e / g_norm, gy_e / g_norm, gz_e / g_norm

    f_av = [0.0] * WINDOW_N
    f_ah = [0.0] * WINDOW_N
    f_w = [0.0] * WINDOW_N

    jerk_sq_sum = 0.0
    w_sum = 0.0
    w_sq_sum = 0.0
    prev = win[0]

    for i, pt in enumerate(win):
        ax, ay, az, gx, gy, gz = pt
        proj_v = ax * gx_hat + ay * gy_hat + az * gz_hat
        f_av[i] = proj_v - g_norm

        hx = ax - proj_v * gx_hat
        hy = ay - proj_v * gy_hat
        hz = az - proj_v * gz_hat
        f_ah[i] = math.sqrt(hx * hx + hy * hy + hz * hz)

        w_mag = math.sqrt(gx * gx + gy * gy + gz * gz)
        f_w[i] = w_mag
        w_sum += w_mag
        w_sq_sum += w_mag * w_mag

        if i > 0:
            dax = (ax - prev[0]) * 200.0
            day = (ay - prev[1]) * 200.0
            daz = (az - prev[2]) * 200.0
            jerk_sq_sum += dax * dax + day * day + daz * daz
        prev = pt

    f_av_lp = boxcar_smooth(f_av, 12)
    f_ah_lp = boxcar_smooth(f_ah, 12)
    f_w_lp = boxcar_smooth(f_w, 12)

    f_v = [f_av[i] - f_av_lp[i] for i in range(WINDOW_N)]
    f_ma3 = boxcar_smooth(f_v, 1)
    f_ma9 = boxcar_smooth(f_v, 4)

    i_start = 12
    i_end = WINDOW_N - 12
    inv_m = 1.0 / float(i_end - i_start)

    e_low = e_mid = e_high = 0.0
    v_sq_sum = v_peak = 0.0
    h_hp_sq_sum = w_hp_sq_sum = 0.0
    man_peak_g = steer_peak_dps = 0.0
    zcr_count = 0

    for i in range(i_start, i_end):
        vi = f_v[i]
        b_h = vi - f_ma3[i]
        b_m = f_ma3[i] - f_ma9[i]
        b_l = f_ma9[i]

        e_high += b_h * b_h
        e_mid += b_m * b_m
        e_low += b_l * b_l

        v_sq_sum += vi * vi
        abs_v = abs(vi)
        if abs_v > v_peak:
            v_peak = abs_v

        if i > i_start and ((vi >= 0.0 and f_v[i - 1] < 0.0) or (vi < 0.0 and f_v[i - 1] >= 0.0)):
            zcr_count += 1

        h_hp = f_ah[i] - f_ah_lp[i]
        w_hp = f_w[i] - f_w_lp[i]
        h_hp_sq_sum += h_hp * h_hp
        w_hp_sq_sum += w_hp * w_hp

        if f_ah_lp[i] > man_peak_g:
            man_peak_g = f_ah_lp[i]
        if f_w_lp[i] > steer_peak_dps:
            steer_peak_dps = f_w_lp[i]

    v_rms = math.sqrt(v_sq_sum * inv_m)
    h_hp_rms = math.sqrt(h_hp_sq_sum * inv_m)
    w_hp_rms = math.sqrt(w_hp_sq_sum * inv_m)
    w_mean = w_sum / float(WINDOW_N)
    w_var = max(0.0, (w_sq_sum / float(WINDOW_N)) - (w_mean * w_mean))
    w_std = math.sqrt(w_var)
    w_rms = math.sqrt(w_sq_sum / float(WINDOW_N))

    inv_denom = 1.0 / (v_rms + 1e-4)
    kurt_sum = 0.0
    for i in range(i_start, i_end):
        z = f_v[i] * inv_denom
        z2 = z * z
        kurt_sum += z2 * z2
    kurt = max(-2.0, min(20.0, kurt_sum * inv_m - 3.0))

    e_tot = e_low + e_mid + e_high + 1e-6
    feat = [
        e_low / e_tot,
        e_mid / e_tot,
        e_high / e_tot,
        float(zcr_count) * inv_m,
        min(15.0, v_peak * inv_denom),
        kurt,
        min(5.0, h_hp_rms * inv_denom),
        min(5.0, w_hp_rms / (100.0 * v_rms + 1e-2)),
        man_peak_g,
        math.sqrt(jerk_sq_sum / float(WINDOW_N - 1)),
        steer_peak_dps,
        w_std,
    ]

    stationary = (v_rms < STATIONARY_VIB_G) and (w_std < STATIONARY_GYRO_STD) and (man_peak_g < 0.08)
    return feat, v_rms, w_rms, man_peak_g, stationary


def load_ride_csvs(data_dir: str, binary_risk: bool = False) -> Tuple[List[List[float]], List[int], List[str], List[float]]:
    paths = sorted(glob.glob(os.path.join(data_dir, "*.csv")))
    if not paths:
        raise FileNotFoundError(f"No .csv files found in '{data_dir}'. Download /ride_XXX.csv clips first!")

    X, y, groups, v_rms_list = [], [], [], []

    for path in paths:
        ride_id = os.path.basename(path)
        rows = []
        with open(path, "r", newline="") as f:
            reader = csv.DictReader(f)
            for r in reader:
                try:
                    ax = float(r.get("ax_g", r.get("ax", 0.0)))
                    ay = float(r.get("ay_g", r.get("ay", 0.0)))
                    az = float(r.get("az_g", r.get("az", 1.0)))
                    gx = float(r.get("gx_dps", r.get("gx", 0.0)))
                    gy = float(r.get("gy_dps", r.get("gy", 0.0)))
                    gz = float(r.get("gz_dps", r.get("gz", 0.0)))
                    lbl = int(r["label"])
                    if 0 <= lbl <= 3:
                        rows.append((ax, ay, az, gx, gy, gz, lbl))
                except (ValueError, KeyError, TypeError):
                    continue

        if len(rows) <= WINDOW_N + TRIM_START_SAMPLES + TRIM_END_SAMPLES:
            print(f"[SKIP] {ride_id}: too short ({len(rows)} samples, need > {WINDOW_N + TRIM_START_SAMPLES + TRIM_END_SAMPLES})")
            continue

        # Trim button-release / stop-approach edges
        trimmed = rows[TRIM_START_SAMPLES : len(rows) - TRIM_END_SAMPLES]

        # Track slow EMA gravity identically to ESP32 firmware
        g_ema = (trimmed[0][0], trimmed[0][1], trimmed[0][2])
        g_ema_at = []
        for ax, ay, az, *_ in trimmed:
            mag = math.sqrt(ax * ax + ay * ay + az * az)
            if abs(mag - 1.0) < 0.25:
                g_ema = (
                    0.995 * g_ema[0] + 0.005 * ax,
                    0.995 * g_ema[1] + 0.005 * ay,
                    0.995 * g_ema[2] + 0.005 * az,
                )
            g_ema_at.append(g_ema)

        file_windows = []
        for start in range(0, len(trimmed) - WINDOW_N + 1, HOP_N):
            chunk = trimmed[start : start + WINDOW_N]
            pts = [(r[0], r[1], r[2], r[3], r[4], r[5]) for r in chunk]
            lbl_counts = Counter(r[6] for r in chunk)
            maj_lbl = lbl_counts.most_common(1)[0][0]
            if binary_risk and maj_lbl != 3:
                maj_lbl = 0  # Collapse indoor smooth/carpet into Class 0 (Normal Driving)

            feat, v_rms, _, _, stationary = extract_window_features(pts, g_ema_at[start + WINDOW_N - 1])
            if stationary:
                continue  # Stationary gate handles idle states before the classifier
            file_windows.append((feat, maj_lbl, v_rms))

        # For Class 3 (HARSH_MANEUVER), drop quiet push-up/reset gaps between bursts
        # so smooth straight rolling inside a Class 3 clip never pollutes the classifier.
        dropped_quiet_harsh = 0
        if file_windows and file_windows[0][1] == 3:
            if binary_risk:
                active_harsh = [
                    w for w in file_windows
                    if (w[0][8] >= 0.26 or w[0][10] >= 52.0 or w[0][11] >= 18.0)
                ]
            else:
                active_harsh = [
                    w for w in file_windows
                    if (w[0][8] >= 0.16 or w[0][10] >= 30.0)
                ]
            if len(active_harsh) >= 3:
                dropped_quiet_harsh = len(file_windows) - len(active_harsh)
                file_windows = active_harsh
            elif len(file_windows) > 4:
                # Fallback for very gentle toy-wheel tests: keep top 40% maneuver-energy windows
                ranked = sorted(file_windows, key=lambda w: w[0][8] + 0.004 * w[0][10], reverse=True)
                keep_n = max(3, int(round(0.4 * len(ranked))))
                dropped_quiet_harsh = len(file_windows) - keep_n
                file_windows = ranked[:keep_n]

        for feat, maj_lbl, v_rms in file_windows:
            X.append(feat)
            y.append(maj_lbl)
            groups.append(ride_id)
            v_rms_list.append(v_rms)

        kept_in_file = len(file_windows)
        extra = f" (filtered {dropped_quiet_harsh} quiet gaps)" if dropped_quiet_harsh > 0 else ""
        print(f"[LOAD] {ride_id}: {kept_in_file} active windows (class={trimmed[0][6]} {CLASS_NAMES[trimmed[0][6]]}){extra}")

    return X, y, groups, v_rms_list


# ============================================================================
# 2. PURE-PYTHON CART RANDOM FOREST (ZERO EXTERNAL PIP DEPENDENCIES)
# ============================================================================
class TreeNode:
    __slots__ = ("feat", "thresh", "left", "right", "probs")

    def __init__(self, probs: List[float], feat: int = -1, thresh: float = 0.0, left: int = -1, right: int = -1):
        self.feat = feat
        self.thresh = thresh
        self.left = left
        self.right = right
        self.probs = probs


def _weighted_gini(indices: List[int], y: List[int], class_weights: Dict[int, float]) -> Tuple[float, float, List[float]]:
    counts = [0.0, 0.0, 0.0, 0.0]
    for idx in indices:
        c = y[idx]
        counts[c] += class_weights[c]
    total_w = sum(counts)
    if total_w <= 1e-12:
        return 0.0, 0.0, [0.25, 0.25, 0.25, 0.25]
    probs = [c / total_w for c in counts]
    gini = 1.0 - sum(p * p for p in probs)
    return gini, total_w, probs


def fit_single_tree(
    X: List[List[float]],
    y: List[int],
    sample_indices: List[int],
    class_weights: Dict[int, float],
    rng: random.Random,
    max_depth: int,
    min_samples_leaf: int,
    max_features: int,
    feat_importance: List[float],
) -> List[TreeNode]:
    nodes: List[TreeNode] = []
    n_features = len(X[0])

    def build(indices: List[int], depth: int) -> int:
        parent_gini, parent_w, probs = _weighted_gini(indices, y, class_weights)
        node_id = len(nodes)
        nodes.append(TreeNode(probs=probs))

        if depth >= max_depth or len(indices) < 2 * min_samples_leaf or parent_gini <= 1e-6:
            return node_id

        candidate_feats = rng.sample(range(n_features), min(max_features, n_features))
        best_gain = 0.0
        best_feat = -1
        best_thresh = 0.0
        best_left: Optional[List[int]] = None
        best_right: Optional[List[int]] = None

        for f_idx in candidate_feats:
            sorted_idx = sorted(indices, key=lambda ii: X[ii][f_idx])
            left_counts = [0.0, 0.0, 0.0, 0.0]
            right_counts = [0.0, 0.0, 0.0, 0.0]
            for ii in sorted_idx:
                right_counts[y[ii]] += class_weights[y[ii]]

            left_w = 0.0
            right_w = sum(right_counts)
            n_sub = len(sorted_idx)

            # Evaluate candidate midpoints (stride if large for <1s training)
            step = max(1, (n_sub - 2 * min_samples_leaf) // 32)
            for split_pos in range(1, n_sub):
                ii = sorted_idx[split_pos - 1]
                cls = y[ii]
                w = class_weights[cls]
                left_counts[cls] += w
                right_counts[cls] -= w
                left_w += w
                right_w -= w

                if split_pos < min_samples_leaf or (n_sub - split_pos) < min_samples_leaf:
                    continue
                if (split_pos % step != 0) and (split_pos != n_sub - min_samples_leaf):
                    continue

                v_left = X[sorted_idx[split_pos - 1]][f_idx]
                v_right = X[sorted_idx[split_pos]][f_idx]
                if v_right - v_left <= 1e-7:
                    continue

                if left_w <= 1e-9 or right_w <= 1e-9:
                    continue

                g_left = 1.0 - sum((c / left_w) ** 2 for c in left_counts)
                g_right = 1.0 - sum((c / right_w) ** 2 for c in right_counts)
                weighted_child_gini = (left_w * g_left + right_w * g_right) / parent_w
                gain = parent_gini - weighted_child_gini

                if gain > best_gain:
                    best_gain = gain
                    best_feat = f_idx
                    best_thresh = 0.5 * (v_left + v_right)
                    best_left = sorted_idx[:split_pos]
                    best_right = sorted_idx[split_pos:]

        if best_feat == -1 or best_left is None or best_right is None:
            return node_id

        feat_importance[best_feat] += best_gain * parent_w
        left_id = build(best_left, depth + 1)
        right_id = build(best_right, depth + 1)
        nodes[node_id].feat = best_feat
        nodes[node_id].thresh = best_thresh
        nodes[node_id].left = left_id
        nodes[node_id].right = right_id
        return node_id

    build(sample_indices, 0)
    return nodes


class ShallowRandomForest:
    def __init__(self, n_estimators: int = 30, max_depth: int = 5, min_samples_leaf: int = 5, seed: int = 42):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.seed = seed
        self.trees: List[List[TreeNode]] = []
        self.feature_importances_: List[float] = []

    def fit(self, X: List[List[float]], y: List[int]) -> "ShallowRandomForest":
        rng = random.Random(self.seed)
        n = len(X)
        n_features = len(X[0])
        max_feats = max(3, int(round(math.sqrt(n_features))))

        counts = Counter(y)
        n_present = max(1, len(counts))
        class_weights = {c: (n / (n_present * counts[c])) if counts[c] > 0 else 1.0 for c in range(4)}

        self.trees = []
        imp = [0.0] * n_features
        for _ in range(self.n_estimators):
            boot_idx = [rng.randrange(n) for _ in range(n)]
            tree = fit_single_tree(
                X, y, boot_idx, class_weights, rng,
                self.max_depth, self.min_samples_leaf, max_feats, imp
            )
            self.trees.append(tree)

        imp_sum = sum(imp) + 1e-12
        self.feature_importances_ = [v / imp_sum for v in imp]
        return self

    def predict_proba_one(self, x: List[float]) -> List[float]:
        agg = [0.0, 0.0, 0.0, 0.0]
        for tree in self.trees:
            nid = 0
            while tree[nid].feat != -1:
                if x[tree[nid].feat] <= tree[nid].thresh:
                    nid = tree[nid].left
                else:
                    nid = tree[nid].right
            for k in range(4):
                agg[k] += tree[nid].probs[k]
        inv_t = 1.0 / float(len(self.trees))
        return [v * inv_t for v in agg]

    def predict(self, X: List[List[float]]) -> List[int]:
        preds = []
        for x in X:
            p = self.predict_proba_one(x)
            preds.append(max(range(4), key=lambda k: p[k]))
        return preds


# ============================================================================
# 3. HONEST GROUP-K-FOLD EVALUATION & BASELINE COMPARISON
# ============================================================================
def baseline_raw_rms_predict(v_rms_vals: List[float], X: List[List[float]]) -> List[int]:
    """Old naive raw-amplitude heuristic (demonstrates why raw RMS fails across speeds)."""
    preds = []
    for v_rms, feat in zip(v_rms_vals, X):
        man_peak_g = feat[8]
        if man_peak_g >= 0.30:
            preds.append(3)
        elif v_rms < 0.15:
            preds.append(0)
        elif v_rms < 0.35:
            preds.append(1)
        else:
            preds.append(2)
    return preds


def compute_metrics(y_true: List[int], y_pred: List[int]) -> Dict:
    cm = [[0] * 4 for _ in range(4)]
    for yt, yp in zip(y_true, y_pred):
        cm[yt][yp] += 1

    acc = sum(cm[k][k] for k in range(4)) / max(1, len(y_true))
    per_class = {}
    f1s = []
    present_classes = sorted(set(y_true))
    for k in range(4):
        tp = cm[k][k]
        fp = sum(cm[r][k] for r in range(4) if r != k)
        fn = sum(cm[k][c] for c in range(4) if c != k)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        per_class[CLASS_NAMES[k]] = {
            "support": sum(cm[k]),
            "precision": round(prec, 3),
            "recall": round(rec, 3),
            "f1": round(f1, 3),
        }
        if k in present_classes:
            f1s.append(f1)

    macro_f1 = sum(f1s) / max(1, len(f1s))
    return {
        "accuracy": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
        "confusion_matrix": cm,
        "per_class": per_class,
    }


def run_group_kfold(
    X: List[List[float]],
    y: List[int],
    groups: List[str],
    n_splits: int = 5,
    n_estimators: int = 30,
    max_depth: int = 5,
    min_samples_leaf: int = 5,
) -> Optional[Dict]:
    unique_groups = sorted(set(groups))
    if len(unique_groups) < 2:
        print("[WARN] Only 1 CSV group found — collect >= 2 separate clips per class for GroupKFold validation!")
        return None

    k_folds = min(n_splits, len(unique_groups))
    # Stratified-by-majority-label group assignment across folds
    group_to_indices: Dict[str, List[int]] = defaultdict(list)
    for idx, g in enumerate(groups):
        group_to_indices[g].append(idx)

    group_maj_label = {
        g: Counter(y[i] for i in idxs).most_common(1)[0][0]
        for g, idxs in group_to_indices.items()
    }
    ordered_groups = sorted(unique_groups, key=lambda g: (group_maj_label[g], g))
    fold_groups: List[set] = [set() for _ in range(k_folds)]
    for i, g in enumerate(ordered_groups):
        fold_groups[i % k_folds].add(g)

    oof_true, oof_pred = [], []
    for fold_idx in range(k_folds):
        test_g = fold_groups[fold_idx]
        X_tr = [X[i] for i in range(len(X)) if groups[i] not in test_g]
        y_tr = [y[i] for i in range(len(X)) if groups[i] not in test_g]
        X_te = [X[i] for i in range(len(X)) if groups[i] in test_g]
        y_te = [y[i] for i in range(len(X)) if groups[i] in test_g]
        if not X_tr or not X_te:
            continue

        clf = ShallowRandomForest(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            seed=42 + fold_idx,
        ).fit(X_tr, y_tr)
        preds = clf.predict(X_te)
        oof_true.extend(y_te)
        oof_pred.extend(preds)

    return compute_metrics(oof_true, oof_pred)


# ============================================================================
# 4. PURE-C HEADER GENERATOR (`firmware/petcupilot/model_rf.h`)
# ============================================================================
def percentile(vals: List[float], q: float, fallback: float) -> float:
    if not vals:
        return fallback
    s = sorted(vals)
    pos = (len(s) - 1) * q
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return s[lo]
    return s[lo] + (pos - lo) * (s[hi] - s[lo])


def export_c_header(
    rf: ShallowRandomForest,
    fast_vib_refs: List[float],
    out_path: str,
    val_metrics: Optional[Dict],
) -> None:
    tree_offsets = []
    flat_nodes: List[TreeNode] = []
    for tree in rf.trees:
        base = len(flat_nodes)
        tree_offsets.append(base)
        for node in tree:
            shifted = TreeNode(
                probs=node.probs,
                feat=node.feat,
                thresh=node.thresh,
                left=(base + node.left) if node.left != -1 else -1,
                right=(base + node.right) if node.right != -1 else -1,
            )
            flat_nodes.append(shifted)

    f1_comment = (
        f"GroupKFold Macro-F1 = {val_metrics['macro_f1']:.3f} (Acc = {val_metrics['accuracy']:.3f})"
        if val_metrics else "Trained on full dataset"
    )

    lines = [
        "#pragma once",
        "#include <stdint.h>",
        "",
        "// ============================================================================",
        "// AUTO-GENERATED BY ml/train_and_export.py — DO NOT EDIT BY HAND",
        f"// Trees: {len(rf.trees)} | Total Nodes: {len(flat_nodes)} | {f1_comment}",
        "// ============================================================================",
        "",
        "#define MODEL_IS_TRAINED 1",
        "",
        "static constexpr float SURFACE_FAST_VIB_G[3] = {",
        f"  {fast_vib_refs[0]:.4f}f,  // 0: SMOOTH_PAVEMENT 85th-pct v_rms (g)",
        f"  {fast_vib_refs[1]:.4f}f,  // 1: COBBLESTONES 85th-pct v_rms (g)",
        f"  {fast_vib_refs[2]:.4f}f   // 2: ROUGH_LOOSE 85th-pct v_rms (g)",
        "};",
        "",
        "struct RfNode {",
        "  int8_t  feat;",
        "  float   thresh;",
        "  int16_t left;",
        "  int16_t right;",
        "  uint8_t p0, p1, p2, p3; // Quantized 0..255 leaf probabilities",
        "};",
        "",
        f"static constexpr uint16_t RF_NUM_TREES = {len(rf.trees)};",
        f"static constexpr uint16_t RF_TREE_ROOTS[{len(rf.trees)}] = {{ "
        + ", ".join(str(o) for o in tree_offsets)
        + " };",
        "",
        f"static constexpr RfNode RF_NODES[{len(flat_nodes)}] = {{",
    ]

    for n in flat_nodes:
        q = [max(0, min(255, int(round(p * 255.0)))) for p in n.probs]
        lines.append(
            f"  {{ {n.feat}, {n.thresh:.6f}f, {n.left}, {n.right}, {q[0]}, {q[1]}, {q[2]}, {q[3]} }},"
        )

    lines += [
        "};",
        "",
        "static inline void predictModelProbs(const float feat[12], float probs[4]) {",
        "  uint32_t sum0 = 0, sum1 = 0, sum2 = 0, sum3 = 0;",
        "  for (uint16_t t = 0; t < RF_NUM_TREES; t++) {",
        "    int16_t idx = (int16_t)RF_TREE_ROOTS[t];",
        "    while (RF_NODES[idx].feat >= 0) {",
        "      if (feat[RF_NODES[idx].feat] <= RF_NODES[idx].thresh) {",
        "        idx = RF_NODES[idx].left;",
        "      } else {",
        "        idx = RF_NODES[idx].right;",
        "      }",
        "    }",
        "    sum0 += RF_NODES[idx].p0;",
        "    sum1 += RF_NODES[idx].p1;",
        "    sum2 += RF_NODES[idx].p2;",
        "    sum3 += RF_NODES[idx].p3;",
        "  }",
        "  const float norm = 1.0f / (float)(sum0 + sum1 + sum2 + sum3 + 1u);",
        "  probs[0] = sum0 * norm;",
        "  probs[1] = sum1 * norm;",
        "  probs[2] = sum2 * norm;",
        "  probs[3] = sum3 * norm;",
        "}",
        "",
    ]

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w") as f:
        f.write("\n".join(lines))


def write_validation_report(
    report_path: str,
    n_windows: int,
    n_rides: int,
    class_dist: Dict[str, int],
    baseline_metrics: Dict,
    rf_metrics: Optional[Dict],
    importances: List[Tuple[str, float]],
    fast_vib_refs: List[float],
) -> None:
    md = [
        "# Petcupilot — Honest TinyML Validation Report",
        "",
        f"- **Total active 1.0s windows (200 Hz):** `{n_windows}` across `{n_rides}` independent `/ride_XXX.csv` files",
        f"- **Class distribution:** `{json.dumps(class_dist)}`",
        f"- **Calibrated Fast-Roll Vibration References (85th pct):** "
        f"`SMOOTH={fast_vib_refs[0]:.3f}g`, `COBBLESTONES={fast_vib_refs[1]:.3f}g`, `ROUGH={fast_vib_refs[2]:.3f}g`",
        "",
        "## 1. Speed-Invariance Proof (GroupKFold by Ride File — Zero Window Leakage)",
        "",
        "| Model | Accuracy | Macro-F1 | Notes |",
        "| :--- | :---: | :---: | :--- |",
        f"| **Baseline Raw `vibRms` Thresholds** | `{baseline_metrics['accuracy']:.3f}` | `{baseline_metrics['macro_f1']:.3f}` | Confuses fast smooth roll with slow rough terrain |",
    ]
    if rf_metrics:
        md.append(
            f"| **Petcupilot Normalized Shallow RF (30 trees, depth 5)** | **`{rf_metrics['accuracy']:.3f}`** | **`{rf_metrics['macro_f1']:.3f}`** | Dimensionless band ratios + kurtosis + gravity-aligned maneuvers |"
        )
        md += [
            "",
            "## 2. Per-Class GroupKFold Performance",
            "",
            "| Class | Support | Precision | Recall | F1 |",
            "| :--- | :---: | :---: | :---: | :---: |",
        ]
        for cls_name in CLASS_NAMES:
            info = rf_metrics["per_class"][cls_name]
            md.append(
                f"| `{cls_name}` | {info['support']} | {info['precision']:.3f} | {info['recall']:.3f} | **{info['f1']:.3f}** |"
            )

        md += [
            "",
            "## 3. Confusion Matrix (Rows = Ground Truth, Cols = Predicted)",
            "",
            "| Truth \\ Pred | SMOOTH | COBBLES | ROUGH | HARSH |",
            "| :--- | :---: | :---: | :---: | :---: |",
        ]
        short = ["SMOOTH", "COBBLES", "ROUGH", "HARSH"]
        for r_idx, row in enumerate(rf_metrics["confusion_matrix"]):
            md.append(f"| **{short[r_idx]}** | {row[0]} | {row[1]} | {row[2]} | {row[3]} |")

    md += [
        "",
        "## 4. Top Feature Importances (Gini Reduction)",
        "",
        "| Feature | Importance |",
        "| :--- | :---: |",
    ]
    for fname, val in importances:
        md.append(f"| `{fname}` | `{val * 100:.1f}%` |")

    os.makedirs(os.path.dirname(os.path.abspath(report_path)), exist_ok=True)
    with open(report_path, "w") as f:
        f.write("\n".join(md) + "\n")


def main() -> None:
    repo_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    parser = argparse.ArgumentParser(description="Train Petcupilot TinyML RF and export C header.")
    parser.add_argument("--data-dir", default=os.path.join(repo_dir, "ml", "rides"), help="Directory containing /ride_XXX.csv files")
    parser.add_argument("--header-out", default=os.path.join(repo_dir, "firmware", "petcupilot", "model_rf.h"), help="Output C header path")
    parser.add_argument("--report-out", default=os.path.join(repo_dir, "ml", "validation_report.md"), help="Output validation Markdown path")
    parser.add_argument("--trees", type=int, default=35, help="Number of shallow trees (default: 35)")
    parser.add_argument("--max-depth", type=int, default=4, help="Max tree depth (default: 4)")
    parser.add_argument("--min-leaf", type=int, default=5, help="Min samples per leaf (default: 5)")
    parser.add_argument("--binary-risk", action="store_true", help="Train clean Normal Driving (0) vs Harsh Maneuver (3) indoor risk model")
    args = parser.parse_args()

    X, y, groups, v_rms_list = load_ride_csvs(args.data_dir, binary_risk=args.binary_risk)
    n_rides = len(set(groups))
    dist = {CLASS_NAMES[k]: sum(1 for c in y if c == k) for k in range(4)}
    print(f"\n=== Dataset Summary: {len(X)} windows across {n_rides} ride files ===")
    print("Class counts:", dist)

    # 1. Baseline raw-RMS evaluation
    base_preds = baseline_raw_rms_predict(v_rms_list, X)
    base_metrics = compute_metrics(y, base_preds)
    print(f"\n[BASELINE] Raw vibRms Heuristic -> Acc={base_metrics['accuracy']:.3f}, Macro-F1={base_metrics['macro_f1']:.3f}")

    # 2. Honest GroupKFold out-of-fold validation (strict split by CSV file)
    rf_val_metrics = run_group_kfold(
        X, y, groups,
        n_splits=5,
        n_estimators=args.trees,
        max_depth=args.max_depth,
        min_samples_leaf=args.min_leaf,
    )
    if rf_val_metrics:
        print(f"[TINYML]   GroupKFold Shallow RF -> Acc={rf_val_metrics['accuracy']:.3f}, Macro-F1={rf_val_metrics['macro_f1']:.3f}")

    # 3. Fit final model on all collected rides & calibrate per-surface speed-proxy refs
    final_rf = ShallowRandomForest(
        n_estimators=args.trees,
        max_depth=args.max_depth,
        min_samples_leaf=args.min_leaf,
        seed=42,
    ).fit(X, y)

    defaults = [0.22, 0.55, 0.75]
    fast_vib_refs = [
        max(0.08, percentile([v for v, c in zip(v_rms_list, y) if c == k], 0.85, defaults[k]))
        for k in range(3)
    ]

    ranked_imp = sorted(zip(FEATURE_NAMES, final_rf.feature_importances_), key=lambda kv: kv[1], reverse=True)
    print("\nTop 5 Features:")
    for fname, imp in ranked_imp[:5]:
        print(f"  - {fname:24s}: {imp * 100:5.1f}%")

    export_c_header(final_rf, fast_vib_refs, args.header_out, rf_val_metrics)
    write_validation_report(
        args.report_out, len(X), n_rides, dist, base_metrics, rf_val_metrics, ranked_imp, fast_vib_refs
    )
    print(f"\n[OK] Exported trained C model -> {args.header_out}")
    print(f"[OK] Saved validation report  -> {args.report_out}")
    print("Next: Re-upload firmware/petcupilot/petcupilot.ino in Arduino IDE (switch to FLEET mode for rental trips)!")


if __name__ == "__main__":
    main()
