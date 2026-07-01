# train/train_lda.py

"""
Trains a Fisher LDA stress classifier from data/feature_table.csv,
following Healey & Picard (2005), Section VI-A, equations (1)-(2).

BINARY VERSION: collapses the original 3-class low/medium/high labels
into 2 classes — 'calm' (was 'low') and 'stress' (was 'medium' OR 'high').

Rationale (decided after a 5-subject pilot): leave-one-subject-out
validation on the 3-class version showed 'low' perfectly separated
(5/5) but 'medium' vs 'high' indistinguishable (near/below chance).
This matches the published WESAD benchmark, where 3-class LDA accuracy
(62.13%) was substantially lower than binary LDA accuracy (78.05%) on
the same subjects. Going binary uses a 1-D Fisher projection instead of
2-D, which is more robust with a small sample, and merges 'medium' +
'high' into one 'stress' class — doubling the effective positive-class
sample size without collecting new data.

Pipeline:
  1. Load labeled feature table (output of build_dataset.py)
  2. Relabel: low -> calm, medium/high -> stress
  3. Normalize each row's features against that SAME subject's own
     'calm' (was 'low') row.
  4. Drop rows with NaN in any feature actually used for training.
  5. Compute between-class scatter S_B and within-class scatter S_W
     for the 2 classes.
  6. Solve generalized eigenproblem S_W^-1 S_B w = lambda w.
  7. Keep top-1 eigenvector -> projection vector W (since C-1 = 1
     for 2 classes — this is a hard mathematical fact, not a choice).
  8. Project all training points into 1D.
  9. Compute per-class mean, pooled variance, priors Pr[w_c] in 1D space.
  10. Validate via leave-one-out (subject-level if >=2 subjects, else
      session-level), build a 2x2 confusion matrix.
  11. Save trained model to models/lda_model.npz
  12. Save a human-readable training report to models/lda_training_report.json
"""

import os
import sys
import csv
import json
import numpy as np

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

FEATURE_KEYS = ['hr_mean', 'rmssd', 'pnn50', 'lf_hf_ratio', 'scl_mean', 'scr_count']

# ── BINARY relabeling ──────────────────────────────────────────────────
CLASS_ORDER = ['calm', 'stress']
LABEL_REMAP = {
    'low'   : 'calm',
    'medium': 'stress',
    'high'  : 'stress',
}
# Which original label counts as the per-subject BASELINE for normalization.
# Even though medium/high both become 'stress', normalization still uses
# the original 'low' row specifically — not any 'stress' row — since 'low'
# is the only condition designed to represent a true calm baseline.
BASELINE_ORIGINAL_LABEL = 'low'

FEATURE_TABLE_CSV = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    'data', 'feature_table.csv'
)

MODEL_OUT_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    'models', 'lda_model.npz'
)

REPORT_OUT_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    'models', 'lda_training_report.json'
)


# ──────────────────────────────────────────────────────────────────────────
# 1. Load
# ──────────────────────────────────────────────────────────────────────────

def load_feature_table(path=FEATURE_TABLE_CSV):
    if not os.path.exists(path):
        raise FileNotFoundError(
            f'{path} not found. Run train/build_dataset.py first.'
        )

    rows = []
    with open(path, newline='') as f:
        reader = csv.DictReader(f)
        for r in reader:
            row = {
                'session_id'     : r['session_id'],
                'subject'        : r['subject'],
                'session_number' : r['session_number'],
                'original_label' : r['label'],          # keep for normalization
                'label'          : LABEL_REMAP[r['label']],  # binary label
            }
            for k in FEATURE_KEYS:
                row[k] = _to_float(r[k])
            rows.append(row)
    return rows


def _to_float(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return np.nan


def _isnan(v):
    try:
        return np.isnan(float(v))
    except (TypeError, ValueError):
        return True


# ──────────────────────────────────────────────────────────────────────────
# 2. Per-subject baseline normalization
#    (still uses the ORIGINAL 'low' row, even though it's now 'calm')
# ──────────────────────────────────────────────────────────────────────────

def normalize_against_own_baseline(rows):
    sessions = {}
    for row in rows:
        key = (row['subject'], row['session_number'])
        sessions.setdefault(key, []).append(row)

    normalized_rows = []
    skipped_sessions = []

    for key, session_rows in sessions.items():
        baseline_rows = [r for r in session_rows
                         if r['original_label'] == BASELINE_ORIGINAL_LABEL]
        if not baseline_rows:
            skipped_sessions.append((key, 'no low/baseline row in this session'))
            continue

        baseline_row = baseline_rows[0]

        for row in session_rows:
            new_row = dict(row)
            for feat in FEATURE_KEYS:
                base_val = baseline_row[feat]
                this_val = row[feat]
                if _isnan(base_val) or _isnan(this_val):
                    new_row[feat] = np.nan
                else:
                    new_row[feat] = this_val - base_val
            normalized_rows.append(new_row)

    return normalized_rows, skipped_sessions


# ──────────────────────────────────────────────────────────────────────────
# 3. Drop NaN rows (after normalization)
# ──────────────────────────────────────────────────────────────────────────

def drop_nan_rows(rows, feature_keys=FEATURE_KEYS):
    clean = []
    dropped = []
    for row in rows:
        if any(_isnan(row[k]) for k in feature_keys):
            dropped.append(row['session_id'])
        else:
            clean.append(row)
    return clean, dropped


# ──────────────────────────────────────────────────────────────────────────
# 4-7. Fisher projection: S_B, S_W, generalized eigenproblem
#      For 2 classes, only 1 meaningful eigenvector exists (C-1 = 1).
# ──────────────────────────────────────────────────────────────────────────

def feature_matrix(rows, feature_keys=FEATURE_KEYS):
    X = np.array([[row[k] for k in feature_keys] for row in rows], dtype=float)
    y = [row['label'] for row in rows]
    return X, y


def compute_scatter_matrices(X, y, class_order=CLASS_ORDER):
    n_features = X.shape[1]
    overall_mean = X.mean(axis=0)

    S_W = np.zeros((n_features, n_features))
    S_B = np.zeros((n_features, n_features))

    class_means = {}
    class_counts = {}

    for c in class_order:
        idx = [i for i, label in enumerate(y) if label == c]
        if not idx:
            continue
        X_c = X[idx]
        n_c = X_c.shape[0]
        m_c = X_c.mean(axis=0)

        class_means[c] = m_c
        class_counts[c] = n_c

        diff_w = X_c - m_c
        S_W += diff_w.T @ diff_w

        diff_b = (m_c - overall_mean).reshape(-1, 1)
        S_B += n_c * (diff_b @ diff_b.T)

    return S_B, S_W, class_means, class_counts, overall_mean


def fisher_projection(S_B, S_W, n_components=1, ridge=1e-6):
    """
    For 2 classes, n_components is forced to 1 — this is a mathematical
    fact (rank(S_B) <= C-1 = 1), not a tunable parameter. The function
    still accepts n_components for compatibility, but caps it at C-1.
    """
    n_features = S_W.shape[0]
    S_W_reg = S_W + ridge * np.eye(n_features)

    M = np.linalg.solve(S_W_reg, S_B)

    eigvals, eigvecs = np.linalg.eig(M)
    eigvals = np.real(eigvals)
    eigvecs = np.real(eigvecs)

    order = np.argsort(eigvals)[::-1]
    eigvals_sorted = eigvals[order]
    eigvecs_sorted = eigvecs[:, order]

    n_components = min(n_components, eigvecs_sorted.shape[1])
    W = eigvecs_sorted[:, :n_components]

    for j in range(W.shape[1]):
        norm = np.linalg.norm(W[:, j])
        if norm > 1e-12:
            W[:, j] = W[:, j] / norm

    return W, eigvals_sorted[:n_components]


# ──────────────────────────────────────────────────────────────────────────
# 8-9. Project to 1D, compute discriminant parameters (eq. 2 inputs)
# ──────────────────────────────────────────────────────────────────────────

def fit_discriminant_params(X, y, W, class_order=CLASS_ORDER, ridge=1e-6):
    X_proj = X @ W   # (n_samples x 1)
    n_total = X_proj.shape[0]

    class_means_proj = {}
    class_counts = {}
    pooled_cov = np.zeros((W.shape[1], W.shape[1]))

    for c in class_order:
        idx = [i for i, label in enumerate(y) if label == c]
        if not idx:
            continue
        Xc = X_proj[idx]
        n_c = Xc.shape[0]
        m_c = Xc.mean(axis=0)

        class_means_proj[c] = m_c
        class_counts[c] = n_c

        if n_c > 1:
            diff = Xc - m_c
            pooled_cov += diff.T @ diff

    n_classes_present = len(class_counts)
    denom = max(n_total - n_classes_present, 1)
    pooled_cov = pooled_cov / denom
    pooled_cov_reg = pooled_cov + ridge * np.eye(W.shape[1])

    priors = {c: class_counts[c] / n_total for c in class_counts}

    return class_means_proj, pooled_cov_reg, priors, class_counts


def discriminant_score(y_hat, m_c, K_inv, prior_c):
    return (
        2 * m_c.T @ K_inv @ y_hat
        - m_c.T @ K_inv @ m_c
        + 2 * np.log(prior_c)
    )


def classify_point(y_hat, class_means, K_inv, priors):
    scores = {
        c: discriminant_score(y_hat, m_c, K_inv, priors[c])
        for c, m_c in class_means.items()
    }
    predicted = max(scores, key=scores.get)
    return predicted, scores


# ──────────────────────────────────────────────────────────────────────────
# 10. Leave-one-out validation
# ──────────────────────────────────────────────────────────────────────────

def leave_one_out_validation(rows, feature_keys=FEATURE_KEYS, class_order=CLASS_ORDER):
    subjects = sorted(set(r['subject'] for r in rows))
    use_subject_level = len(subjects) >= 2

    if use_subject_level:
        fold_keys = subjects
        get_fold_key = lambda r: r['subject']
        mode = 'leave-one-subject-out'
    else:
        fold_keys = sorted(set(r['session_number'] for r in rows))
        get_fold_key = lambda r: r['session_number']
        mode = 'leave-one-session-out'

    confusion = {actual: {pred: 0 for pred in class_order} for actual in class_order}
    per_fold_results = []
    n_correct = 0
    n_total = 0

    for held_out_key in fold_keys:
        train_rows = [r for r in rows if get_fold_key(r) != held_out_key]
        test_rows  = [r for r in rows if get_fold_key(r) == held_out_key]

        if not train_rows or not test_rows:
            continue

        X_train, y_train = feature_matrix(train_rows, feature_keys)

        if len(set(y_train)) < 2:
            per_fold_results.append({
                'held_out': held_out_key,
                'status': 'skipped — fewer than 2 classes in training fold'
            })
            continue

        S_B, S_W, _, _, _ = compute_scatter_matrices(X_train, y_train, class_order)
        W, _ = fisher_projection(S_B, S_W, n_components=1)
        class_means, K, priors, _ = fit_discriminant_params(
            X_train, y_train, W, class_order
        )
        K_inv = np.linalg.inv(K)

        for test_row in test_rows:
            x = np.array([test_row[k] for k in feature_keys], dtype=float)
            y_hat = W.T @ x
            predicted, scores = classify_point(y_hat, class_means, K_inv, priors)
            actual = test_row['label']

            confusion[actual][predicted] += 1
            n_total += 1
            if predicted == actual:
                n_correct += 1

            per_fold_results.append({
                'held_out'  : held_out_key,
                'session_id': test_row['session_id'],
                'actual'    : actual,
                'predicted' : predicted,
                'scores'    : {c: float(s) for c, s in scores.items()},
            })

    accuracy = n_correct / n_total if n_total > 0 else 0.0
    return mode, confusion, accuracy, per_fold_results


# ──────────────────────────────────────────────────────────────────────────
# 11-12. Save model + report
# ──────────────────────────────────────────────────────────────────────────

def save_model(W, class_means, K, priors, feature_keys, path=MODEL_OUT_PATH):
    os.makedirs(os.path.dirname(path), exist_ok=True)

    class_order_saved = list(class_means.keys())
    means_array = np.array([class_means[c] for c in class_order_saved])
    priors_array = np.array([priors[c] for c in class_order_saved])

    np.savez(
        path,
        W=W,
        class_order=np.array(class_order_saved),
        class_means=means_array,
        pooled_cov=K,
        priors=priors_array,
        feature_keys=np.array(feature_keys),
    )
    print(f'\n  [SAVE] Model written to {path}')


def save_report(mode, confusion, accuracy, n_rows, n_dropped, dropped_ids,
                 per_fold, class_order=CLASS_ORDER, path=REPORT_OUT_PATH):
    report = {
        'classification_type': 'binary (calm vs stress)',
        'label_remap': LABEL_REMAP,
        'validation_mode': mode,
        'accuracy': accuracy,
        'confusion_matrix': confusion,
        'n_rows_used': n_rows,
        'n_rows_dropped_for_nan': n_dropped,
        'dropped_session_ids': dropped_ids,
        'per_fold_results': per_fold,
    }
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        json.dump(report, f, indent=2)
    print(f'  [SAVE] Training report written to {path}')


def print_confusion_matrix(confusion, class_order=CLASS_ORDER):
    print(f'\n  {"─"*52}')
    print(f'  CONFUSION MATRIX  (rows = actual, cols = predicted)')
    print(f'  {"─"*52}')
    header = f'  {"":<10}' + ''.join(f'{c:>10}' for c in class_order)
    print(header)
    for actual in class_order:
        row_str = f'  {actual:<10}'
        for pred in class_order:
            row_str += f'{confusion[actual].get(pred, 0):>10}'
        print(row_str)
    print(f'  {"─"*52}')


# ──────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────

def main():
    print('\n' + '='*60)
    print('  TRAINING FISHER LDA STRESS CLASSIFIER (BINARY)')
    print('  calm vs stress — Healey & Picard, 2005, Section VI-A')
    print('='*60)

    raw_rows = load_feature_table()
    print(f'\n  Loaded {len(raw_rows)} rows from {FEATURE_TABLE_CSV}')

    label_counts_raw = {}
    for r in raw_rows:
        label_counts_raw[r['label']] = label_counts_raw.get(r['label'], 0) + 1
    print(f'  Relabeled class counts (before NaN drop): {label_counts_raw}')

    norm_rows, skipped_sessions = normalize_against_own_baseline(raw_rows)
    if skipped_sessions:
        print(f'\n  ⚠ Sessions skipped during baseline normalization:')
        for key, reason in skipped_sessions:
            print(f'      {key} — {reason}')

    clean_rows, dropped_ids = drop_nan_rows(norm_rows)
    print(f'\n  Rows after normalization+NaN-drop: {len(clean_rows)}')
    if dropped_ids:
        print(f'  ⚠ Dropped (NaN in a feature): {dropped_ids}')

    counts = {}
    for r in clean_rows:
        counts[r['label']] = counts.get(r['label'], 0) + 1
    print(f'  Class counts (usable): {counts}')

    if len(counts) < 2:
        print(f'\n  ✗ Need rows for both classes (calm/stress) to train. '
              f'Found classes: {list(counts.keys())}. Aborting.')
        return

    if min(counts.values()) < 3:
        print(f'\n  ⚠ WARNING: smallest class has only {min(counts.values())} rows. '
              f'Leave-one-out results below will be unstable — treat as preliminary.')

    mode, confusion, accuracy, per_fold = leave_one_out_validation(clean_rows)
    print(f'\n  Validation mode: {mode}')
    print_confusion_matrix(confusion)
    print(f'\n  Overall accuracy: {accuracy:.3f}  '
          f'({sum(sum(v.values()) for v in confusion.values())} test points)')

    X_all, y_all = feature_matrix(clean_rows)
    S_B, S_W, _, _, _ = compute_scatter_matrices(X_all, y_all)
    W, eigvals = fisher_projection(S_B, S_W, n_components=1)
    print(f'\n  Fisher projection eigenvalue (1D, binary): {eigvals}')

    class_means, K, priors, class_counts = fit_discriminant_params(
        X_all, y_all, W
    )

    print(f'\n  Final model trained on {len(clean_rows)} rows.')
    print(f'  Class priors: {priors}')

    save_model(W, class_means, K, priors, FEATURE_KEYS)
    save_report(mode, confusion, accuracy, len(clean_rows), len(dropped_ids),
                dropped_ids, per_fold)
    print('\n' + '='*60)
    print('  DONE')
    print('='*60)


if __name__ == '__main__':
    main()