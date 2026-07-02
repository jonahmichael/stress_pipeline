# pipeline/stage5_lda_classify.py

"""
Stage 5 — Fisher LDA Stress Classification (inference time)

Loads the trained model from models/lda_model.npz (produced by
train/train_lda.py) and classifies a live feature dict from Stage 4
into low / medium / high, following Healey & Picard (2005) eq. (2).

This sits ALONGSIDE models/threshold_stress.py — it does not replace it.
stage4_classify.py decides which one to call (see main.py wiring notes
at the bottom of this file).

Expects the SAME feature dict shape as stage4_classify.assemble_features():
    {
        'hr_mean'     : float,
        'rmssd'       : float,
        'pnn50'       : float,
        'lf_hf_ratio' : float,
        'scl_mean'    : float,
        'scr_count'   : float,
    }

Baseline normalization at inference time mirrors train_lda.py's
normalize_against_own_baseline(): subtract the SAME subject's own
'low'/baseline values (from Stage 3 / threshold_stress.load_baseline())
before projecting.
"""

import os
import numpy as np

MODEL_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    'models', 'lda_model.npz'
)

FEATURE_KEYS = ['hr_mean', 'rmssd', 'pnn50', 'lf_hf_ratio', 'scl_mean', 'scr_count']

# baseline_stats.json (from threshold_stress.save_baseline) only stores
# these three — pnn50 / lf_hf_ratio / scr_count have no baseline to
# subtract, so they pass through un-normalized. This mirrors the same
# limitation already present in threshold_stress.predict_stress().
BASELINE_KEY_MAP = {
    'hr_mean'  : 'hr_baseline',
    'rmssd'    : 'rmssd_baseline',
    'scl_mean' : 'scl_baseline',
}


class LDAModel:
    """Thin wrapper around the saved .npz so callers don't touch raw arrays."""

    def __init__(self, path=MODEL_PATH):
        if not os.path.exists(path):
            raise FileNotFoundError(
                f'{path} not found. Run train/train_lda.py first.'
            )
        data = np.load(path, allow_pickle=False)

        self.W            = data['W']                       # (n_features x 2)
        self.class_order  = list(data['class_order'])        # e.g. ['low','medium','high']
        self.class_means  = data['class_means']              # (n_classes x 2)
        self.pooled_cov   = data['pooled_cov']                # (2 x 2)
        self.priors       = data['priors']                    # (n_classes,)
        self.feature_keys = list(data['feature_keys'])        # order used at training time

        self.K_inv = np.linalg.inv(self.pooled_cov)

        # sanity check: feature order in the model must match this file's
        # FEATURE_KEYS, otherwise the matrix multiply silently uses wrong columns
        if self.feature_keys != FEATURE_KEYS:
            raise ValueError(
                f'Feature order mismatch.\n'
                f'  Model was trained with : {self.feature_keys}\n'
                f'  This file expects      : {FEATURE_KEYS}\n'
                f'Re-train or fix FEATURE_KEYS to match.'
            )

    def discriminant_scores(self, y_hat):
        """H&P equation (2), evaluated for every class."""
        scores = {}
        for i, c in enumerate(self.class_order):
            m_c = self.class_means[i]
            prior_c = self.priors[i]
            scores[c] = float(
                2 * m_c.T @ self.K_inv @ y_hat
                - m_c.T @ self.K_inv @ m_c
                + 2 * np.log(prior_c)
            )
        return scores

    def project(self, x):
        """x: (n_features,) -> (2,)"""
        return self.W.T @ x


_model_cache = None


def _get_model():
    global _model_cache
    if _model_cache is None:
        _model_cache = LDAModel()
    return _model_cache


def _isnan(v):
    try:
        return np.isnan(float(v))
    except (TypeError, ValueError):
        return True


def normalize_features(features_dict, baseline=None):
    """
    Subtracts baseline values where available (hr_mean, rmssd, scl_mean).
    pnn50 / lf_hf_ratio / scr_count pass through unchanged — same
    limitation threshold_stress.py already has, made explicit here rather
    than silently assumed.

    Returns (normalized_dict, missing_baseline_keys)
    """
    normalized = {}
    missing_baseline_for = []

    for key in FEATURE_KEYS:
        val = features_dict.get(key, np.nan)
        baseline_key = BASELINE_KEY_MAP.get(key)

        if baseline_key is None:
            # no baseline concept for this feature — pass through
            normalized[key] = val
            continue

        if baseline is None or baseline.get(baseline_key) is None:
            missing_baseline_for.append(key)
            normalized[key] = val  # fall back to raw value, flagged
            continue

        if _isnan(val):
            normalized[key] = np.nan
        else:
            normalized[key] = val - baseline[baseline_key]

    return normalized, missing_baseline_for


def softmax_confidence(scores_dict):
    """
    Converts the 3 raw discriminant scores into a 0-1 confidence for the
    winning class, via softmax. This is NOT part of H&P's published method
    (they only report the argmax label) — it's added here purely so Phase A
    has a confidence number to put in context.json, on the same 0-1 scale
    threshold_stress.py's 'prob' already uses.
    """
    classes = list(scores_dict.keys())
    vals = np.array([scores_dict[c] for c in classes])
    vals = vals - vals.max()  # numerical stability
    exp_vals = np.exp(vals)
    probs = exp_vals / exp_vals.sum()
    return {c: float(p) for c, p in zip(classes, probs)}


def predict_stress_lda(features_dict, baseline=None):
    """
    Drop-in 3-class counterpart to threshold_stress.predict_stress().

    Returns
    -------
    label      : str    'low' | 'medium' | 'high'  (or 'UNKNOWN' if features missing)
    confidence : float  softmax probability of the winning class
    detail     : dict   discriminant scores per class + normalization notes,
                         for logging / Phase A context_builder.py
    """
    model = _get_model()

    missing_features = [k for k in FEATURE_KEYS if _isnan(features_dict.get(k, np.nan))]
    if len(missing_features) == len(FEATURE_KEYS):
        detail = {'reason': 'no features available'}
        _print_result('UNKNOWN', 0.0, {}, detail)
        return 'UNKNOWN', 0.0, detail

    normalized, missing_baseline_for = normalize_features(features_dict, baseline)

    # Any remaining NaN after normalization cannot go into the matrix
    # multiply — impute with 0.0 (i.e. "assume baseline-equal for this
    # feature") and flag it clearly rather than silently crashing or
    # silently guessing a non-zero value.
    imputed_for = []
    x = np.zeros(len(FEATURE_KEYS))
    for i, k in enumerate(FEATURE_KEYS):
        v = normalized[k]
        if _isnan(v):
            x[i] = 0.0
            imputed_for.append(k)
        else:
            x[i] = v

    y_hat = model.project(x)
    scores = model.discriminant_scores(y_hat)
    confidences = softmax_confidence(scores)

    label = max(scores, key=scores.get)
    confidence = confidences[label]

    detail = {
        'raw_features'        : {k: features_dict.get(k, np.nan) for k in FEATURE_KEYS},
        'normalized_features' : normalized,
        'missing_baseline_for': missing_baseline_for,
        'imputed_for'         : imputed_for,
        'missing_features'    : missing_features,
        'projected_point'     : y_hat.tolist(),
        'discriminant_scores' : scores,
        'class_confidences'   : confidences,
    }

    _print_result(label, confidence, scores, detail)

    return label, confidence, detail


def _print_result(label, confidence, scores, detail):
    print(f'\n  {"─"*52}')
    print(f'  FISHER LDA STRESS CLASSIFICATION')
    print(f'  {"─"*52}')
    if scores:
        for c, s in scores.items():
            marker = '◀ predicted' if c == label else ''
            print(f'    g_{c:<8} = {s:>10.4f}   {marker}')
    if detail.get('missing_baseline_for'):
        print(f'  ⚠ No baseline for: {detail["missing_baseline_for"]} '
              f'(used raw value instead)')
    if detail.get('imputed_for'):
        print(f'  ⚠ Imputed as 0 (missing): {detail["imputed_for"]}')
    print(f'  {"─"*52}')
    print(f'  Label      : {label.upper()}')
    print(f'  Confidence : {confidence:.2f}')
    print(f'  {"─"*52}')

def run_stage5(stage4_out):
    print('\n' + '='*60)
    print('  STAGE 5: Fisher LDA Classification')
    print('='*60)

    features = stage4_out['features']
    baseline = stage4_out.get('baseline')
    if baseline is None:
        from models.threshold_stress import load_baseline
        baseline = load_baseline()

    try:
        lda_label, lda_conf, lda_detail = predict_stress_lda(features, baseline=baseline)
    except FileNotFoundError:
        lda_label  = None
        lda_conf   = None
        lda_detail = {'reason': 'lda_model.npz not found — run train/train_lda.py first'}
        print('  ⚠ LDA model not found. Run train/train_lda.py first.')

    lda_str    = lda_label.upper() if lda_label else 'N/A'
    thresh_str = 'STRESS' if stage4_out['label'] == 1 else 'CALM'

    print(f'\n  {"="*50}')
    print(f'  THRESHOLD  :  {thresh_str}  (conf {stage4_out["confidence"]:.2f})')
    if lda_conf is not None:
        print(f'  LDA        :  {lda_str}  (conf {lda_conf:.2f})')
    else:
        print(f'  LDA        :  {lda_str}')
    print(f'  {"="*50}')

    print('\n  Stage 5 complete.')
    print('='*60)

    return {
        **stage4_out,
        'lda_label' : lda_label,
        'lda_conf'  : lda_conf,
        'lda_detail': lda_detail,
    }
    
    
if __name__ == '__main__':
    # Quick smoke test using fabricated values — NOT a real session.
    # Run this only to confirm the model loads and the shapes line up.
    fake_features = {
        'hr_mean'    : 95.0,
        'rmssd'      : 22.0,
        'pnn50'      : 9.0,
        'lf_hf_ratio': 2.1,
        'scl_mean'   : 0.04,
        'scr_count'  : 5,
    }
    fake_baseline = {
        'hr_baseline'  : 70.0,
        'rmssd_baseline': 40.0,
        'scl_baseline' : 0.02,
    }
    predict_stress_lda(fake_features, baseline=fake_baseline)