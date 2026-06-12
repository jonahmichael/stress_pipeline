# models/xgboost_stress.py

import pandas as pd
import numpy as np
import os
import json
from xgboost import XGBClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import (classification_report, confusion_matrix,
                              roc_auc_score, accuracy_score)
from sklearn.preprocessing import LabelEncoder
from imblearn.over_sampling import SMOTE
import warnings
warnings.filterwarnings('ignore')

FEATURES = [
    'scr_count', 'scr_amp_mean', 'scr_amp_max', 'scl_mean', 'scl_slope',
    'hr_mean', 'ibi_mean', 'rmssd', 'pnn50', 'lf_hf_ratio',
    'ppg_quality_score',
]

DATA_PATH        = r'D:\stress_pipeline\data\drivedb_features.csv'
MODEL_DIR        = r'D:\stress_pipeline\models'
STRESS_THRESHOLD = 0.60   # raise from 0.5 → reduce false STRESS predictions


# ── Data loading ──────────────────────────────────────────────────────────────

def load_data(use_clean_labels=True):
    """
    use_clean_labels=True:
        Drop ambiguous 3-class label=1 (medium stress) windows.
        Use only class 0 (baseline/calm) and class 2 (high stress).
        This removes 681 ambiguous windows that blur the decision boundary
        and are the primary reason the model is biased toward STRESS.

    use_clean_labels=False:
        Use all windows with binary label as-is (original behaviour).
    """
    df = pd.read_csv(DATA_PATH)

    print('=' * 60)
    print('  DATA LOADING')
    print('=' * 60)
    print(f'\n  Total windows loaded   : {len(df)}')
    print(f'  Subjects               : {df["record"].nunique()}')

    if use_clean_labels:
        before = len(df)
        df     = df[df['label_3class'] != 1].copy()
        df['label_binary'] = (df['label_3class'] == 2).astype(int)
        print(f'\n  Clean-label mode: dropped {before - len(df)} ambiguous '
              f'(medium-stress) windows')

    calm   = (df['label_binary'] == 0).sum()
    stress = (df['label_binary'] == 1).sum()
    ratio  = stress / calm if calm > 0 else float('inf')

    print(f'\n  Label distribution:')
    print(f'    CALM   (0) : {calm}   ({100*calm/len(df):.1f}%)')
    print(f'    STRESS (1) : {stress}   ({100*stress/len(df):.1f}%)')
    print(f'    Ratio      : {ratio:.2f}x  '
          f'{"⚠ imbalanced — SMOTE will be applied" if ratio > 1.5 else "✓ acceptable"}')
    print()

    return df


# ── Training ──────────────────────────────────────────────────────────────────

def _make_model(scale_pos_weight):
    return XGBClassifier(
        n_estimators     = 300,
        max_depth        = 4,
        learning_rate    = 0.05,
        subsample        = 0.8,
        colsample_bytree = 0.8,
        scale_pos_weight = scale_pos_weight,
        eval_metric      = 'logloss',
        random_state     = 42,
        verbosity        = 0,
    )


def train_evaluate(df):
    """
    Leave-One-Subject-Out cross validation with SMOTE on training folds.
    SMOTE is applied ONLY inside each training fold — never on test data.
    This prevents data leakage while correcting class imbalance.
    """
    X      = df[FEATURES].values
    y      = df['label_binary'].values
    groups = LabelEncoder().fit_transform(df['record'])

    cv = StratifiedGroupKFold(n_splits=df['record'].nunique())

    fold_results = []
    all_y_true, all_y_pred, all_y_prob = [], [], []

    print('=' * 60)
    print('  CROSS VALIDATION  (Leave-One-Subject-Out)')
    print('=' * 60)
    print(f'\n  {"Fold":<6}  {"Subject":<14}  {"Acc":>6}  {"AUC":>6}  '
          f'{"Calm_n":>7}  {"Stress_n":>9}')
    print(f'  {"-"*56}')

    for fold, (train_idx, test_idx) in enumerate(cv.split(X, y, groups)):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        subject         = df['record'].iloc[test_idx[0]]

        # SMOTE on training fold only
        calm_n   = (y_train == 0).sum()
        stress_n = (y_train == 1).sum()

        if calm_n >= 6 and stress_n >= 6 and calm_n != stress_n:
            try:
                sm              = SMOTE(random_state=42, k_neighbors=5)
                X_train, y_train = sm.fit_resample(X_train, y_train)
            except Exception:
                pass   # SMOTE can fail if a class has too few samples

        spw   = (y_train == 0).sum() / max((y_train == 1).sum(), 1)
        model = _make_model(scale_pos_weight=spw)
        model.fit(X_train, y_train)

        y_pred = (model.predict_proba(X_test)[:, 1] >= STRESS_THRESHOLD).astype(int)
        y_prob = model.predict_proba(X_test)[:, 1]

        acc = accuracy_score(y_test, y_pred)
        try:
            auc = roc_auc_score(y_test, y_prob)
        except ValueError:
            auc = float('nan')

        fold_results.append({'subject': subject, 'acc': acc, 'auc': auc})
        all_y_true.extend(y_test)
        all_y_pred.extend(y_pred)
        all_y_prob.extend(y_prob)

        cn = (y_test == 0).sum()
        sn = (y_test == 1).sum()
        print(f'  {fold+1:<6}  {str(subject):<14}  {acc:>6.3f}  '
              f'{auc:>6.3f}  {cn:>7}  {sn:>9}')

    print(f'  {"-"*56}')

    print(f'\n  Overall Results:')
    print()
    print(classification_report(all_y_true, all_y_pred,
                                 target_names=['calm', 'stress'],
                                 digits=3))

    cm  = confusion_matrix(all_y_true, all_y_pred)
    tn, fp, fn, tp = cm.ravel()

    try:
        auc_overall = roc_auc_score(all_y_true, all_y_prob)
    except ValueError:
        auc_overall = float('nan')

    acc_overall = accuracy_score(all_y_true, all_y_pred)

    print(f'  Confusion matrix:')
    print(f'                  Pred CALM   Pred STRESS')
    print(f'    True CALM  :  {tn:>8}    {fp:>10}')
    print(f'    True STRESS:  {fn:>8}    {tp:>10}')
    print(f'\n  False STRESS rate : {fp/(fp+tn):.3f}  '
          f'(fraction of calm windows called stress)')
    print(f'  Overall Accuracy  : {acc_overall:.3f}')
    print(f'  Overall AUC       : {auc_overall:.3f}')

    results_df = pd.DataFrame(fold_results)
    valid      = results_df.dropna(subset=['auc'])
    print(f'\n  Per-subject mean:')
    print(f'    Accuracy : {results_df["acc"].mean():.3f} '
          f'+/- {results_df["acc"].std():.3f}')
    print(f'    AUC      : {valid["auc"].mean():.3f} '
          f'+/- {valid["auc"].std():.3f}')

    return results_df


# ── Final model ───────────────────────────────────────────────────────────────

def train_final_model(df):
    """
    Train on ALL clean-label data for deployment.
    Uses SMOTE to balance classes before fitting.
    """
    print('\n' + '=' * 60)
    print('  TRAINING FINAL MODEL')
    print('=' * 60)

    X = df[FEATURES].values
    y = df['label_binary'].values

    # fill NaN with column medians (XGBoost can handle NaN but SMOTE cannot)
    col_medians = np.nanmedian(X, axis=0)
    for col in range(X.shape[1]):
        mask = np.isnan(X[:, col])
        X[mask, col] = col_medians[col]

    # SMOTE to balance
    calm_n, stress_n = (y == 0).sum(), (y == 1).sum()
    print(f'\n  Before SMOTE: CALM={calm_n}  STRESS={stress_n}')

    if calm_n >= 6 and stress_n >= 6 and calm_n != stress_n:
        try:
            sm      = SMOTE(random_state=42, k_neighbors=5)
            X, y    = sm.fit_resample(X, y)
            print(f'  After  SMOTE: CALM={( y==0).sum()}  STRESS={(y==1).sum()}')
        except Exception as e:
            print(f'  SMOTE failed ({e}) — continuing without')

    spw   = (y == 0).sum() / max((y == 1).sum(), 1)
    model = _make_model(scale_pos_weight=spw)
    model.fit(X, y)

    # feature importance
    importance = dict(sorted(
        zip(FEATURES, model.feature_importances_),
        key=lambda x: x[1], reverse=True
    ))

    print(f'\n  Feature importance (top 10):')
    for i, (feat, imp) in enumerate(importance.items()):
        if i >= 10: break
        bar = '█' * int(imp * 100)
        print(f'  {feat:<28}  {imp:.4f}  {bar}')

    # save
    os.makedirs(MODEL_DIR, exist_ok=True)
    model_path = os.path.join(MODEL_DIR, 'xgboost_drivedb.json')
    model.save_model(model_path)

    imp_path = os.path.join(MODEL_DIR, 'feature_importance.json')
    with open(imp_path, 'w') as f:
        json.dump({k: float(v) for k, v in importance.items()}, f, indent=2)

    thresh_path = os.path.join(MODEL_DIR, 'model_config.json')
    with open(thresh_path, 'w') as f:
        json.dump({'stress_threshold': STRESS_THRESHOLD,
                   'features': FEATURES}, f, indent=2)

    print(f'\n  Model saved        → {model_path}')
    print(f'  Feature importance → {imp_path}')
    print(f'  Model config       → {thresh_path}')

    return model


# ── Inference ─────────────────────────────────────────────────────────────────

def predict_single(features_dict, model_path=None):
    """
    Run inference on one feature vector from the EmotiBit pipeline.

    Parameters
    ----------
    features_dict : dict   'features_raw' from Stage 5
    model_path    : str    path to saved .json model (uses default if None)

    Returns
    -------
    label : int    0 = CALM, 1 = STRESS
    prob  : float  stress probability [0, 1]
    """
    if model_path is None:
        model_path = os.path.join(MODEL_DIR, 'xgboost_drivedb.json')

    if not os.path.exists(model_path):
        print(f'  ⚠ Model not found at {model_path}')
        print(f'    Run xgboost_stress.py directly to train and save the model.')
        return 0, 0.0

    # load threshold from config if saved, else use module default
    thresh      = STRESS_THRESHOLD
    config_path = os.path.join(MODEL_DIR, 'model_config.json')
    if os.path.exists(config_path):
        with open(config_path) as f:
            cfg    = json.load(f)
            thresh = cfg.get('stress_threshold', STRESS_THRESHOLD)

    model = XGBClassifier()
    model.load_model(model_path)

    # build feature vector — NaN allowed, XGBoost handles natively
    x = np.array([[features_dict.get(f, np.nan) for f in FEATURES]])

    prob  = float(model.predict_proba(x)[0][1])
    label = 1 if prob >= thresh else 0

    label_str = 'STRESS' if label == 1 else 'CALM'
    print(f'\n  Prediction : {label_str}  '
          f'(stress prob: {prob:.3f}  threshold: {thresh})')

    return label, prob


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == '__main__':
    df          = load_data(use_clean_labels=True)
    results     = train_evaluate(df)
    final_model = train_final_model(df)