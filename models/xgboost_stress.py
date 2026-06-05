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
import warnings
warnings.filterwarnings('ignore')

FEATURES = [
    'scr_count', 'scr_amp_mean', 'scr_amp_max', 'scl_mean', 'scl_slope',
    'hr_mean', 'ibi_mean', 'rmssd', 'pnn50', 'lf_hf_ratio',
    'activity_magnitude', 'jerk_variance', 'orientation_stability',
    'ppg_quality_score', 'motion_contaminated'
]

DATA_PATH  = r'D:\stress_pipeline\data\drivedb_features.csv'
MODEL_DIR  = r'D:\stress_pipeline\models'


def load_data():
    df = pd.read_csv(DATA_PATH)
    print(f'Loaded {len(df)} windows from {df["record"].nunique()} subjects')
    print(f'Label balance:\n{df["label_binary"].value_counts()}\n')
    return df


def train_evaluate(df):
    X      = df[FEATURES].values
    y      = df['label_binary'].values
    groups = LabelEncoder().fit_transform(df['record'])   # subject IDs

    # Leave-One-Subject-Out cross validation
    # Each fold: train on N-1 subjects, test on 1 subject
    # This is the correct way — prevents data leakage across subjects
    cv     = StratifiedGroupKFold(n_splits=df['record'].nunique())

    fold_results = []
    all_y_true   = []
    all_y_pred   = []
    all_y_prob   = []

    print('=== Leave-One-Subject-Out Cross Validation ===\n')

    for fold, (train_idx, test_idx) in enumerate(cv.split(X, y, groups)):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        test_subject    = df['record'].iloc[test_idx[0]]

        model = XGBClassifier(
            n_estimators      = 200,
            max_depth         = 4,
            learning_rate     = 0.05,
            subsample         = 0.8,
            colsample_bytree  = 0.8,
            scale_pos_weight  = (y_train==0).sum() / (y_train==1).sum(),
            use_label_encoder = False,
            eval_metric       = 'logloss',
            random_state      = 42,
            verbosity         = 0,
        )

        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]

        acc = accuracy_score(y_test, y_pred)
        auc = roc_auc_score(y_test, y_prob)

        fold_results.append({'subject': test_subject, 'acc': acc, 'auc': auc})
        all_y_true.extend(y_test)
        all_y_pred.extend(y_pred)
        all_y_prob.extend(y_prob)

        print(f'  Fold {fold+1:02d} | test={test_subject:<12} '
              f'acc={acc:.3f}  auc={auc:.3f}')

    print('\n=== Overall Results ===')
    print(classification_report(all_y_true, all_y_pred,
                                 target_names=['calm', 'stress']))

    cm  = confusion_matrix(all_y_true, all_y_pred)
    auc = roc_auc_score(all_y_true, all_y_prob)
    acc = accuracy_score(all_y_true, all_y_pred)

    print(f'Confusion Matrix:\n{cm}')
    print(f'\nOverall Accuracy : {acc:.3f}')
    print(f'Overall AUC      : {auc:.3f}')

    results_df = pd.DataFrame(fold_results)
    print(f'\nPer-subject summary:')
    print(results_df.to_string(index=False))
    print(f'\nMean Accuracy : {results_df["acc"].mean():.3f} '
          f'+/- {results_df["acc"].std():.3f}')
    print(f'Mean AUC      : {results_df["auc"].mean():.3f} '
          f'+/- {results_df["auc"].std():.3f}')

    return results_df


def train_final_model(df):
    """Train on ALL data for deployment."""
    print('\n=== Training Final Model on All Data ===')

    X = df[FEATURES].values
    y = df['label_binary'].values

    model = XGBClassifier(
        n_estimators      = 200,
        max_depth         = 4,
        learning_rate     = 0.05,
        subsample         = 0.8,
        colsample_bytree  = 0.8,
        scale_pos_weight  = (y==0).sum() / (y==1).sum(),
        use_label_encoder = False,
        eval_metric       = 'logloss',
        random_state      = 42,
        verbosity         = 0,
    )
    model.fit(X, y)

    # feature importance
    importance = dict(zip(FEATURES, model.feature_importances_))
    importance = dict(sorted(importance.items(),
                             key=lambda x: x[1], reverse=True))

    print('\nFeature Importance (top 10):')
    for i, (feat, imp) in enumerate(importance.items()):
        if i >= 10:
            break
        print(f'  {feat:<28} {imp:.4f}')

    # save model
    os.makedirs(MODEL_DIR, exist_ok=True)
    model_path = os.path.join(MODEL_DIR, 'xgboost_drivedb.json')
    model.save_model(model_path)
    print(f'\nModel saved to {model_path}')

    # save feature importance
    imp_path = os.path.join(MODEL_DIR, 'feature_importance.json')
    with open(imp_path, 'w') as f:
        json.dump({k: float(v) for k, v in importance.items()}, f, indent=2)

    return model


def predict_single(features_dict, model_path=None):
    """
    Run inference on one feature vector (from our EmotiBit pipeline).
    features_dict: the 'features_raw' dict from Stage 5
    Returns: label (0=calm, 1=stress), probability
    """
    if model_path is None:
        model_path = os.path.join(MODEL_DIR, 'xgboost_drivedb.json')

    model = XGBClassifier()
    model.load_model(model_path)

    x = np.array([[features_dict.get(f, np.nan) for f in FEATURES]])
    label = int(model.predict(x)[0])
    prob  = float(model.predict_proba(x)[0][1])

    label_str = 'STRESS' if label == 1 else 'CALM'
    print(f'\nPrediction : {label_str}  (stress probability: {prob:.2f})')
    return label, prob


if __name__ == '__main__':
    df           = load_data()
    results      = train_evaluate(df)
    final_model  = train_final_model(df)