import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (classification_report, confusion_matrix,
                             accuracy_score, f1_score)
from sklearn.model_selection import GroupShuffleSplit
import warnings
from xgboost import XGBClassifier
warnings.filterwarnings('ignore')

# ── Config ─────────────────────────────────────────────────────────────────────
MASTER_CSV   = r'D:\stress_pipeline\hexoskin\master_features.csv'
RANDOM_STATE = 42
TEST_SIZE    = 0.2

FEATURE_COLS = [
    # HRV — derivable from ECG (Hexoskin) and PPG (EmotiBit)
    'ecg_hr_mean', 'ecg_mean_rr', 'ecg_rmssd', 'ecg_sdnn', 'ecg_pnn50',
    # ACC — direct on both devices
    'acc_x_mean', 'acc_x_std',
    'acc_y_mean', 'acc_y_std',
    'acc_z_mean', 'acc_z_std',
    'acc_mag_mean', 'acc_mag_std', 'acc_rms'
]

# ══════════════════════════════════════════════════════════════════════════════
# FIX 2 — Per-Subject Normalization
# For each subject, subtract the mean of their Trip 1 (calm/baseline) windows
# from ALL their feature values across all trips.
# This removes inter-subject physiological baseline differences caused by
# differences in age, fitness level, resting HR, and posture.
# Citation: Tzevelekakis et al. (2021), Sensors, Section 3.1.4
# "For each subject we considered the ECG signal labeled as low stress as
#  the baseline, and subtracted each mean from all other segments."
# ══════════════════════════════════════════════════════════════════════════════
def per_subject_normalize(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    for user_id in df['user_id'].unique():
        user_mask    = df['user_id'] == user_id
        calm_mask    = user_mask & (df['label'] == 0)  # trip_1 = calm baseline

        if calm_mask.sum() == 0:
            print(f"  WARNING: {user_id} has no calm windows — skipping normalization")
            continue

        # Compute per-feature mean from this subject's calm windows
        baseline_mean = df.loc[calm_mask, FEATURE_COLS].mean()

        # Subtract baseline from ALL this subject's windows (including calm)
        df.loc[user_mask, FEATURE_COLS] = (
            df.loc[user_mask, FEATURE_COLS] - baseline_mean
        )

    return df

# ── Load, Clean, Normalize, Binarize ───────────────────────────────────────────
def load_and_prepare(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df.dropna(subset=FEATURE_COLS)

    print("Applying per-subject normalization...")
    df = per_subject_normalize(df)

    # Binarize
    df['binary_label'] = (df['label'] > 0).astype(int)

    calm   = (df['binary_label'] == 0).sum()
    stress = (df['binary_label'] == 1).sum()
    print(f"Binary label distribution:")
    print(f"  0 (calm)  : {calm}  windows")
    print(f"  1 (stress): {stress} windows")
    print(f"  ratio     : 1 : {stress/calm:.2f}")

    return df

# ── Subject-wise Split ─────────────────────────────────────────────────────────
def subject_split(df: pd.DataFrame):
    gss = GroupShuffleSplit(n_splits=1, test_size=TEST_SIZE,
                            random_state=RANDOM_STATE)
    groups = df['user_id'].values
    train_idx, test_idx = next(gss.split(df, df['binary_label'], groups))

    train_df = df.iloc[train_idx]
    test_df  = df.iloc[test_idx]

    print(f"\nTrain: {len(train_df)} windows | "
          f"{train_df['user_id'].nunique()} subjects")
    print(f"Test : {len(test_df)} windows  | "
          f"{test_df['user_id'].nunique()} subjects")
    print(f"Test subjects: {sorted(test_df['user_id'].unique())}")

    return train_df, test_df

# ── Evaluate ───────────────────────────────────────────────────────────────────
def evaluate(name: str, y_true, y_pred):
    print(f"\n{'='*55}")
    print(f"MODEL: {name}")
    print(f"{'='*55}")
    print(f"Accuracy     : {accuracy_score(y_true, y_pred):.4f}")
    print(f"F1 (macro)   : {f1_score(y_true, y_pred, average='macro'):.4f}")
    print(f"F1 (weighted): {f1_score(y_true, y_pred, average='weighted'):.4f}")
    print(f"\nClassification Report:")
    print(classification_report(y_true, y_pred,
                                target_names=['calm', 'stress']))
    print(f"Confusion Matrix:")
    print(confusion_matrix(y_true, y_pred))

# ── Main ───────────────────────────────────────────────────────────────────────
if __name__ == '__main__':

    # 1. Load, clean, normalize, binarize
    df = load_and_prepare(MASTER_CSV)

    # 2. Subject-wise split
    train_df, test_df = subject_split(df)

    X_train = train_df[FEATURE_COLS].values
    y_train = train_df['binary_label'].values
    X_test  = test_df[FEATURE_COLS].values
    y_test  = test_df['binary_label'].values

    # 3. Scale — fit on train only, apply to test
    scaler  = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test  = scaler.transform(X_test)

    # 4. Random Forest
    print("\nTraining Random Forest...")
    rf = RandomForestClassifier(
        n_estimators=200,
        max_depth=None,
        min_samples_leaf=2,
        class_weight='balanced',
        random_state=RANDOM_STATE,
        n_jobs=-1
    )
    rf.fit(X_train, y_train)
    evaluate("Random Forest", y_test, rf.predict(X_test))

    # 5. SVM
    print("\nTraining SVM...")
    svm = SVC(
        kernel='rbf',
        C=10,
        gamma='scale',
        class_weight='balanced',
        random_state=RANDOM_STATE
    )
    svm.fit(X_train, y_train)
    evaluate("SVM (RBF)", y_test, svm.predict(X_test))
    
    # 6. XGBoost
    print("\nTraining XGBoost...")

    # Compute scale_pos_weight to handle residual imbalance
    # = number of stress samples / number of calm samples in training set
    n_calm   = (y_train == 0).sum()
    n_stress = (y_train == 1).sum()
    scale_pw = n_stress / n_calm
    print(f"  scale_pos_weight: {scale_pw:.3f}")

    xgb = XGBClassifier(
        n_estimators     = 300,
        max_depth        = 6,
        learning_rate    = 0.05,
        subsample        = 0.8,
        colsample_bytree = 0.8,
        scale_pos_weight = scale_pw,
        use_label_encoder= False,
        eval_metric      = 'logloss',
        random_state     = RANDOM_STATE,
        n_jobs           = -1
    )
    xgb.fit(X_train, y_train)
    evaluate("XGBoost", y_test, xgb.predict(X_test))

    # XGBoost feature importances
    print(f"\n{'='*55}")
    print("FEATURE IMPORTANCES (XGBoost):")
    print(f"{'='*55}")
    importances_xgb = pd.Series(xgb.feature_importances_, index=FEATURE_COLS)
    importances_xgb = importances_xgb.sort_values(ascending=False)
    for feat, imp in importances_xgb.items():
        bar = '█' * int(imp * 200)
        print(f"  {feat:<25} {imp:.4f}  {bar}")

    # 7. Feature importances
    print(f"\n{'='*55}")
    print("FEATURE IMPORTANCES (Random Forest):")
    print(f"{'='*55}")
    importances = pd.Series(rf.feature_importances_, index=FEATURE_COLS)
    importances = importances.sort_values(ascending=False)
    for feat, imp in importances.items():
        bar = '█' * int(imp * 200)
        print(f"  {feat:<25} {imp:.4f}  {bar}")