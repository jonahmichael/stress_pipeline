import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (classification_report, confusion_matrix,
                             accuracy_score, f1_score)
from sklearn.model_selection import GroupShuffleSplit
import warnings
warnings.filterwarnings('ignore')

# ── Config ─────────────────────────────────────────────────────────────────────
MASTER_CSV   = r'D:\stress_pipeline\hexoskin\master_features.csv'
RANDOM_STATE = 42
TEST_SIZE    = 0.2   # 80/20 subject-wise split

FEATURE_COLS = [
    'ecg_hr_mean', 'ecg_hr_std', 'ecg_rmssd', 'ecg_sdnn',
    'ecg_pnn50', 'ecg_mean_rr',
    'resp_abd_rate', 'resp_abd_amplitude',
    'resp_tho_rate', 'resp_tho_amplitude',
    'acc_x_mean', 'acc_x_std',
    'acc_y_mean', 'acc_y_std',
    'acc_z_mean', 'acc_z_std',
    'acc_mag_mean', 'acc_mag_std', 'acc_rms'
]

# ── Load & Clean ───────────────────────────────────────────────────────────────
def load_and_clean(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    before = len(df)
    df = df.dropna(subset=FEATURE_COLS)
    after = len(df)
    print(f"Dropped {before - after} NaN rows → {after} windows remaining")
    return df

# ── Subject-wise Split ─────────────────────────────────────────────────────────
def subject_split(df: pd.DataFrame):
    """
    GroupShuffleSplit ensures no subject appears in both train and test.
    Groups = user_id, so all windows of a subject go to one side only.
    """
    gss = GroupShuffleSplit(n_splits=1, test_size=TEST_SIZE,
                            random_state=RANDOM_STATE)
    groups = df['user_id'].values
    train_idx, test_idx = next(gss.split(df, df['label'], groups))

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
    print(f"Accuracy : {accuracy_score(y_true, y_pred):.4f}")
    print(f"F1 (macro): {f1_score(y_true, y_pred, average='macro'):.4f}")
    print(f"F1 (weighted): {f1_score(y_true, y_pred, average='weighted'):.4f}")
    print(f"\nClassification Report:")
    label_names = ['calm', 'mild', 'moderate', 'high', 'heavy']
    print(classification_report(y_true, y_pred, target_names=label_names))
    print(f"Confusion Matrix:")
    print(confusion_matrix(y_true, y_pred))

# ── Main ───────────────────────────────────────────────────────────────────────
if __name__ == '__main__':

    # 1. Load and clean
    df = load_and_clean(MASTER_CSV)

    # 2. Subject-wise split
    train_df, test_df = subject_split(df)

    X_train = train_df[FEATURE_COLS].values
    y_train = train_df['label'].values
    X_test  = test_df[FEATURE_COLS].values
    y_test  = test_df['label'].values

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

    # 6. Feature importance (RF only)
    print(f"\n{'='*55}")
    print("FEATURE IMPORTANCES (Random Forest):")
    print(f"{'='*55}")
    importances = pd.Series(rf.feature_importances_, index=FEATURE_COLS)
    importances = importances.sort_values(ascending=False)
    for feat, imp in importances.items():
        bar = '█' * int(imp * 200)
        print(f"  {feat:<25} {imp:.4f}  {bar}")