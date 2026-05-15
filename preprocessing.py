# ─────────────────────────────────────────────
#  preprocessing.py  —  load, clean, engineer,
#                        encode, scale
# ─────────────────────────────────────────────

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from config import (
    DATA_PATH, SEP, RANDOM_STATE, TEST_SIZE,
    COLS_TO_CAP, HIGH_CARD_COLS, SKIP_SCALING_COLS,
)


# ── 1. Load ───────────────────────────────────────────────────────────────────

def load_data(path: str = DATA_PATH, sep: str = SEP) -> pd.DataFrame:
    df = pd.read_csv(path, sep=sep)
    df.columns = df.columns.str.strip()
    print(f"Full dataset loaded: {df.shape}")
    print(df["Target"].value_counts().to_string())
    return df


# ── 2. Filter to binary (Graduate vs Dropout) ────────────────────────────────

def filter_binary(df: pd.DataFrame) -> pd.DataFrame:
    df = df[df["Target"].isin(["Graduate", "Dropout"])].copy()
    print(f"\nBinary dataset (Enrolled removed): {df.shape}")
    print(df["Target"].value_counts().to_string())
    return df


# ── 3. Outlier capping (Winsorization) ───────────────────────────────────────

def cap_outliers(df: pd.DataFrame, cols: list = COLS_TO_CAP) -> pd.DataFrame:
    for col in cols:
        Q1, Q3 = df[col].quantile(0.25), df[col].quantile(0.75)
        IQR = Q3 - Q1
        lower, upper = Q1 - 1.5 * IQR, Q3 + 1.5 * IQR
        n = ((df[col] < lower) | (df[col] > upper)).sum()
        df[col] = df[col].clip(lower=lower, upper=upper)
        print(f"  '{col}': {n} outliers capped")
    print("Outlier capping done.")
    return df


# ── 4. Feature engineering ───────────────────────────────────────────────────

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df["Grade_Trend"]        = (df["Curricular units 2nd sem (grade)"]
                                - df["Curricular units 1st sem (grade)"])
    df["Approval_Rate_1sem"] = (df["Curricular units 1st sem (approved)"]
                                / df["Curricular units 1st sem (enrolled)"]
                                .replace(0, np.nan)).fillna(0)
    df["Approval_Rate_2sem"] = (df["Curricular units 2nd sem (approved)"]
                                / df["Curricular units 2nd sem (enrolled)"]
                                .replace(0, np.nan)).fillna(0)
    df["Total_Approved"]     = (df["Curricular units 1st sem (approved)"]
                                + df["Curricular units 2nd sem (approved)"])
    df["Avg_Grade"]          = (df["Curricular units 1st sem (grade)"]
                                + df["Curricular units 2nd sem (grade)"]) / 2
    df["Financial_Risk"]     = (
        (df["Debtor"] == 1) | (df["Tuition fees up to date"] == 0)
    ).astype(int)
    df["Total_Evaluations"]  = (df["Curricular units 1st sem (evaluations)"]
                                + df["Curricular units 2nd sem (evaluations)"])

    # Interaction features
    df["Risk_x_Approval"]  = df["Financial_Risk"] * df["Approval_Rate_2sem"]
    df["Grade_x_Approved"] = df["Avg_Grade"] * df["Total_Approved"]
    df["Eval_to_Approved"] = (df["Total_Approved"]
                              / df["Total_Evaluations"].replace(0, np.nan)).fillna(0)

    print(f"Feature engineering done. Shape: {df.shape}")
    return df


# ── 5. Encode target & split ─────────────────────────────────────────────────

def encode_and_split(df: pd.DataFrame):
    df["Target"] = df["Target"].map({"Dropout": 0, "Graduate": 1})
    X = df.drop(columns=["Target"])
    y = df["Target"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    print(f"Train: {X_train.shape[0]}  |  Test: {X_test.shape[0]}")
    return X_train, X_test, y_train, y_test


# ── 6. Target encoding (fit on train only) ───────────────────────────────────

def target_encode(X_train, X_test, y_train, cols: list = HIGH_CARD_COLS):
    X_train = X_train.copy()
    X_test  = X_test.copy()
    for col in cols:
        if col not in X_train.columns:
            continue
        means = y_train.groupby(X_train[col]).mean()
        X_train[col + "_te"] = X_train[col].map(means)
        X_test[col  + "_te"] = X_test[col].map(means).fillna(means.mean())
        X_train.drop(columns=[col], inplace=True)
        X_test.drop(columns=[col],  inplace=True)
    print(f"Target encoding done. Shape: {X_train.shape}")
    return X_train, X_test


# ── 7. Scaling (fit on train only) ───────────────────────────────────────────

def scale_features(X_train, X_test, skip_cols: list = SKIP_SCALING_COLS):
    cols_to_scale = [c for c in X_train.columns if c not in skip_cols]
    scaler = StandardScaler()
    X_train_s = X_train.copy()
    X_test_s  = X_test.copy()
    X_train_s[cols_to_scale] = scaler.fit_transform(X_train[cols_to_scale])
    X_test_s[cols_to_scale]  = scaler.transform(X_test[cols_to_scale])
    print(f"Scaled {len(cols_to_scale)} columns, skipped {len(skip_cols)}")
    print(f"Final feature count: {X_train_s.shape[1]}")
    return X_train_s, X_test_s, scaler


# ── Master pipeline ───────────────────────────────────────────────────────────

def run_preprocessing():
    df = load_data()
    df = filter_binary(df)
    df = cap_outliers(df)
    df = engineer_features(df)
    X_train, X_test, y_train, y_test = encode_and_split(df)
    X_train, X_test                  = target_encode(X_train, X_test, y_train)
    X_train_s, X_test_s, scaler      = scale_features(X_train, X_test)
    return X_train_s, X_test_s, y_train, y_test, scaler
