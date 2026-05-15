# ─────────────────────────────────────────────
#  models.py  —  train & evaluate
#               Logistic Regression, Random Forest, XGBoost
# ─────────────────────────────────────────────

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import (
    cross_val_score, StratifiedKFold, RandomizedSearchCV, train_test_split,
)
from sklearn.metrics import (
    accuracy_score, roc_auc_score, classification_report,
)
from xgboost import XGBClassifier
import optuna
optuna.logging.set_verbosity(optuna.logging.WARNING)

from config import RANDOM_STATE

CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)


# ── Logistic Regression ───────────────────────────────────────────────────────

def train_logistic_regression(X_train, y_train):
    """C-sweep → pick best C → fit final model."""
    C_values = [0.001, 0.01, 0.05, 0.1, 0.5, 1, 5, 10, 50, 100]
    cv_means = []

    print("=== LR — C Optimization ===")
    for C in C_values:
        scores = cross_val_score(
            LogisticRegression(C=C, solver="lbfgs", max_iter=1000,
                               random_state=RANDOM_STATE),
            X_train, y_train, cv=CV, scoring="accuracy",
        )
        cv_means.append(scores.mean())
        print(f"  C={C:>6} → {scores.mean():.4f} ± {scores.std():.4f}")

    best_C = C_values[int(np.argmax(cv_means))]
    print(f"\nBest C = {best_C}  (CV acc = {max(cv_means):.4f})")

    model = LogisticRegression(C=best_C, solver="lbfgs", max_iter=1000,
                               random_state=RANDOM_STATE)
    model.fit(X_train, y_train)
    return model, best_C, C_values, cv_means


# ── Random Forest ─────────────────────────────────────────────────────────────

def train_random_forest(X_train, y_train):
    """RandomizedSearchCV (20 iters) → best estimator."""
    param_dist = {
        "n_estimators"     : [100, 200, 300, 500],
        "max_depth"        : [None, 10, 20, 30],
        "min_samples_split": [2, 5, 10],
        "min_samples_leaf" : [1, 2, 4],
        "max_features"     : ["sqrt", "log2", 0.5],
        "class_weight"     : [None, "balanced"],
    }

    print("\n=== RF — RandomizedSearchCV ===")
    rf_search = RandomizedSearchCV(
        RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1),
        param_distributions=param_dist,
        n_iter=20, cv=CV, scoring="accuracy",
        random_state=RANDOM_STATE, n_jobs=-1,
        return_train_score=True, verbose=1,
    )
    rf_search.fit(X_train, y_train)

    print("\nBest Parameters:")
    for k, v in rf_search.best_params_.items():
        print(f"  {k}: {v}")
    print(f"Best CV accuracy: {rf_search.best_score_:.4f}")

    return rf_search.best_estimator_, rf_search


# ── XGBoost ───────────────────────────────────────────────────────────────────

def train_xgboost(X_train, y_train, n_trials: int = 80):
    """Optuna TPE search → early stopping → final fit on full train."""

    # --- Optuna objective
    def objective(trial):
        params = dict(
            n_estimators      =trial.suggest_int  ("n_estimators",      100, 800),
            learning_rate     =trial.suggest_float("learning_rate",     0.005, 0.3, log=True),
            max_depth         =trial.suggest_int  ("max_depth",         3, 10),
            min_child_weight  =trial.suggest_int  ("min_child_weight",  1, 10),
            gamma             =trial.suggest_float("gamma",             0.0, 5.0),
            subsample         =trial.suggest_float("subsample",         0.5, 1.0),
            colsample_bytree  =trial.suggest_float("colsample_bytree",  0.4, 1.0),
            colsample_bylevel =trial.suggest_float("colsample_bylevel", 0.4, 1.0),
            reg_alpha         =trial.suggest_float("reg_alpha",         1e-8, 10.0, log=True),
            reg_lambda        =trial.suggest_float("reg_lambda",        1e-8, 10.0, log=True),
        )
        model = XGBClassifier(
            **params, eval_metric="logloss",
            use_label_encoder=False, random_state=RANDOM_STATE, n_jobs=-1,
        )
        scores = cross_val_score(model, X_train, y_train,
                                 cv=CV, scoring="accuracy", n_jobs=-1)
        return scores.mean()

    print(f"\n=== XGBoost — Optuna ({n_trials} trials) ===")
    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE),
    )
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)
    print(f"Best CV accuracy: {study.best_value:.4f}")

    # --- Early stopping to find optimal n_estimators
    X_tr2, X_val2, y_tr2, y_val2 = train_test_split(
        X_train, y_train, test_size=0.15,
        random_state=RANDOM_STATE, stratify=y_train,
    )
    best_p = study.best_params.copy()
    best_p.pop("n_estimators", None)

    xgb_es = XGBClassifier(
        **best_p, n_estimators=2000,
        eval_metric="logloss", random_state=RANDOM_STATE,
        n_jobs=-1, early_stopping_rounds=40,
    )
    xgb_es.fit(X_tr2, y_tr2, eval_set=[(X_val2, y_val2)], verbose=False)
    optimal_n = xgb_es.best_iteration + 1
    print(f"Early stopping chose n_estimators = {optimal_n}")

    # --- Final model on full training set
    best_p_final = study.best_params.copy()
    best_p_final["n_estimators"] = optimal_n
    model = XGBClassifier(
        **best_p_final, eval_metric="logloss",
        use_label_encoder=False, random_state=RANDOM_STATE, n_jobs=-1,
    )
    model.fit(X_train, y_train)
    return model, study, optimal_n


# ── Shared evaluation helper ──────────────────────────────────────────────────

def evaluate_model(name, model, X_train, X_test, y_train, y_test):
    """Print train/CV/test accuracy + classification report."""
    y_pred  = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    train_acc = model.score(X_train, y_train)
    test_acc  = accuracy_score(y_test, y_pred)
    auc       = roc_auc_score(y_test, y_proba)
    cv_scores = cross_val_score(model, X_train, y_train,
                                cv=CV, scoring="accuracy")
    gap = train_acc - test_acc
    verdict = (
        "✅ Excellent generalization" if gap < 0.02 else
        "✅ Good generalization"      if gap < 0.06 else
        "⚠️  Slight overfitting"
    )

    print(f"\n{'='*50}")
    print(f"  {name}")
    print(f"{'='*50}")
    print(f"  Train accuracy  : {train_acc:.4f}")
    print(f"  CV  accuracy    : {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
    print(f"  Test accuracy   : {test_acc:.4f}")
    print(f"  Train-test gap  : {gap:.4f}  →  {verdict}")
    print(f"  ROC AUC         : {auc:.4f}")
    print()
    print(classification_report(y_test, y_pred,
                                target_names=["Dropout", "Graduate"]))

    return {
        "model"    : model,
        "y_pred"   : y_pred,
        "y_proba"  : y_proba,
        "train_acc": train_acc,
        "test_acc" : test_acc,
        "cv_scores": cv_scores,
        "auc"      : auc,
        "gap"      : gap,
    }
