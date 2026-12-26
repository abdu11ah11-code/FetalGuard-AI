"""Phases 4-6: stratified split, class-balancing experiments, tuning, model selection,
holdout evaluation and calibration check.

    python ml/train.py            (about 1-3 minutes on a laptop)
    python ml/train.py --fast     (smaller search, for quick checks)

Leakage rules followed here
  * duplicates are removed in preprocessing.py, before the split
  * the 20 % holdout is split off first and is not touched until the final evaluation
  * StandardScaler and SMOTE live inside the pipeline, so in cross-validation they are fit
    on the training folds only (imblearn's Pipeline applies SMOTE during fit, never predict)
"""
import argparse
import json
import sys
import time
import warnings
from datetime import UTC, datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import make_scorer, recall_score
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_validate, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import (  # noqa: E402
    ALL_MODELS,
    BEST_MODEL,
    CLASS_LIST,
    FEATURES,
    HOLDOUT_CSV,
    METRICS_JSON,
    MODELS_DIR,
    PROCESSED_CSV,
    SEED,
    TARGET,
    TRAIN_CSV,
)
from evaluate import classification_metrics, error_analysis, reliability_bins  # noqa: E402

MODEL_NAMES = ["SVM", "Random Forest", "XGBoost", "MLP"]
STRATEGIES = ["none", "class_weight", "smote"]
STRATEGY_LABEL = {"none": "No balancing", "class_weight": "Class weighting", "smote": "SMOTE"}

SCORING = {
    "macro_f1": "f1_macro",
    "accuracy": "accuracy",
    "macro_precision": "precision_macro",
    "macro_recall": "recall_macro",
    "pathological_recall": make_scorer(recall_score, labels=[2], average="macro", zero_division=0),
}

SEARCH_SPACE = {
    "SVM": {"clf__C": [0.5, 1, 3, 10, 30, 100], "clf__gamma": ["scale", 0.01, 0.03, 0.1, 0.3]},
    "Random Forest": {"clf__n_estimators": [200, 400], "clf__max_depth": [None, 12, 20],
                      "clf__min_samples_leaf": [1, 2, 4], "clf__max_features": ["sqrt", 0.5]},
    "XGBoost": {"clf__n_estimators": [200, 400, 600], "clf__max_depth": [3, 4, 6],
                "clf__learning_rate": [0.03, 0.05, 0.1], "clf__subsample": [0.8, 1.0],
                "clf__colsample_bytree": [0.7, 0.9], "clf__reg_lambda": [1, 3]},
    "MLP": {"clf__hidden_layer_sizes": [(64,), (128, 64), (64, 32)],
            "clf__alpha": [1e-4, 1e-3, 1e-2], "clf__learning_rate_init": [1e-3, 3e-3]},
}


def make_classifier(name, strategy):
    """One untuned candidate model; ``strategy="class_weight"`` balances the classes where it can."""
    cw = "balanced" if strategy == "class_weight" else None
    if name == "SVM":
        return SVC(kernel="rbf", C=10, gamma="scale", probability=True, class_weight=cw,
                   random_state=SEED)
    if name == "Random Forest":
        return RandomForestClassifier(n_estimators=300, class_weight=cw, n_jobs=-1,
                                      random_state=SEED)
    if name == "XGBoost":  # no class_weight; uses balanced sample weights at fit time instead
        return XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=5, subsample=0.9,
                             colsample_bytree=0.9, eval_metric="mlogloss", n_jobs=-1,
                             random_state=SEED)
    if name == "MLP":  # sklearn's MLP has no class_weight; class weighting = sample weights
        return MLPClassifier(hidden_layer_sizes=(128, 64), alpha=1e-3, max_iter=1500,
                             early_stopping=True, random_state=SEED)
    raise ValueError(name)


def make_pipeline(name, strategy):
    """Scaler, then SMOTE when ``strategy="smote"`` (it only acts while fitting), then the model."""
    steps = [("scaler", StandardScaler())]
    if strategy == "smote":
        steps.append(("smote", SMOTE(random_state=SEED)))
    steps.append(("clf", make_classifier(name, strategy)))
    return Pipeline(steps)


def fit_params(name, strategy, y):
    """XGBoost and MLP get class weighting through balanced per-sample weights."""
    if strategy == "class_weight" and name in ("XGBoost", "MLP"):
        if name == "MLP":  # MLPClassifier.fit accepts sample_weight from sklearn 1.7
            import inspect
            if "sample_weight" not in inspect.signature(MLPClassifier.fit).parameters:
                return {}
        return {"clf__sample_weight": compute_sample_weight("balanced", y)}
    return {}


def summarize_cv(res):
    """Mean and standard deviation of each cross-validation score in ``SCORING``."""
    return {k: {"mean": float(np.mean(res[f"test_{k}"])), "std": float(np.std(res[f"test_{k}"]))}
            for k in SCORING}


def main():
    warnings.filterwarnings("ignore", category=UserWarning)
    warnings.filterwarnings("ignore", module="sklearn")
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    MODELS_DIR.mkdir(exist_ok=True)

    df = pd.read_csv(PROCESSED_CSV)
    df.insert(0, "record_id", [f"CTG-{i + 1:04d}" for i in range(len(df))])
    X = df[FEATURES]
    y = df[TARGET].astype(int) - 1  # 0 Normal, 1 Suspect, 2 Pathological

    X_tr, X_te, y_tr, y_te, id_tr, id_te = train_test_split(
        X, y, df["record_id"], test_size=0.2, stratify=y, random_state=SEED)
    print(f"Train {len(X_tr)}  |  holdout {len(X_te)}  (stratified 80/20)")
    pd.concat([id_tr, X_tr, (y_tr + 1).rename(TARGET)], axis=1).to_csv(TRAIN_CSV, index=False)
    pd.concat([id_te, X_te, (y_te + 1).rename(TARGET)], axis=1).to_csv(HOLDOUT_CSV, index=False)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    # 1. Majority baseline -------------------------------------------------------------
    dummy = DummyClassifier(strategy="most_frequent").fit(X_tr, y_tr)
    baseline = classification_metrics(y_te, dummy.predict(X_te), dummy.predict_proba(X_te))
    print(f"Majority baseline: accuracy {baseline['accuracy']:.3f}, "
          f"Pathological recall {baseline['pathological_recall']:.3f}")

    # 2. Balancing experiments: 4 models x 3 strategies, 5-fold CV on training data -----
    experiments = []
    for name in MODEL_NAMES:
        for strategy in STRATEGIES:
            pipe = make_pipeline(name, strategy)
            res = cross_validate(pipe, X_tr, y_tr, cv=cv, scoring=SCORING, n_jobs=1,
                                 params=fit_params(name, strategy, y_tr))
            s = summarize_cv(res)
            experiments.append({"model": name, "strategy": strategy,
                                "strategy_label": STRATEGY_LABEL[strategy], "cv": s})
            print(f"  CV {name:13s} {STRATEGY_LABEL[strategy]:16s} macro-F1 "
                  f"{s['macro_f1']['mean']:.3f} ± {s['macro_f1']['std']:.3f}   "
                  f"Path. recall {s['pathological_recall']['mean']:.3f}")

    # 3. Tune each model with its best balancing strategy ------------------------------
    tuned, tuning = {}, {}
    n_iter = 4 if args.fast else 12
    for name in MODEL_NAMES:
        best = max((e for e in experiments if e["model"] == name),
                   key=lambda e: e["cv"]["macro_f1"]["mean"])
        strategy = best["strategy"]
        search = RandomizedSearchCV(make_pipeline(name, strategy), SEARCH_SPACE[name],
                                    n_iter=n_iter, scoring=SCORING, refit="macro_f1", cv=cv,
                                    random_state=SEED, n_jobs=1)
        search.fit(X_tr, y_tr, **fit_params(name, strategy, y_tr))
        i = search.best_index_
        cvr = search.cv_results_
        tuned[name] = search.best_estimator_
        params = search.best_params_
        cv_scores = {k: {"mean": float(cvr[f"mean_test_{k}"][i]), "std": float(cvr[f"std_test_{k}"][i])}
                     for k in SCORING}
        kept_default = False
        if best["cv"]["macro_f1"]["mean"] > cv_scores["macro_f1"]["mean"]:
            # The random search did not beat the default settings: keep the defaults.
            tuned[name] = make_pipeline(name, strategy).fit(X_tr, y_tr, **fit_params(name, strategy, y_tr))
            clf = tuned[name].named_steps["clf"]
            params = {k: clf.get_params()[k.replace("clf__", "")] for k in SEARCH_SPACE[name]}
            cv_scores, kept_default = best["cv"], True
        tuning[name] = {
            "strategy": strategy, "strategy_label": STRATEGY_LABEL[strategy],
            "best_params": {k.replace("clf__", ""): (list(v) if isinstance(v, tuple) else v)
                            for k, v in params.items()},
            "cv": cv_scores,
            "untuned_cv_macro_f1": best["cv"]["macro_f1"]["mean"],
            "kept_default": kept_default,
            "search_iterations": n_iter,
        }
        print(f"  Tuned {name:13s} ({STRATEGY_LABEL[strategy]}) CV macro-F1 "
              f"{tuning[name]['cv']['macro_f1']['mean']:.3f}  {tuning[name]['best_params']}")

    # 4. Model selection on training CV only: macro-F1, ties broken by Pathological recall
    best_name = max(MODEL_NAMES, key=lambda n: (round(tuning[n]["cv"]["macro_f1"]["mean"], 3),
                                                tuning[n]["cv"]["pathological_recall"]["mean"]))
    print(f"Selected by CV: {best_name}")

    # 5. Final holdout evaluation of the locked models ---------------------------------
    holdout = {}
    for name, pipe in tuned.items():
        proba = pipe.predict_proba(X_te)
        pred = proba.argmax(axis=1)
        holdout[name] = classification_metrics(y_te, pred, proba)
        print(f"  Holdout {name:13s} acc {holdout[name]['accuracy']:.3f}  macro-F1 "
              f"{holdout[name]['macro_f1']:.3f}  Path. recall {holdout[name]['pathological_recall']:.3f}")

    # Holdout view of the balancing impact for the selected model family
    balancing_holdout = {}
    for strategy in STRATEGIES:
        pipe = make_pipeline(best_name, strategy)
        pipe.set_params(**{f"clf__{k}": (tuple(v) if isinstance(v, list) else v)
                           for k, v in tuning[best_name]["best_params"].items()})
        pipe.fit(X_tr, y_tr, **fit_params(best_name, strategy, y_tr))
        proba = pipe.predict_proba(X_te)
        m = classification_metrics(y_te, proba.argmax(axis=1), proba)
        balancing_holdout[strategy] = {k: m[k] for k in
                                       ("accuracy", "macro_f1", "pathological_recall",
                                        "pathological_precision", "confusion_matrix")}

    final = tuned[best_name]
    proba = final.predict_proba(X_te)
    pred = proba.argmax(axis=1)

    # 6. Calibration check: is the probability output trustworthy? ---------------------
    calibrated = CalibratedClassifierCV(clone(final), method="isotonic", cv=5)
    calibrated.fit(X_tr, y_tr, **fit_params(best_name, tuning[best_name]["strategy"], y_tr))
    cal_proba = calibrated.predict_proba(X_te)
    cal_m = classification_metrics(y_te, cal_proba.argmax(axis=1), cal_proba)
    calibration = {
        "uncalibrated": {"brier": holdout[best_name]["brier"], "ece": holdout[best_name]["ece"],
                         "log_loss": holdout[best_name]["log_loss"],
                         "bins": reliability_bins(y_te.values, proba)},
        "isotonic": {"brier": cal_m["brier"], "ece": cal_m["ece"], "log_loss": cal_m["log_loss"],
                     "macro_f1": cal_m["macro_f1"], "bins": reliability_bins(y_te.values, cal_proba)},
    }

    # 7. Save ---------------------------------------------------------------------------
    joblib.dump(final, BEST_MODEL)
    joblib.dump(tuned, ALL_MODELS)
    stats = {c: {"min": float(X[c].min()), "max": float(X[c].max()), "median": float(X[c].median()),
                 "mean": float(X[c].mean()), "p05": float(X[c].quantile(0.05)),
                 "p95": float(X[c].quantile(0.95))} for c in FEATURES}
    out = {
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "best_model": best_name,
        "classes": CLASS_LIST,
        "features": FEATURES,
        "split": {"train": len(X_tr), "holdout": len(X_te), "total": len(df),
                  "train_class_counts": {CLASS_LIST[k]: int(v) for k, v in y_tr.value_counts().sort_index().items()},
                  "holdout_class_counts": {CLASS_LIST[k]: int(v) for k, v in y_te.value_counts().sort_index().items()}},
        "feature_stats": stats,
        "baseline": baseline,
        "experiments": experiments,
        "tuning": tuning,
        "holdout": holdout,
        "balancing_holdout": {"model": best_name, "results": balancing_holdout},
        "calibration": calibration,
        "errors": error_analysis(id_te.values, X_te.reset_index(drop=True), y_te.values, pred, proba),
        "train_seconds": round(time.time() - t0, 1),
    }
    with open(METRICS_JSON, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Saved {BEST_MODEL.name}, {ALL_MODELS.name}, {METRICS_JSON.name} "
          f"in {time.time() - t0:.0f}s")

    # Global SHAP summary for the dashboard
    from explain import global_importance
    shap_summary = global_importance(final, X_te)
    out["shap_global"] = shap_summary
    with open(METRICS_JSON, "w") as f:
        json.dump(out, f, indent=2)
    print("Added global SHAP summary to metrics.json")


if __name__ == "__main__":
    main()
