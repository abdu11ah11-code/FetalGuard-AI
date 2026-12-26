"""SHAP explanations: one record, the cache of explainers and the global summary."""

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import explain
from config import CLASS_LIST, FEATURES, HOLDOUT_CSV
from predict import load_model


def _forest(seed):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(60, len(FEATURES))), columns=FEATURES)
    y = np.arange(60) % 3
    pipe = Pipeline([("scaler", StandardScaler()), ("clf", RandomForestClassifier(5, random_state=seed))])
    return pipe.fit(X, y), X


@pytest.fixture(scope="module")
def holdout():
    return pd.read_csv(HOLDOUT_CSV)


def test_an_explainer_is_reused_for_the_same_pipeline():
    explain._cache.clear()
    pipe, _ = _forest(0)
    assert explain._explainer(pipe) is explain._explainer(pipe)


def test_a_new_pipeline_never_gets_an_old_ones_explainer(monkeypatch):
    # id() is only unique among living objects, so a new pipeline can get a freed one's id.
    explain._cache.clear()
    monkeypatch.setattr(explain, "id", lambda obj: 1, raising=False)
    monkeypatch.setattr(explain.shap, "TreeExplainer", lambda clf: clf)  # remember which model
    first, _ = _forest(0)
    second, _ = _forest(1)
    assert explain._explainer(first)[1] is first.named_steps["clf"]
    assert explain._explainer(second)[1] is second.named_steps["clf"]


def test_non_tree_models_need_a_background_sample():
    explain._cache.clear()
    pipe = Pipeline([("scaler", StandardScaler()), ("clf", object())])
    with pytest.raises(ValueError, match="background sample"):
        explain._explainer(pipe)


def test_one_record_is_explained_for_its_predicted_class(holdout):
    row = holdout[FEATURES].iloc[[0]]
    pipe = load_model()
    out = explain.explain_one(pipe, row, background=holdout)
    assert out["explained_class"] == CLASS_LIST[int(np.argmax(pipe.predict_proba(row)[0]))]
    impacts = [abs(c["impact"]) for c in out["contributions"]]
    assert len(impacts) == len(FEATURES) and impacts == sorted(impacts, reverse=True)
    assert set(out["contributions"][0]["shap"]) == set(CLASS_LIST)
    top = explain.explain_one(pipe, row, background=holdout, top=3)
    assert [c["feature"] for c in top["contributions"]] == [c["feature"] for c in out["contributions"][:3]]


def test_global_importance_ranks_features_and_samples_points():
    pipe, X = _forest(0)
    explain._cache.clear()
    out = explain.global_importance(pipe, X, max_rows=40)
    assert out["n"] == 40 and len(out["features"]) == len(FEATURES)
    overall = [r["overall"] for r in out["features"]]
    assert overall == sorted(overall, reverse=True)
    assert {p["feature"] for p in out["pathological_points"]} == {r["feature"] for r in out["features"][:8]}
    assert all(0 <= p["norm_value"] <= 1 for p in out["pathological_points"])
