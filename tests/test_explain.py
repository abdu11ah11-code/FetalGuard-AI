"""SHAP explanations: one record, the cache of explainers and the global summary."""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import explain
from config import FEATURES


def _forest(seed):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(60, len(FEATURES))), columns=FEATURES)
    y = np.arange(60) % 3
    pipe = Pipeline([("scaler", StandardScaler()), ("clf", RandomForestClassifier(5, random_state=seed))])
    return pipe.fit(X, y), X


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
