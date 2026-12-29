"""API edge cases: unknown records, empty filters and the held-out sample endpoints."""


def test_random_sample_of_an_empty_class_is_not_found(client):
    r = client.get("/api/samples/random", params={"cls": "Unknown"})
    assert r.status_code == 404
    assert "Unknown" in r.json()["detail"]


def test_unknown_assessment_is_404_for_read_delete_and_report(client):
    missing = 10**9
    for method, path in [("get", f"/api/assessments/{missing}"), ("delete", f"/api/assessments/{missing}"),
                         ("get", f"/api/reports/{missing}")]:
        r = getattr(client, method)(path)
        assert r.status_code == 404, path
        assert r.json()["detail"] == f"Assessment {missing} not found."


def test_csv_export_with_no_matches_is_just_the_header(client):
    r = client.get("/api/assessments/export.csv", params={"batch_id": "no-such-batch"})
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/csv")
    assert "fetalguard_assessments.csv" in r.headers["content-disposition"]
    lines = r.text.strip().splitlines()
    assert len(lines) == 1 and lines[0].startswith("record_id,created_at,source,batch_id,predicted_class")


def test_history_page_size_is_bounded(client):
    assert client.get("/api/assessments", params={"limit": 0}).status_code == 422
    assert client.get("/api/assessments", params={"limit": 501}).status_code == 422
    assert client.get("/api/assessments", params={"offset": -1}).status_code == 422


def test_samples_filter_by_class_and_honour_the_limit(client):
    page = client.get("/api/samples", params={"cls": "Pathological", "limit": 3}).json()
    assert len(page["items"]) == 3 and page["total"] >= 3
    assert {item["label"] for item in page["items"]} == {"Pathological"}
    assert set(page["items"][0]) == {"record_id", "label", "LB", "ASTV", "ALTV", "AC", "DP"}


def test_sample_by_id_round_trips_and_unknown_ids_are_404(client):
    record_id = client.get("/api/samples", params={"limit": 1}).json()["items"][0]["record_id"]
    sample = client.get(f"/api/samples/{record_id}").json()
    assert sample["record_id"] == record_id
    assert sample["reference_label"] in {"Normal", "Suspect", "Pathological"}
    assert client.get("/api/samples/no-such-record").status_code == 404


def test_random_sample_respects_the_class(client):
    sample = client.get("/api/samples/random", params={"cls": "Suspect"}).json()
    assert sample["reference_label"] == "Suspect"


def test_batch_rows_with_a_blank_record_id_get_a_generated_one(client):
    import io

    import pandas as pd

    from config import HOLDOUT_CSV

    frame = pd.read_csv(HOLDOUT_CSV).head(3)
    frame.loc[1, "record_id"] = None
    csv = frame.to_csv(index=False).encode()
    d = client.post("/api/predict/batch", params={"save": "false"},
                    files={"file": ("b.csv", io.BytesIO(csv), "text/csv")}).json()
    ids = [row["record_id"] for row in d["rows"]]
    assert ids[0] == frame.loc[0, "record_id"] and ids[2] == frame.loc[2, "record_id"]
    assert ids[1] == f"{d['batch_id']}-0002"



def test_batch_record_ids_are_kept_as_written(client):
    import io

    import pandas as pd

    from config import HOLDOUT_CSV

    frame = pd.read_csv(HOLDOUT_CSV).head(4)
    frame["record_id"] = ["101", "", "007", "103"]
    csv = frame.to_csv(index=False).encode()
    d = client.post("/api/predict/batch", params={"save": "false"},
                    files={"file": ("b.csv", io.BytesIO(csv), "text/csv")}).json()
    # Numbers stay as typed: no "101.0" because of the blank cell, no lost leading zeros.
    assert [row["record_id"] for row in d["rows"]] == ["101", f"{d['batch_id']}-0002", "007", "103"]


def test_dataset_histogram_bins_are_bounded(client):
    assert client.get("/api/analytics/dataset", params={"bins": 7}).status_code == 422
    assert client.get("/api/analytics/dataset", params={"bins": 61}).status_code == 422


def test_dataset_histograms_count_every_record_once(client):
    d = client.get("/api/analytics/dataset", params={"bins": 10}).json()
    counts = d["class_counts"]
    assert set(counts) == {"Normal", "Suspect", "Pathological"}
    for key, feature in d["features"].items():
        hist = feature["histogram"]
        for cls, n in counts.items():
            assert sum(b[cls] for b in hist) == n, (key, cls)
        if not feature["discrete"]:
            assert len(hist) == 10, key
        assert -1 <= feature["corr_with_label"] <= 1
    assert 0 < len(d["scatter"]) <= 700


def test_models_listing_leaves_out_the_shap_summary_and_feature_stats(client):
    d = client.get("/api/models").json()
    assert "shap_global" not in d and "feature_stats" not in d
    assert d["best_model"] in d["holdout"]


def test_meta_describes_every_feature(client):
    d = client.get("/api/meta").json()
    assert d["classes"] == ["Normal", "Suspect", "Pathological"]
    assert len(d["features"]) == 21
    assert {"key", "name", "unit", "group"} <= set(d["features"][0])


def test_overview_counts_agree_with_the_history(client):
    total = client.get("/api/assessments", params={"limit": 1}).json()["total"]
    a = client.get("/api/overview").json()["assessments"]
    assert a["total"] == total
    assert sum(a["by_class"].values()) == total and sum(a["by_priority"].values()) == total
    assert a["flagged"] == a["by_class"]["Suspect"] + a["by_class"]["Pathological"]
    assert a["reference_agreement"] is None or 0 <= a["reference_agreement"] <= 1


def _saved(client, **kw):
    import pandas as pd

    from config import FEATURES, HOLDOUT_CSV

    row = pd.read_csv(HOLDOUT_CSV).iloc[0]
    body = {"features": {f: float(row[f]) for f in FEATURES}, **kw}
    r = client.post("/api/predict", json=body)
    assert r.status_code == 200, r.text
    return r.json()


def test_report_escapes_the_record_id_and_names_the_model(client):
    d = _saved(client, record_id="<script>x</script>", reference_label="Normal")
    page = client.get(f"/api/reports/{d['id']}").text
    assert "<script>x</script>" not in page and "&lt;script&gt;x&lt;/script&gt;" in page
    assert f"{d['model_name']} (selected)" in page and "Educational use only." in page
    assert "Expert reference label: <b>Normal</b>" in page


def test_a_deleted_assessment_is_gone_from_the_history(client):
    d = _saved(client, record_id="to-delete", notes="remove me")
    assert client.get("/api/assessments", params={"q": "to-delete"}).json()["total"] == 1
    assert client.delete(f"/api/assessments/{d['id']}").status_code == 204
    assert client.get(f"/api/assessments/{d['id']}").status_code == 404
    assert client.get("/api/assessments", params={"q": "to-delete"}).json()["total"] == 0


def test_csv_export_rows_carry_the_probabilities_and_features(client):
    d = _saved(client, record_id="export-me")
    r = client.get("/api/assessments/export.csv", params={"q": "export-me"})
    header, row = (line.split(",") for line in r.text.strip().splitlines())
    values = dict(zip(header, row, strict=True))
    assert values["record_id"] == "export-me" and values["predicted_class"] == d["predicted_class"]
    assert float(values["p_normal"]) == round(d["probabilities"]["Normal"], 4)
    assert float(values["LB"]) == d["features"]["LB"] and values["agrees_with_reference"] == ""



def test_reference_labels_are_read_from_codes_or_names():
    from backend.routes.predictions import _label

    for given, expected in [(1, "Normal"), ("2", "Suspect"), (3.0, "Pathological"), ("2.0", "Suspect"),
                            (" normal ", "Normal"), ("PATHOLOGICAL", "Pathological"), ("Suspect", "Suspect")]:
        assert _label(given) == expected, given
    for blank in (None, float("nan"), "", "4", "unknown", 0):
        assert _label(blank) is None, blank
