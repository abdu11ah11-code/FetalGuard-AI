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
