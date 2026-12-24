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
