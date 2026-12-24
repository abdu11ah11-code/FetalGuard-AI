"""API edge cases: unknown records, empty filters and the held-out sample endpoints."""


def test_random_sample_of_an_empty_class_is_not_found(client):
    r = client.get("/api/samples/random", params={"cls": "Unknown"})
    assert r.status_code == 404
    assert "Unknown" in r.json()["detail"]
