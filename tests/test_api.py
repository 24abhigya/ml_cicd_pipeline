"""End-to-end tests against the Flask app via its test client."""

from __future__ import annotations

from app.model import CLASS_NAMES, FEATURE_NAMES


def test_index_lists_endpoints(client):
    resp = client.get("/")
    assert resp.status_code == 200
    body = resp.get_json()
    assert body["service"] == "ml-cicd-pipeline"
    assert "/predict" in body["endpoints"]


def test_health_ok(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.get_json() == {"status": "ok"}


def test_ready_with_model_loaded(client):
    resp = client.get("/ready")
    assert resp.status_code == 200
    assert resp.get_json()["model_loaded"] is True


def test_metadata_exposes_features_and_classes(client):
    resp = client.get("/metadata")
    assert resp.status_code == 200
    body = resp.get_json()
    assert body["features"] == list(FEATURE_NAMES)
    assert body["classes"] == list(CLASS_NAMES)
    assert body["model_loaded"] is True


def test_predict_with_list_payload(client, sample_features):
    resp = client.post("/predict", json={"features": sample_features})
    assert resp.status_code == 200
    body = resp.get_json()
    assert body["label"] in CLASS_NAMES
    assert 0.0 <= body["confidence"] <= 1.0


def test_predict_with_dict_payload(client, sample_features):
    keyed = dict(zip(FEATURE_NAMES, sample_features, strict=True))
    resp = client.post("/predict", json={"features": keyed})
    assert resp.status_code == 200
    assert resp.get_json()["label"] in CLASS_NAMES


def test_predict_rejects_missing_body(client):
    resp = client.post("/predict")
    assert resp.status_code == 400
    assert "error" in resp.get_json()


def test_predict_rejects_wrong_feature_count(client):
    resp = client.post("/predict", json={"features": [1.0, 2.0, 3.0]})
    assert resp.status_code == 400
    assert "Expected" in resp.get_json()["error"]


def test_predict_rejects_non_numeric(client):
    bad = ["x"] * len(FEATURE_NAMES)
    resp = client.post("/predict", json={"features": bad})
    assert resp.status_code == 400
