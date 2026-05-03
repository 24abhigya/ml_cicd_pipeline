"""Tests for the Classifier wrapper and request validation."""

from __future__ import annotations

import pytest

from app.model import CLASS_NAMES, FEATURE_NAMES, Classifier, ModelNotLoadedError
from app.schemas import ValidationError, parse_predict_payload


def test_classifier_predict_returns_expected_shape(trained_model_path, sample_features):
    clf = Classifier(model_path=trained_model_path)
    clf.load()
    result = clf.predict(sample_features)

    assert set(result.keys()) == {"label", "label_index", "confidence", "probabilities"}
    assert result["label"] in CLASS_NAMES
    assert 0.0 <= result["confidence"] <= 1.0
    assert pytest.approx(sum(result["probabilities"].values()), abs=1e-6) == 1.0


def test_predict_without_load_raises(tmp_path):
    clf = Classifier(model_path=tmp_path / "missing.joblib")
    with pytest.raises(ModelNotLoadedError):
        clf.predict([0.0] * len(FEATURE_NAMES))


def test_load_is_idempotent(trained_model_path):
    clf = Classifier(model_path=trained_model_path)
    clf.load()
    pipeline_id = id(clf._pipeline)
    clf.load()
    assert id(clf._pipeline) == pipeline_id


def test_parse_payload_accepts_list(sample_features):
    parsed = parse_predict_payload({"features": sample_features})
    assert parsed == sample_features


def test_parse_payload_accepts_dict(sample_features):
    keyed = dict(zip(FEATURE_NAMES, sample_features, strict=True))
    parsed = parse_predict_payload({"features": keyed})
    assert parsed == sample_features


@pytest.mark.parametrize(
    "payload, fragment",
    [
        (None, "JSON object"),
        ({}, "Missing required field"),
        ({"features": "oops"}, "must be a list or an object"),
        ({"features": [1.0, 2.0]}, "Expected"),
        ({"features": ["not-a-number"] * len(FEATURE_NAMES)}, "numeric"),
    ],
)
def test_parse_payload_rejects_bad_input(payload, fragment):
    with pytest.raises(ValidationError) as exc:
        parse_predict_payload(payload)
    assert fragment.lower() in str(exc.value).lower()


def test_parse_payload_dict_missing_feature(sample_features):
    keyed = dict(zip(FEATURE_NAMES, sample_features, strict=True))
    keyed.pop("mean_radius")
    with pytest.raises(ValidationError, match="mean_radius"):
        parse_predict_payload({"features": keyed})
