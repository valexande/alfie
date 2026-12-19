"""Plain-language ``summary`` string in every JSON report."""
import io
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.compose import ColumnTransformer
from sklearn.datasets import load_diabetes
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from api.app import app
from bias_reporting.service import BiasReportService
from xai_core.data_interpretability_service import DataInterpretabilityService
from xai_core.explainer_factory import ExplainerFactory
from xai_core.report_builder import ReportBuilder, build_report_data
from xai_core.summary import summarize_model


def _drowsiness(matrix, labels=("alert", "drowsy"), **metrics):
    """Summary for a classifier with the given confusion matrix (rows = actual)."""
    matrix = np.array(matrix)
    explainer = SimpleNamespace(
        X=pd.DataFrame(columns=["eye_ratio", "mouth_ratio"]), config={"label": "state"})
    metrics = {"problem_type": "classification", "n_samples": int(matrix.sum()),
               "accuracy": np.trace(matrix) / matrix.sum(), **metrics}
    charts = {
        "confusion_matrix": {"labels": list(labels), "matrix": matrix.tolist()},
        "shap_summary": {"features": [{"feature": "eye_ratio", "mean_abs_shap": 0.4}]},
    }
    return summarize_model(explainer, metrics, None, charts)


def test_classification_summary_covers_the_requested_points():
    assert _drowsiness([[70, 30], [10, 90]]) == (
        "The trained model performs classification of state between the classes alert and drowsy, "
        "evaluating 2 input features (eye_ratio and mouth_ratio) on 200 samples. "
        "The feature that contributes most to the result is eye_ratio (from SHAP). "
        "The model has 80.0% accuracy on the supplied evaluation data. "
        "The class it misses most often is alert: 30.0% of its 100 samples went to another class. "
        "Overall that is a good performance (average per-class recall 80.0%; "
        "always predicting the most common class would reach 50.0% accuracy)."
    )


def test_high_accuracy_from_class_imbalance_is_not_called_good():
    text = _drowsiness([[95, 0], [5, 0]])
    assert "95.0% accuracy" in text
    assert "misses most often is drowsy: 100.0%" in text
    assert "a weak performance" in text and "good" not in text


def test_no_verdict_when_only_one_class_was_evaluated():
    text = _drowsiness([[40, 0], [0, 0]])
    assert "no samples of drowsy" in text
    assert "Overall" not in text


def test_small_sample_is_flagged():
    assert "Very few samples" in _drowsiness([[5, 0], [0, 5]])


def test_vision_summary_does_not_report_class_accuracy_as_a_feature():
    explainer = SimpleNamespace(X=pd.DataFrame({"image_path": ["a"]}), config={})
    metrics = {"model_type": "pytorch_vision", "problem_type": "classification", "n_samples": 100,
               "accuracy": 0.9, "class_names": ["cat", "dog"], "confusion_matrix": [[50, 0], [10, 40]]}
    importance = pd.DataFrame({"feature": ["cat", "dog"], "importance": [1.0, 0.8]})
    text = summarize_model(explainer, metrics, importance, {})
    assert "evaluating 100 images" in text
    assert "contributes most" not in text and "image_path" not in text
    assert "misses most often is dog: 20.0%" in text


def test_forecasting_summary_does_not_claim_accuracy():
    explainer = SimpleNamespace(X=pd.DataFrame(columns=["sales"]), config={})
    metrics = {"problem_type": "forecasting", "n_samples": 50, "forecast_horizon": 7,
               "forecast_mean": 10.0, "forecast_min": 8.0, "forecast_max": 12.0}
    text = summarize_model(explainer, metrics, None, {})
    assert "performs forecasting" in text and "7 forecast values" in text
    assert "Forecast accuracy was not measured" in text


def test_summary_without_metrics_still_reads():
    explainer = SimpleNamespace(X=pd.DataFrame(columns=["a"]), config={})
    text = summarize_model(explainer, {"problem_type": "regression", "n_samples": 50}, None, {})
    assert "Performance metrics were not available" in text


def test_regression_report_summary():
    X, y = load_diabetes(return_X_y=True, as_frame=True)
    model = RandomForestRegressor(n_estimators=20, random_state=0).fit(X, y)
    data = ReportBuilder(ExplainerFactory.create(model, X, y, max_samples=50)).build_json()
    assert "performs regression" in data["summary"]
    assert data["charts"]["shap_summary"]["features"][0]["feature"] in data["summary"]
    assert f"{data['metrics']['r2']:.1%} of the variation" in data["summary"]


def test_text_report_summary_names_a_term():
    X = pd.DataFrame({"text": ["urgent risk", "urgent risk found", "routine payment", "routine payment ok"]})
    y = pd.Series([1, 1, 0, 0])
    model = Pipeline([("prep", ColumnTransformer([("tfidf", TfidfVectorizer(), "text")])),
                      ("clf", LogisticRegression())]).fit(X, y)
    data = ReportBuilder(ExplainerFactory.create(model, X, y)).build_json()
    assert f"The term that contributes most to the result is {data['feature_importance'][0]['feature']}" in data["summary"]


def test_legacy_service_fallback_has_summary():
    from xai_core.explainer_service import ExplainerService
    from xai_core.model_loader import ModelInfo

    X, y = load_diabetes(return_X_y=True, as_frame=True)
    model = RandomForestRegressor(n_estimators=5, random_state=0).fit(X, y)
    info = ModelInfo(model=model, model_type="sklearn", problem_type="regression", is_autogluon=False)
    data = build_report_data(ExplainerService(model_info=info, X=X, y=y, label="progression"),
                             DataInterpretabilityService(X))
    assert "performs regression of progression" in data["summary"]


def test_analyze_data_json_summary():
    frame = pd.DataFrame({"a": range(50), "b": [2 * i for i in range(50)],
                          "c": ["x", None, "y", "x", "y"] * 10})
    response = TestClient(app).post(
        "/analyze-data/json",
        files={"csv_file": ("d.csv", io.BytesIO(frame.to_csv(index=False).encode()), "text/csv")})
    assert response.status_code == 200
    assert response.json()["summary"] == (
        "The dataset has 50 rows and 3 columns (2 numeric and 1 categorical). "
        "Only c has missing values (20.0% of its rows). "
        "The strongest correlation is between a and b (1.00)."
    )


def test_analyze_data_json_handles_constant_column():
    csv = pd.DataFrame({"a": range(10), "constant": [1] * 10}).to_csv(index=False).encode()
    response = TestClient(app).post(
        "/analyze-data/json", files={"csv_file": ("d.csv", io.BytesIO(csv), "text/csv")})
    assert response.status_code == 200  # its correlations are NaN, which JSON cannot hold
    assert response.json()["correlation_matrix"]["a"]["constant"] is None
    assert "No two numeric columns are strongly correlated" in response.json()["summary"]


def _bias(frame, **options):
    return BiasReportService(data=frame, sensitive_attributes=["gender"], target_column="label",
                             prediction_column="prediction", minimum_group_size=1,
                             bootstrap_iterations=0, **options).build()


def test_bias_summary_is_text_and_settings_move_to_overview():
    report = _bias(pd.DataFrame({
        "gender": ["A"] * 4 + ["B"] * 4,
        "label": ["yes", "yes", "no", "no"] * 2,
        "prediction": ["yes", "yes", "no", "no", "yes", "no", "no", "no"],
    }), positive_label="yes")
    assert report["overview"]["rows"] == 8
    assert "50.0% for gender=A against 25.0% for gender=B" in report["summary"]
    assert "recognised 100.0% of the time for gender=A but 50.0% for gender=B" in report["summary"]
    assert "human review is recommended" in report["summary"]


@pytest.mark.parametrize("task,labels,predictions,expected", [
    ("regression", [1, 2, 3, 4], [1, 2, 4, 5], "largest for gender=B (1) and smallest for gender=A (0)"),
    ("multiclass_classification", list("abca"), list("abcb"), "100.0% for gender=A against 50.0% for gender=B"),
])
def test_bias_summary_for_other_tasks(task, labels, predictions, expected):
    frame = pd.DataFrame({"gender": list("AABB"), "label": labels, "prediction": predictions})
    assert expected in _bias(frame, task_type=task)["summary"]


def test_bias_summary_when_no_gap_can_be_measured():
    frame = pd.DataFrame({"gender": list("AAAA"), "label": [1, 0, 1, 0], "prediction": [1, 0, 1, 0]})
    assert "No group gaps could be measured" in _bias(frame)["summary"]
