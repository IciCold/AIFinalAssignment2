import io
import sys
from pathlib import Path

import openpyxl
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from api.main import app
from api.schemas import FEATURE_SPECS


def test_root_and_health():
    with TestClient(app) as client:
        root_res = client.get("/")
        assert root_res.status_code == 200
        assert "endpoints" in root_res.json()

        health_res = client.get("/api/health")
        assert health_res.status_code == 200
        data = health_res.json()
        assert data["status"] == "ok"
        assert data["model_loaded"] is True
        assert data["classes"] == [0, 1, 2]
        assert data["total_numeric_features"] == 33


def test_features_metadata_and_presets():
    with TestClient(app) as client:
        res = client.get("/api/features")
        assert res.status_code == 200
        data = res.json()
        assert data["total_features"] == 33
        assert len(data["features"]) == 33
        assert len(data["quick_form_features"]) == 10
        assert set(data["presets"].keys()) == {"low", "moderate", "high"}
        first_feat = data["features"][0]
        assert {"value_type", "min_value", "max_value", "step", "max_decimals"}.issubset(first_feat.keys())

        median_payload = {
            f["name"]: f["median_default"]
            for f in data["features"]
            if f["median_default"] is not None
        }
        med_res = client.post("/api/predict", json=median_payload)
        assert med_res.status_code == 200

        for level, expected_class in [("low", 0), ("moderate", 1), ("high", 2)]:
            preset_features = data["presets"][level]["features"]
            pred_res = client.post("/api/predict", json=preset_features)
            assert pred_res.status_code == 200
            pred_data = pred_res.json()
            assert abs(sum(pred_data["probabilities"].values()) - 1.0) < 1e-3
            assert 0.5 < pred_data["confidence"] < 0.99
            assert pred_data["predicted_class"] == expected_class, (
                f"Preset '{level}' predicted {pred_data['predicted_class']} instead of {expected_class} "
                f"(probs={pred_data['probabilities']})"
            )


def test_predict_partial_and_empty_json():
    with TestClient(app) as client:
        partial_res = client.post(
            "/api/predict",
            json={
                "age": 20,
                "gpa_score_avg": 65.0,
                "submission_lateness_days": -8.6,
                "missed_submission_count": 20,
                "anxiety_score": 7.5,
            },
        )
        assert partial_res.status_code == 200
        partial_data = partial_res.json()
        assert partial_data["provided_features_count"] == 5
        assert partial_data["imputed_features_count"] == 28
        assert partial_data["predicted_class"] in (0, 1, 2)

        empty_res = client.post("/api/predict", json={})
        assert empty_res.status_code == 200
        empty_data = empty_res.json()
        assert empty_data["provided_features_count"] == 0
        assert empty_data["imputed_features_count"] == 33

        ok_dec = client.post("/api/predict", json={"anxiety_score": 6.7, "pass_rate": 0.85})
        assert ok_dec.status_code == 200

        bad_dec = client.post("/api/predict", json={"anxiety_score": 6.67})
        assert bad_dec.status_code == 422

        bad_disc = client.post("/api/predict", json={"academic_pressure_score": 5.5})
        assert bad_disc.status_code == 422

        bad_missed = client.post("/api/predict", json={"missed_submissions_count": 1.5})
        assert bad_missed.status_code == 422


def test_excel_template_and_batch_predictions():
    with TestClient(app) as client:
        tpl_res = client.get("/api/template/excel")
        assert tpl_res.status_code == 200
        excel_bytes = tpl_res.content
        assert len(excel_bytes) > 0

        batch_res = client.post(
            "/api/predict/excel",
            files={
                "file": (
                    "sample_students_template.xlsx",
                    excel_bytes,
                    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                )
            },
        )
        assert batch_res.status_code == 200
        batch_data = batch_res.json()
        assert batch_data["total_rows"] == 15
        assert batch_data["results"][0]["student_id"] == "SV001"
        assert sum(item["count"] for item in batch_data["summary"]) == 15

        file_res = client.post(
            "/api/predict/excel?return_file=true",
            files={
                "file": (
                    "sample_students_template.xlsx",
                    excel_bytes,
                    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                )
            },
        )
        assert file_res.status_code == 200
        wb = openpyxl.load_workbook(io.BytesIO(file_res.content))
        ws = wb["Predictions"]
        headers = [cell.value for cell in next(ws.iter_rows(min_row=1, max_row=1))]
        assert "predicted_class" in headers
        assert "stress_label_vi" in headers


def test_csv_upload_and_invalid_upload():
    with TestClient(app) as client:
        csv_content = b"student_id,age,gpa_score_avg,anxiety_score\nSV100,20,3.5,2.0\nSV101,21,1.7,9.0\n"
        csv_res = client.post(
            "/api/predict/excel",
            files={"file": ("students.csv", csv_content, "text/csv")},
        )
        assert csv_res.status_code == 200
        assert csv_res.json()["total_rows"] == 2

        bad_res = client.post(
            "/api/predict/excel",
            files={"file": ("notes.txt", b"hello", "text/plain")},
        )
        assert bad_res.status_code == 400


def test_boundary_values_and_out_of_bounds():
    with TestClient(app) as client:
        min_payload = {k: v[1] for k, v in FEATURE_SPECS.items()}
        r_min = client.post("/api/predict", json=min_payload)
        assert r_min.status_code == 200

        max_payload = {k: v[2] for k, v in FEATURE_SPECS.items()}
        r_max = client.post("/api/predict", json=max_payload)
        assert r_max.status_code == 200

        out_of_bounds_cases = [
            {"anxiety_score": -0.1},
            {"anxiety_score": 10.1},
            {"gpa_score_avg": -1.0},
            {"gpa_score_avg": 100.1},
            {"pass_rate": -0.01},
            {"pass_rate": 1.01},
            {"gender_encoded": 3},
            {"academic_pressure_score": 11},
            {"missed_submissions_count": 21},
            {"age": 14},
            {"socioeconomic_deprivation_index": 0.5},
        ]
        for payload in out_of_bounds_cases:
            res = client.post("/api/predict", json=payload)
            assert res.status_code == 422, f"Expected 422 for {payload}, got {res.status_code}"

        edge_csv = (
            b"student_id,study_load,engagement_trend,submission_lateness_days,missed_submissions_count\n"
            b"EDGE1,-1,inf,-236,20\n"
            b"EDGE2,0,-10,187,0\n"
        )
        csv_res = client.post(
            "/api/predict/excel",
            files={"file": ("edge_cases.csv", edge_csv, "text/csv")},
        )
        assert csv_res.status_code == 200
        assert csv_res.json()["total_rows"] == 2

        dash_res = client.get("/dashboard")
        assert dash_res.status_code == 200
        assert 'name: "academic_pressure_score"' in dash_res.text
        assert "step: 1, def: 6" in dash_res.text
