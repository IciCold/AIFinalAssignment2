import io
import math
import sys
from pathlib import Path
from typing import Any

import joblib
import joblib.numpy_pickle as np_pkl
import numpy as np
import openpyxl

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

MODEL_PATH = PROJECT_ROOT / "student_stress_predictor.joblib"

NUMERIC_FEATURES: list[str] = [
    "age",
    "gender_encoded",
    "disability_flag",
    "international_student",
    "first_generation",
    "socioeconomic_deprivation_index",
    "scholarship_holder",
    "tuition_up_to_date",
    "admission_grade",
    "prior_qualification_grade",
    "prior_attempts",
    "gpa_score_avg",
    "gpa_score_trend",
    "pass_rate",
    "first_assessment_score",
    "study_hours_per_week",
    "study_load",
    "attendance_rate",
    "lms_engagement_score",
    "lms_active_days_ratio",
    "engagement_trend",
    "longest_inactivity_gap_days",
    "submission_lateness_days",
    "missed_submissions_count",
    "anxiety_score",
    "depression_score",
    "burnout_score",
    "sleep_hours_per_day",
    "social_support_score",
    "academic_pressure_score",
    "extracurricular_participation",
    "at_risk",
    "final_score_pct",
]

QUICK_FORM_FEATURES: list[str] = [
    "age",
    "gpa_score_avg",
    "attendance_rate",
    "study_hours_per_week",
    "missed_submissions_count",
    "anxiety_score",
    "depression_score",
    "burnout_score",
    "sleep_hours_per_day",
    "academic_pressure_score",
]

COLUMN_ALIASES: dict[str, str] = {
    "missed_submission_count": "missed_submissions_count",
}

STRESS_LABELS: dict[int, tuple[str, str]] = {
    0: ("Low", "Thấp"),
    1: ("Moderate", "Trung bình"),
    2: ("High", "Cao"),
}

FEATURE_METADATA: dict[str, tuple[str, str]] = {
    "age": ("Thông tin cá nhân", "Tuổi"),
    "gender_encoded": ("Thông tin cá nhân", "Giới tính (0/1/2)"),
    "disability_flag": ("Thông tin cá nhân", "Khuyết tật (0/1)"),
    "international_student": ("Thông tin cá nhân", "Sinh viên quốc tế (0/1)"),
    "first_generation": ("Thông tin cá nhân", "Thế hệ đầu (0/1)"),
    "socioeconomic_deprivation_index": ("Thông tin cá nhân", "Chỉ số khó khăn KT-XH (1–10)"),
    "scholarship_holder": ("Thông tin cá nhân", "Có học bổng (0/1)"),
    "tuition_up_to_date": ("Thông tin cá nhân", "Đóng học phí đủ (0/1)"),
    "admission_grade": ("Học tập & LMS", "Điểm đầu vào (0–100)"),
    "prior_qualification_grade": ("Học tập & LMS", "Điểm bậc học trước (0–100)"),
    "prior_attempts": ("Học tập & LMS", "Số lần học lại (0–6)"),
    "gpa_score_avg": ("Học tập & LMS", "Điểm GPA trung bình (0–100)"),
    "gpa_score_trend": ("Học tập & LMS", "Xu hướng GPA"),
    "pass_rate": ("Học tập & LMS", "Tỷ lệ qua môn (0–1)"),
    "first_assessment_score": ("Học tập & LMS", "Điểm kiểm tra đầu tiên (0–100)"),
    "study_hours_per_week": ("Học tập & LMS", "Giờ tự học / tuần (2–50)"),
    "study_load": ("Học tập & LMS", "Khối lượng môn học / tín chỉ"),
    "attendance_rate": ("Học tập & LMS", "Tỷ lệ chuyên cần (0–100%)"),
    "lms_engagement_score": ("Học tập & LMS", "Điểm tương tác LMS (0–100)"),
    "lms_active_days_ratio": ("Học tập & LMS", "Tỷ lệ ngày online LMS (0–1)"),
    "engagement_trend": ("Học tập & LMS", "Xu hướng tương tác LMS"),
    "longest_inactivity_gap_days": ("Học tập & LMS", "Số ngày vắng liên tiếp dài nhất"),
    "submission_lateness_days": ("Học tập & LMS", "Số ngày nộp trễ (âm = nộp sớm)"),
    "missed_submissions_count": ("Học tập & LMS", "Số bài tập bỏ lỡ (0–20)"),
    "anxiety_score": ("Tâm lý & Sinh hoạt", "Điểm lo âu (0–10)"),
    "depression_score": ("Tâm lý & Sinh hoạt", "Điểm trầm cảm (0–10)"),
    "burnout_score": ("Tâm lý & Sinh hoạt", "Điểm kiệt sức (0–10)"),
    "sleep_hours_per_day": ("Tâm lý & Sinh hoạt", "Giờ ngủ / ngày (4–10)"),
    "social_support_score": ("Tâm lý & Sinh hoạt", "Điểm hỗ trợ xã hội (0–10)"),
    "academic_pressure_score": ("Tâm lý & Sinh hoạt", "Điểm áp lực học tập (0–10 nguyên)"),
    "extracurricular_participation": ("Tâm lý & Sinh hoạt", "Tham gia ngoại khóa (0/1)"),
    "at_risk": ("Học tập & LMS", "Cảnh báo nguy cơ học vụ (0/1)"),
    "final_score_pct": ("Học tập & LMS", "Điểm tổng kết (0–100%)"),
}

FEATURE_SPECS: dict[str, tuple[str, float, float, float]] = {
    "age": ("discrete", 15.0, 70.0, 1.0),
    "gender_encoded": ("discrete", 0.0, 2.0, 1.0),
    "disability_flag": ("binary", 0.0, 1.0, 1.0),
    "international_student": ("binary", 0.0, 1.0, 1.0),
    "first_generation": ("binary", 0.0, 1.0, 1.0),
    "socioeconomic_deprivation_index": ("continuous", 1.0, 10.0, 0.25),
    "scholarship_holder": ("binary", 0.0, 1.0, 1.0),
    "tuition_up_to_date": ("binary", 0.0, 1.0, 1.0),
    "admission_grade": ("continuous", 2.75, 100.0, 0.01),
    "prior_qualification_grade": ("continuous", 0.0, 100.0, 0.01),
    "prior_attempts": ("discrete", 0.0, 6.0, 1.0),
    "gpa_score_avg": ("continuous", 0.0, 100.0, 0.1),
    "gpa_score_trend": ("continuous", -90.0, 99.0, 0.1),
    "pass_rate": ("continuous", 0.0, 1.0, 0.01),
    "first_assessment_score": ("continuous", 0.0, 100.0, 0.01),
    "study_hours_per_week": ("continuous", 2.0, 50.0, 0.1),
    "study_load": ("discrete", 1.0, 131.0, 1.0),
    "attendance_rate": ("continuous", 0.0, 100.0, 0.1),
    "lms_engagement_score": ("continuous", 0.0, 100.0, 0.1),
    "lms_active_days_ratio": ("continuous", 0.0, 1.0, 0.01),
    "engagement_trend": ("continuous", -5.0, 10.0, 0.01),
    "longest_inactivity_gap_days": ("discrete", 0.0, 236.0, 1.0),
    "submission_lateness_days": ("continuous", -236.0, 187.0, 0.1),
    "missed_submissions_count": ("discrete", 0.0, 20.0, 1.0),
    "anxiety_score": ("continuous", 0.0, 10.0, 0.01),
    "depression_score": ("continuous", 0.0, 10.0, 0.01),
    "burnout_score": ("continuous", 0.0, 10.0, 0.01),
    "sleep_hours_per_day": ("continuous", 4.0, 10.0, 0.1),
    "social_support_score": ("continuous", 0.0, 10.0, 0.01),
    "academic_pressure_score": ("discrete", 0.0, 10.0, 1.0),
    "extracurricular_participation": ("binary", 0.0, 1.0, 1.0),
    "at_risk": ("binary", 0.0, 1.0, 1.0),
    "final_score_pct": ("continuous", 0.0, 100.0, 0.01),
}

PRESETS: dict[str, dict[str, Any]] = {
    "low": {
        "age": 20.0,
        "gender_encoded": 1.0,
        "scholarship_holder": 1.0,
        "tuition_up_to_date": 1.0,
        "prior_attempts": 0.0,
        "gpa_score_avg": 88.0,
        "gpa_score_trend": 5.0,
        "pass_rate": 0.98,
        "first_assessment_score": 88.0,
        "study_hours_per_week": 30.0,
        "study_load": 10.0,
        "attendance_rate": 95.0,
        "lms_engagement_score": 82.0,
        "lms_active_days_ratio": 0.85,
        "engagement_trend": 1.5,
        "longest_inactivity_gap_days": 2.0,
        "submission_lateness_days": 0.0,
        "missed_submissions_count": 0.0,
        "anxiety_score": 1.5,
        "depression_score": 1.0,
        "burnout_score": 1.5,
        "sleep_hours_per_day": 8.0,
        "social_support_score": 8.5,
        "academic_pressure_score": 2.0,
        "at_risk": 0.0,
        "final_score_pct": 89.0,
    },
    "moderate": {
        "age": 21.0,
        "gender_encoded": 0.0,
        "scholarship_holder": 1.0,
        "tuition_up_to_date": 1.0,
        "prior_attempts": 0.0,
        "gpa_score_avg": 65.0,
        "gpa_score_trend": -2.0,
        "pass_rate": 0.76,
        "first_assessment_score": 65.0,
        "study_hours_per_week": 24.0,
        "study_load": 12.0,
        "attendance_rate": 72.0,
        "lms_engagement_score": 42.0,
        "lms_active_days_ratio": 0.45,
        "engagement_trend": -0.1,
        "longest_inactivity_gap_days": 12.0,
        "submission_lateness_days": 1.0,
        "missed_submissions_count": 1.0,
        "anxiety_score": 5.5,
        "depression_score": 5.0,
        "burnout_score": 5.0,
        "sleep_hours_per_day": 6.5,
        "social_support_score": 5.0,
        "academic_pressure_score": 6.0,
        "at_risk": 0.0,
        "final_score_pct": 65.0,
    },
    "high": {
        "age": 23.0,
        "gender_encoded": 1.0,
        "scholarship_holder": 0.0,
        "tuition_up_to_date": 0.0,
        "prior_attempts": 3.0,
        "gpa_score_avg": 38.0,
        "gpa_score_trend": -22.0,
        "pass_rate": 0.35,
        "first_assessment_score": 40.0,
        "study_hours_per_week": 8.0,
        "study_load": 18.0,
        "attendance_rate": 40.0,
        "lms_engagement_score": 12.0,
        "lms_active_days_ratio": 0.12,
        "engagement_trend": -3.5,
        "longest_inactivity_gap_days": 35.0,
        "submission_lateness_days": 8.0,
        "missed_submissions_count": 6.0,
        "anxiety_score": 9.2,
        "depression_score": 8.8,
        "burnout_score": 9.0,
        "sleep_hours_per_day": 4.2,
        "social_support_score": 1.5,
        "academic_pressure_score": 9.0,
        "at_risk": 1.0,
        "final_score_pct": 38.0,
    },
}


class _PlaceholderObject:
    """Placeholder class for unpickling sklearn objects in pure-NumPy fallback mode."""

    def __init__(self, *args, **kwargs) -> None:
        pass

    def __setstate__(self, state: Any) -> None:
        if isinstance(state, dict):
            self.__dict__.update(state)
        else:
            self._state = state


class _SafeNumpyUnpickler(np_pkl.NumpyUnpickler):
    """Unpickler that safely reads numpy arrays and model state even when
    Windows Application Control blocks sklearn/scipy C-extension DLLs."""

    def find_class(self, module: str, name: str) -> Any:
        if module.startswith(("numpy", "builtins", "collections", "joblib")):
            return super().find_class(module, name)
        return type(name, (_PlaceholderObject,), {"__module__": module})


def _to_float_or_nan(val: Any) -> float:
    if val is None or isinstance(val, bool):
        return float("nan") if val is None else float(int(val))
    try:
        fval = float(val)
        return float("nan") if math.isnan(fval) else fval
    except (TypeError, ValueError):
        return float("nan")


def _normalize_record(raw: dict[str, Any]) -> tuple[dict[str, Any], str | None]:
    norm_map: dict[str, Any] = {}
    for k, v in raw.items():
        if k is None:
            continue
        norm_key = str(k).strip().lower().replace(" ", "_")
        canonical = COLUMN_ALIASES.get(norm_key, norm_key)
        if canonical not in norm_map:
            norm_map[canonical] = v

    raw_sid = norm_map.get("student_id")
    if raw_sid is None or (isinstance(raw_sid, float) and math.isnan(raw_sid)) or str(raw_sid).strip() == "":
        student_id = None
    else:
        student_id = str(raw_sid).strip()

    cleaned: dict[str, Any] = {
        "source_dataset": None if norm_map.get("source_dataset") is None else str(norm_map["source_dataset"]),
    }
    for feat in NUMERIC_FEATURES:
        cleaned[feat] = _to_float_or_nan(norm_map.get(feat))
    return cleaned, student_id


class StressPredictorService:
    """Dual-engine inference wrapper: uses scikit-learn Pipeline when available
    (Docker / Linux / standard Windows), and falls back to exact NumPy tree
    evaluation when Windows Application Control blocks pandas/scipy DLLs."""

    def __init__(self, model_path: Path = MODEL_PATH) -> None:
        self.model_path = model_path
        self.pipeline = None
        self.backend = "sklearn"
        self.model_type = "HistGradientBoostingClassifier"
        self.classes: list[int] = [0, 1, 2]
        self._medians: dict[str, float | None] = {feat: None for feat in NUMERIC_FEATURES}

        try:
            import pandas as pd
            import feature_engineering  # noqa: F401

            self._pd = pd
            self.pipeline = joblib.load(model_path)
            self.classes = [int(c) for c in self.pipeline.classes_]
            clf = self.pipeline.named_steps.get("classifier")
            if clf is not None:
                self.model_type = type(clf).__name__
            self._extract_sklearn_medians()
        except ImportError:
            self._init_numpy_fallback(model_path)

    def _extract_sklearn_medians(self) -> None:
        try:
            pre = self.pipeline.named_steps["preprocessor"]
            imputer = pre.named_transformers_["num"]
            stats = imputer.statistics_
            feat_names = [c for c in pre.feature_names_in_ if c != "source_dataset"]
            for name, val in zip(feat_names, stats):
                if name in self._medians and np.isfinite(val):
                    self._medians[name] = round(float(val), 4)
        except Exception:
            pass

    def _init_numpy_fallback(self, model_path: Path) -> None:
        self.backend = "numpy_fallback"
        with open(model_path, "rb") as f:
            unpickler = _SafeNumpyUnpickler(str(model_path), f, ensure_native_byte_order=True)
            obj = unpickler.load()

        steps = dict(obj.steps)
        fe = steps["feature_engineering"]
        pre = steps["preprocessor"]
        clf = steps["classifier"]

        self._fe_constant_masks: dict[str, dict[Any, float]] = getattr(fe, "constant_masks_", {})
        self._fe_clip_max: float = float(getattr(fe, "clip_engagement_max", 10.0))
        self._fe_mask_constants: bool = bool(getattr(fe, "mask_source_constants", True))
        self._fe_drop_collinear: bool = bool(getattr(fe, "drop_collinear", False))

        self._pre_cols: list[str] = [c for c in pre.feature_names_in_ if c != "source_dataset"]
        num_imputer = [tr for nm, tr, _ in pre.transformers_ if nm == "num"][0]
        self._imputer_stats: np.ndarray = np.asarray(num_imputer.statistics_, dtype=np.float64)
        self._indicator_indices: np.ndarray = np.asarray(num_imputer.indicator_.features_, dtype=np.int64)

        for name, val in zip(self._pre_cols, self._imputer_stats):
            if name in self._medians and np.isfinite(val):
                self._medians[name] = round(float(val), 4)

        self.classes = [int(c) for c in clf.classes_]
        self._baseline_pred: np.ndarray = np.asarray(clf._baseline_prediction[0], dtype=np.float64)
        self._predictors = clf._predictors

    def _predict_probs_sklearn(self, normalized_rows: list[dict[str, Any]]) -> tuple[list[int], np.ndarray]:
        pd = self._pd
        df = pd.DataFrame(normalized_rows)
        df["source_dataset"] = pd.Series(
            [r.get("source_dataset") for r in normalized_rows],
            index=df.index,
            dtype=object,
        )
        for feat in NUMERIC_FEATURES:
            df[feat] = pd.to_numeric(df[feat], errors="coerce").astype("float64")
        df = df[["source_dataset"] + NUMERIC_FEATURES]

        preds = [int(p) for p in self.pipeline.predict(df)]
        probs = self.pipeline.predict_proba(df)
        return preds, probs

    def _transform_row_numpy(self, rec: dict[str, Any]) -> np.ndarray:
        row = {feat: rec[feat] for feat in NUMERIC_FEATURES}
        src = rec.get("source_dataset")

        if self._fe_mask_constants and src is not None:
            for col, src_map in self._fe_constant_masks.items():
                if col in row and src in src_map:
                    if row[col] == src_map[src]:
                        row[col] = float("nan")

        gpt = row["gpa_score_trend"]
        row["has_gpa_trend"] = float(not math.isnan(gpt) and gpt != 0.0)

        anx, dep, brn = row["anxiety_score"], row["depression_score"], row["burnout_score"]
        if not (math.isnan(anx) or math.isnan(dep) or math.isnan(brn)):
            row["mental_distress_avg"] = (anx + dep + brn) / 3.0
        else:
            row["mental_distress_avg"] = float("nan")

        missed, load = row["missed_submissions_count"], row["study_load"]
        if not (math.isnan(missed) or math.isnan(load)):
            row["missed_per_load"] = missed / (load + 1.0)
        else:
            row["missed_per_load"] = float("nan")

        eng = row["engagement_trend"]
        if not math.isnan(eng):
            row["engagement_trend"] = float(min(self._fe_clip_max, max(-5.0, eng)))

        raw_vec = np.array([row[c] for c in self._pre_cols], dtype=np.float64)
        miss_mask = np.isnan(raw_vec)
        imputed = np.where(miss_mask, self._imputer_stats, raw_vec)
        indicators = miss_mask[self._indicator_indices].astype(np.float64)
        return np.concatenate([imputed, indicators])

    def _predict_probs_numpy(self, normalized_rows: list[dict[str, Any]]) -> tuple[list[int], np.ndarray]:
        preds: list[int] = []
        prob_rows: list[np.ndarray] = []

        for rec in normalized_rows:
            x = self._transform_row_numpy(rec)
            scores = self._baseline_pred.copy()
            for iteration in self._predictors:
                for k, tree in enumerate(iteration):
                    nodes = tree.nodes
                    idx = 0
                    while not nodes[idx]["is_leaf"]:
                        val = x[nodes[idx]["feature_idx"]]
                        if math.isnan(val):
                            idx = int(nodes[idx]["left"] if nodes[idx]["missing_go_to_left"] else nodes[idx]["right"])
                        else:
                            idx = int(nodes[idx]["left"] if val <= nodes[idx]["num_threshold"] else nodes[idx]["right"])
                    scores[k] += float(nodes[idx]["value"])

            exp_scores = np.exp(scores - np.max(scores))
            probs = exp_scores / exp_scores.sum()
            preds.append(self.classes[int(np.argmax(probs))])
            prob_rows.append(probs)

        return preds, np.vstack(prob_rows)

    def _format_probabilities(self, probs_row: np.ndarray) -> tuple[dict[str, float], dict[str, float]]:
        prob_by_class: dict[str, float] = {}
        prob_named: dict[str, float] = {"low": 0.0, "moderate": 0.0, "high": 0.0}
        for cls_id, prob in zip(self.classes, probs_row):
            rounded = round(float(prob), 4)
            prob_by_class[str(cls_id)] = rounded
            en_label, _ = STRESS_LABELS.get(cls_id, (str(cls_id), str(cls_id)))
            prob_named[en_label.lower()] = rounded
        return prob_by_class, prob_named

    def predict_single(self, payload: dict[str, Any]) -> dict[str, Any]:
        rec, _ = _normalize_record(payload)
        provided_count = sum(1 for feat in NUMERIC_FEATURES if not math.isnan(rec[feat]))
        imputed_count = len(NUMERIC_FEATURES) - provided_count

        if self.backend == "sklearn":
            preds, probs = self._predict_probs_sklearn([rec])
        else:
            preds, probs = self._predict_probs_numpy([rec])

        pred_class = preds[0]
        probs_row = probs[0]
        prob_by_class, prob_named = self._format_probabilities(probs_row)
        en_label, vi_label = STRESS_LABELS.get(pred_class, (str(pred_class), str(pred_class)))
        confidence = round(float(prob_by_class.get(str(pred_class), max(probs_row))), 4)

        return {
            "predicted_class": pred_class,
            "stress_label": en_label,
            "stress_label_vi": vi_label,
            "confidence": confidence,
            "probabilities": prob_by_class,
            "probabilities_named": prob_named,
            "provided_features_count": provided_count,
            "imputed_features_count": imputed_count,
        }

    def predict_records(self, raw_records: list[dict[str, Any]]) -> dict[str, Any]:
        normalized_rows: list[dict[str, Any]] = []
        student_ids: list[str | None] = []
        for raw in raw_records:
            rec, sid = _normalize_record(raw)
            normalized_rows.append(rec)
            student_ids.append(sid)

        if self.backend == "sklearn":
            preds, probs = self._predict_probs_sklearn(normalized_rows)
        else:
            preds, probs = self._predict_probs_numpy(normalized_rows)

        total_rows = len(preds)
        results: list[dict[str, Any]] = []
        counts = {cls_id: 0 for cls_id in self.classes}

        for idx, (pred_class, probs_row, sid) in enumerate(zip(preds, probs, student_ids), start=1):
            counts[pred_class] = counts.get(pred_class, 0) + 1
            prob_by_class, _ = self._format_probabilities(probs_row)
            en_label, vi_label = STRESS_LABELS.get(pred_class, (str(pred_class), str(pred_class)))
            confidence = round(float(prob_by_class.get(str(pred_class), max(probs_row))), 4)
            results.append(
                {
                    "row_index": idx,
                    "student_id": sid,
                    "predicted_class": pred_class,
                    "stress_label": en_label,
                    "stress_label_vi": vi_label,
                    "confidence": confidence,
                    "probabilities": prob_by_class,
                }
            )

        summary = []
        for cls_id in sorted(self.classes):
            en_label, vi_label = STRESS_LABELS.get(cls_id, (str(cls_id), str(cls_id)))
            cnt = counts.get(cls_id, 0)
            pct = round((cnt / total_rows) * 100.0, 2) if total_rows > 0 else 0.0
            summary.append(
                {
                    "class_id": cls_id,
                    "label": en_label,
                    "label_vi": vi_label,
                    "count": cnt,
                    "percentage": pct,
                }
            )

        return {
            "total_rows": total_rows,
            "summary": summary,
            "results": results,
        }

    def get_features_metadata(self) -> dict[str, Any]:
        features = []
        for feat in NUMERIC_FEATURES:
            group, label_vi = FEATURE_METADATA.get(feat, ("Khác", feat))
            val_type, min_v, max_v, step_v = FEATURE_SPECS.get(feat, ("continuous", 0.0, 100.0, 0.1))
            features.append(
                {
                    "name": feat,
                    "group": group,
                    "label_vi": label_vi,
                    "value_type": val_type,
                    "min_value": min_v,
                    "max_value": max_v,
                    "step": step_v,
                    "median_default": self._medians.get(feat),
                    "is_quick_form": feat in QUICK_FORM_FEATURES,
                }
            )

        presets_with_preview: dict[str, dict[str, Any]] = {}
        for key, values in PRESETS.items():
            presets_with_preview[key] = {
                "features": values,
                "preview_prediction": self.predict_single(values),
            }

        return {
            "total_features": len(NUMERIC_FEATURES),
            "quick_form_features": QUICK_FORM_FEATURES,
            "features": features,
            "presets": presets_with_preview,
        }


def generate_sample_excel_bytes() -> bytes:
    """Generate a 15-row sample .xlsx workbook ready for demo and batch prediction."""
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Students"

    headers = ["student_id"] + NUMERIC_FEATURES
    ws.append(headers)

    base_sequence = ["low", "moderate", "high"] * 5
    for i, level in enumerate(base_sequence, start=1):
        preset = dict(PRESETS[level])
        preset["age"] = float(19 + (i % 5))
        if preset.get("gpa_score_avg") is not None:
            preset["gpa_score_avg"] = round(
                max(0.0, min(100.0, preset["gpa_score_avg"] + ((i % 3) - 1) * 1.5)), 2
            )
        if preset.get("sleep_hours_per_day") is not None:
            preset["sleep_hours_per_day"] = round(
                max(3.5, min(9.5, preset["sleep_hours_per_day"] + ((i % 2) - 0.5) * 0.4)), 1
            )
        row_values = [f"SV{i:03d}"] + [preset.get(feat) for feat in NUMERIC_FEATURES]
        ws.append(row_values)

    buf = io.BytesIO()
    wb.save(buf)
    buf.seek(0)
    return buf.getvalue()
