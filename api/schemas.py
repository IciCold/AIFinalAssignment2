import math
from typing import Any
from pydantic import AliasChoices, BaseModel, ConfigDict, Field, model_validator

FEATURE_SPECS: dict[str, tuple[str, float, float, float, int]] = {
    "age": ("discrete", 15.0, 80.0, 1.0, 0),
    "gender_encoded": ("discrete", 0.0, 2.0, 1.0, 0),
    "disability_flag": ("binary", 0.0, 1.0, 1.0, 0),
    "international_student": ("binary", 0.0, 1.0, 1.0, 0),
    "first_generation": ("binary", 0.0, 1.0, 1.0, 0),
    "socioeconomic_deprivation_index": ("continuous", 1.0, 10.0, 0.1, 1),
    "scholarship_holder": ("binary", 0.0, 1.0, 1.0, 0),
    "tuition_up_to_date": ("binary", 0.0, 1.0, 1.0, 0),
    "admission_grade": ("continuous", 0.0, 100.0, 0.1, 1),
    "prior_qualification_grade": ("continuous", 0.0, 100.0, 0.1, 1),
    "prior_attempts": ("discrete", 0.0, 10.0, 1.0, 0),
    "gpa_score_avg": ("continuous", 0.0, 100.0, 0.1, 1),
    "gpa_score_trend": ("continuous", -100.0, 100.0, 0.1, 1),
    "pass_rate": ("continuous", 0.0, 1.0, 0.01, 2),
    "first_assessment_score": ("continuous", 0.0, 100.0, 0.1, 1),
    "study_hours_per_week": ("continuous", 0.0, 100.0, 0.1, 1),
    "study_load": ("discrete", 0.0, 150.0, 1.0, 0),
    "attendance_rate": ("continuous", 0.0, 100.0, 0.1, 1),
    "lms_engagement_score": ("continuous", 0.0, 100.0, 0.1, 1),
    "lms_active_days_ratio": ("continuous", 0.0, 1.0, 0.01, 2),
    "engagement_trend": ("continuous", -5.0, 10.0, 0.1, 1),
    "longest_inactivity_gap_days": ("discrete", 0.0, 365.0, 1.0, 0),
    "submission_lateness_days": ("continuous", -240.0, 240.0, 0.1, 1),
    "missed_submissions_count": ("discrete", 0.0, 20.0, 1.0, 0),
    "anxiety_score": ("continuous", 0.0, 10.0, 0.1, 1),
    "depression_score": ("continuous", 0.0, 10.0, 0.1, 1),
    "burnout_score": ("continuous", 0.0, 10.0, 0.1, 1),
    "sleep_hours_per_day": ("continuous", 0.0, 24.0, 0.1, 1),
    "social_support_score": ("continuous", 0.0, 10.0, 0.1, 1),
    "academic_pressure_score": ("discrete", 0.0, 10.0, 1.0, 0),
    "extracurricular_participation": ("binary", 0.0, 1.0, 1.0, 0),
    "at_risk": ("binary", 0.0, 1.0, 1.0, 0),
    "final_score_pct": ("continuous", 0.0, 100.0, 0.1, 1),
}


class StudentFeaturesInput(BaseModel):
    """Input JSON schema for a single student prediction. All fields are optional;
    omitted fields are imputed by the trained ML pipeline's median imputer."""

    model_config = ConfigDict(extra="ignore", populate_by_name=True)

    source_dataset: str | None = Field(
        default=None,
        description="Optional source dataset identifier (dropped by preprocessor; leave null for real-world inference).",
    )

    # --- Demographics & Socioeconomic ---
    age: float | None = Field(default=None, description="Tuổi sinh viên (Age)", examples=[20])
    gender_encoded: float | None = Field(default=None, description="Giới tính đã mã hóa (0, 1, 2)", examples=[1])
    disability_flag: float | None = Field(default=None, description="Khuyết tật (0 = Không, 1 = Có)", examples=[0])
    international_student: float | None = Field(default=None, description="Sinh viên quốc tế (0/1)", examples=[0])
    first_generation: float | None = Field(default=None, description="Sinh viên thế hệ đầu trong gia đình (0/1)", examples=[0])
    socioeconomic_deprivation_index: float | None = Field(default=None, description="Chỉ số khó khăn kinh tế - xã hội (1–10)", examples=[5.0])
    scholarship_holder: float | None = Field(default=None, description="Có học bổng (0/1)", examples=[1])
    tuition_up_to_date: float | None = Field(default=None, description="Đóng học phí đúng hạn (0/1)", examples=[1])

    # --- Prior & Academic Performance ---
    admission_grade: float | None = Field(default=None, description="Điểm đầu vào (thang 0–100)", examples=[70.0])
    prior_qualification_grade: float | None = Field(default=None, description="Điểm bằng cấp trước đó (thang 0–100)", examples=[68.0])
    prior_attempts: float | None = Field(default=None, description="Số lần học lại / thử lại trước đó", examples=[0])
    gpa_score_avg: float | None = Field(default=None, description="Điểm trung bình GPA (thang 0–100)", examples=[75.0])
    gpa_score_trend: float | None = Field(default=None, description="Xu hướng thay đổi GPA", examples=[0.5])
    pass_rate: float | None = Field(default=None, description="Tỷ lệ qua môn (thang 0–1)", examples=[0.85])
    first_assessment_score: float | None = Field(default=None, description="Điểm bài đánh giá đầu tiên (thang 0–100)", examples=[75.0])
    final_score_pct: float | None = Field(default=None, description="Phần trăm điểm tổng kết (0–100)", examples=[75.0])
    at_risk: float | None = Field(default=None, description="Cờ cảnh báo nguy cơ học vụ (0/1)", examples=[0])

    # --- Study & LMS Engagement ---
    study_hours_per_week: float | None = Field(default=None, description="Số giờ tự học mỗi tuần", examples=[25.0])
    study_load: float | None = Field(default=None, description="Khối lượng học tập / số tín chỉ hoặc môn", examples=[12.0])
    attendance_rate: float | None = Field(default=None, description="Tỷ lệ chuyên cần (thang 0–100%)", examples=[85.0])
    lms_engagement_score: float | None = Field(default=None, description="Điểm tương tác trên hệ thống LMS (thang 0–100)", examples=[60.0])
    lms_active_days_ratio: float | None = Field(default=None, description="Tỷ lệ số ngày hoạt động trên LMS (thang 0–1)", examples=[0.65])
    engagement_trend: float | None = Field(default=None, description="Xu hướng tương tác LMS", examples=[0.2])
    longest_inactivity_gap_days: float | None = Field(default=None, description="Số ngày liên tiếp không hoạt động dài nhất", examples=[5.0])
    submission_lateness_days: float | None = Field(default=None, description="Số ngày nộp bài trễ (âm = nộp sớm, dương = nộp trễ)", examples=[-1.5])
    missed_submissions_count: float | None = Field(
        default=None,
        validation_alias=AliasChoices("missed_submissions_count", "missed_submission_count"),
        description="Số lượng bài tập bị bỏ lỡ",
        examples=[1],
    )

    # --- Mental Health & Lifestyle ---
    anxiety_score: float | None = Field(default=None, description="Điểm mức độ lo âu (thang 0–10)", examples=[4.0])
    depression_score: float | None = Field(default=None, description="Điểm mức độ trầm cảm (thang 0–10)", examples=[3.0])
    burnout_score: float | None = Field(default=None, description="Điểm mức độ kiệt sức (thang 0–10)", examples=[3.0])
    sleep_hours_per_day: float | None = Field(default=None, description="Số giờ ngủ trung bình mỗi ngày", examples=[7.5])
    social_support_score: float | None = Field(default=None, description="Điểm mức độ hỗ trợ xã hội (thang 0–10)", examples=[7.0])
    academic_pressure_score: float | None = Field(default=None, description="Điểm áp lực học tập (thang 0–10)", examples=[4])
    extracurricular_participation: float | None = Field(default=None, description="Tham gia ngoại khóa (0/1)", examples=[1])

    @model_validator(mode="after")
    def validate_precision_and_types(self) -> "StudentFeaturesInput":
        for field_name, (val_type, min_v, max_v, _, max_dec) in FEATURE_SPECS.items():
            val = getattr(self, field_name, None)
            if val is None:
                continue
            if not math.isfinite(val):
                raise ValueError(f"'{field_name}' phải là số hữu hạn hợp lệ.")
            if val < min_v - 1e-9 or val > max_v + 1e-9:
                raise ValueError(f"'{field_name}' phải nằm trong khoảng [{min_v:g}, {max_v:g}].")
            if val_type == "binary" and val not in (0.0, 1.0):
                raise ValueError(f"'{field_name}' là biến nhị phân, chỉ nhận giá trị 0 hoặc 1.")
            if val_type == "discrete" and abs(val - round(val)) > 1e-6:
                raise ValueError(f"'{field_name}' là giá trị rời rạc, chỉ nhận số nguyên.")
            if val_type == "continuous" and abs(val - round(val, max_dec)) > 1e-6:
                raise ValueError(
                    f"'{field_name}' chỉ chấp nhận tối đa {max_dec} chữ số sau dấu phẩy."
                )
        return self


class PredictionResponse(BaseModel):
    predicted_class: int = Field(..., description="Nhãn dự đoán: 0 (Thấp), 1 (Trung bình), 2 (Cao)")
    stress_label: str = Field(..., description="English stress level label")
    stress_label_vi: str = Field(..., description="Nhãn mức độ căng thẳng tiếng Việt")
    confidence: float = Field(..., description="Xác suất của lớp được dự đoán (0-1)")
    probabilities: dict[str, float] = Field(..., description="Xác suất theo từng mã lớp '0', '1', '2'")
    probabilities_named: dict[str, float] = Field(..., description="Xác suất theo tên lớp low/moderate/high")
    provided_features_count: int = Field(..., description="Số lượng thuộc tính người dùng đã cung cấp")
    imputed_features_count: int = Field(..., description="Số lượng thuộc tính thiếu được model tự điền median")


class BatchRowResult(BaseModel):
    row_index: int
    student_id: str | None = None
    predicted_class: int
    stress_label: str
    stress_label_vi: str
    confidence: float
    probabilities: dict[str, float]


class ClassSummaryItem(BaseModel):
    class_id: int
    label: str
    label_vi: str
    count: int
    percentage: float


class BatchPredictionResponse(BaseModel):
    filename: str
    total_rows: int
    summary: list[ClassSummaryItem]
    results: list[BatchRowResult]


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_file: str
    model_type: str
    inference_backend: str
    classes: list[int]
    total_numeric_features: int


class FeatureMeta(BaseModel):
    name: str
    group: str
    label_vi: str
    value_type: str
    min_value: float
    max_value: float
    step: float
    max_decimals: int
    median_default: float | None
    is_quick_form: bool


class FeaturesMetadataResponse(BaseModel):
    total_features: int
    quick_form_features: list[str]
    features: list[FeatureMeta]
    presets: dict[str, dict[str, Any]]
