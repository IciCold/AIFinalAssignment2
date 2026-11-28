import csv
import io
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any

import openpyxl
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from api.predictor import (
    MODEL_PATH,
    NUMERIC_FEATURES,
    StressPredictorService,
    generate_sample_excel_bytes,
)
from api.schemas import (
    BatchPredictionResponse,
    FeaturesMetadataResponse,
    HealthResponse,
    PredictionResponse,
    StudentFeaturesInput,
)

predictor_service: StressPredictorService | None = None


def get_predictor() -> StressPredictorService:
    global predictor_service
    if predictor_service is None:
        predictor_service = StressPredictorService()
    return predictor_service


@asynccontextmanager
async def lifespan(_: FastAPI):
    get_predictor()
    yield


app = FastAPI(
    title="Student Early Stress Detection API",
    description="FastAPI backend phục vụ dự đoán sớm mức độ căng thẳng sinh viên (0: Thấp, 1: Trung bình, 2: Cao).",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/dashboard", include_in_schema=False)
def serve_dashboard() -> FileResponse:
    index_file = STATIC_DIR / "index.html"
    if not index_file.exists():
        raise HTTPException(status_code=404, detail="Dashboard UI not found.")
    return FileResponse(index_file)


@app.get("/", tags=["General"])
def root() -> dict[str, object]:
    return {
        "message": "Student Early Stress Detection API is running",
        "docs": "/docs",
        "endpoints": {
            "health": "GET /api/health",
            "features": "GET /api/features",
            "predict_json": "POST /api/predict",
            "predict_excel": "POST /api/predict/excel",
            "template_excel": "GET /api/template/excel",
        },
    }


@app.get("/api/health", response_model=HealthResponse, tags=["General"])
def health_check() -> HealthResponse:
    service = get_predictor()
    return HealthResponse(
        status="ok",
        model_loaded=True,
        model_file=MODEL_PATH.name,
        model_type=service.model_type,
        inference_backend=service.backend,
        classes=service.classes,
        total_numeric_features=len(NUMERIC_FEATURES),
    )


@app.get("/api/features", response_model=FeaturesMetadataResponse, tags=["Metadata"])
def list_features() -> dict[str, object]:
    service = get_predictor()
    return service.get_features_metadata()


@app.post("/api/predict", response_model=PredictionResponse, tags=["Prediction"])
@app.post("/predict", response_model=PredictionResponse, include_in_schema=False)
def predict_single(student: StudentFeaturesInput) -> dict[str, object]:
    service = get_predictor()
    payload = student.model_dump()
    return service.predict_single(payload)


def _read_tabular_upload(filename: str, content: bytes) -> tuple[list[str], list[dict[str, Any]]]:
    lower_name = filename.lower()
    if lower_name.endswith(".csv"):
        text = content.decode("utf-8-sig")
        reader = csv.DictReader(io.StringIO(text))
        if not reader.fieldnames:
            return [], []
        headers = [str(h) for h in reader.fieldnames if h is not None]
        rows = [
            row for row in reader
            if any(v is not None and str(v).strip() != "" for v in row.values())
        ]
        return headers, rows

    if lower_name.endswith(".xlsx"):
        wb = openpyxl.load_workbook(io.BytesIO(content), data_only=True)
        ws = wb.active
        all_rows = list(ws.iter_rows(values_only=True))
        if not all_rows:
            return [], []
        headers = [
            f"col_{i}" if h is None else str(h)
            for i, h in enumerate(all_rows[0])
        ]
        records: list[dict[str, Any]] = []
        for raw_row in all_rows[1:]:
            if all(v is None or str(v).strip() == "" for v in raw_row):
                continue
            row_dict = {
                headers[i]: (raw_row[i] if i < len(raw_row) else None)
                for i in range(len(headers))
            }
            records.append(row_dict)
        return headers, records

    if lower_name.endswith(".xls"):
        try:
            import pandas as pd

            df = pd.read_excel(io.BytesIO(content))
            headers = [str(c) for c in df.columns]
            records = df.to_dict(orient="records")
            return headers, records
        except Exception as exc:
            raise HTTPException(
                status_code=400,
                detail="File .xls cũ chưa được hỗ trợ trên môi trường này. Vui lòng lưu lại thành .xlsx hoặc .csv.",
            ) from exc

    raise HTTPException(
        status_code=400,
        detail="Định dạng file không hỗ trợ. Vui lòng upload file .xlsx, .xls hoặc .csv.",
    )


def _build_annotated_excel_bytes(
    headers: list[str],
    records: list[dict[str, Any]],
    results: list[dict[str, Any]],
) -> bytes:
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Predictions"

    extra_cols = [
        "predicted_class",
        "stress_label",
        "stress_label_vi",
        "confidence",
        "prob_low",
        "prob_moderate",
        "prob_high",
    ]
    ws.append(headers + extra_cols)

    for rec, res in zip(records, results):
        row_vals = [rec.get(h) for h in headers] + [
            res["predicted_class"],
            res["stress_label"],
            res["stress_label_vi"],
            res["confidence"],
            res["probabilities"].get("0", 0.0),
            res["probabilities"].get("1", 0.0),
            res["probabilities"].get("2", 0.0),
        ]
        ws.append(row_vals)

    buf = io.BytesIO()
    wb.save(buf)
    buf.seek(0)
    return buf.getvalue()


@app.post("/api/predict/excel", tags=["Prediction"])
@app.post("/predict/excel", include_in_schema=False)
async def predict_excel(
    file: Annotated[UploadFile, File(description="File Excel (.xlsx, .xls) hoặc .csv chứa danh sách sinh viên")],
    return_file: bool = Query(False, description="True để tải về file .xlsx đã gắn kết quả dự đoán"),
):
    if not file.filename:
        raise HTTPException(status_code=400, detail="Thiếu tên file upload.")

    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="File upload bị rỗng.")

    try:
        headers, records = _read_tabular_upload(file.filename, content)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Không thể đọc file bảng tính: {exc}") from exc

    if not records:
        raise HTTPException(status_code=400, detail="File không có dòng dữ liệu nào để dự đoán.")

    service = get_predictor()
    batch_result = service.predict_records(records)

    if return_file:
        out_bytes = _build_annotated_excel_bytes(headers, records, batch_result["results"])
        return StreamingResponse(
            io.BytesIO(out_bytes),
            media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            headers={"Content-Disposition": 'attachment; filename="student_stress_predictions.xlsx"'},
        )

    return BatchPredictionResponse(
        filename=file.filename,
        total_rows=batch_result["total_rows"],
        summary=batch_result["summary"],
        results=batch_result["results"],
    )


@app.get("/api/template/excel", tags=["Metadata"])
def download_excel_template() -> StreamingResponse:
    excel_bytes = generate_sample_excel_bytes()
    return StreamingResponse(
        io.BytesIO(excel_bytes),
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        headers={"Content-Disposition": 'attachment; filename="sample_students_template.xlsx"'},
    )
