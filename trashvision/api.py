"""Picture-upload API with configurable browser origins and an explicit response contract."""
import os
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("KERAS_HOME", str(ROOT / ".tools/keras"))
os.environ.setdefault("KERAS_BACKEND", "tensorflow")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "4")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "2")
from contextlib import asynccontextmanager
from typing import Literal
from urllib.parse import urlsplit
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool
from trashvision.predict import ImagePredictor, InvalidImage, MAX_IMAGE_BYTES

DEFAULT_ORIGINS = ["http://localhost:5173", "http://127.0.0.1:5173"]

class PredictionResponse(BaseModel):
    label: Literal["cardboard", "glass", "metal", "paper", "plastic", "trash"]
    score: float = Field(ge=0, le=1)
    class_scores: dict[str, float]
    model: str
    elapsed_ms: float = Field(ge=0)
    score_note: str

class HealthResponse(BaseModel):
    status: Literal["ready"]
    model: str
    classes: list[str]

def configured_origins(explicit=None):
    origins = explicit if explicit is not None else os.environ.get("TRASHVISION_ALLOWED_ORIGINS", ",".join(DEFAULT_ORIGINS)).split(",")
    result = []
    for origin in origins:
        origin = origin.strip().rstrip("/")
        if not origin:
            continue
        parsed = urlsplit(origin)
        if parsed.scheme not in ("http", "https") or not parsed.netloc or parsed.path or parsed.query or parsed.fragment:
            raise ValueError(f"Use an exact frontend origin, including scheme and port: {origin}")
        if origin not in result:
            result.append(origin)
    return result

def create_app(model_path=None, allowed_origins=None):
    @asynccontextmanager
    async def lifespan(app):
        app.state.predictor = ImagePredictor(model_path)
        yield
        del app.state.predictor

    app = FastAPI(
        title="Trash Picture Classifier", version="1.0.0", lifespan=lifespan,
        description="Upload one main item to predict one of six material categories. JPEG, PNG and WebP; up to 10 MiB and 25 megapixels. This classifier does not locate multiple objects or verify that an unfamiliar picture contains trash.")
    app.add_middleware(CORSMiddleware, allow_origins=configured_origins(allowed_origins),
                       allow_credentials=False, allow_methods=["GET", "POST"],
                       allow_headers=["Content-Type"])

    @app.get("/health", response_model=HealthResponse, operation_id="check_health")
    def health():
        predictor = app.state.predictor
        return {"status": "ready", "model": predictor.model_name, "classes": predictor.names}

    @app.post("/predict", response_model=PredictionResponse, operation_id="classify_picture",
              responses={400: {"description": "Unreadable or unsupported picture"},
                         413: {"description": "Upload exceeds 10 MiB"}})
    async def predict(file: UploadFile = File(..., description="One JPEG, PNG or WebP picture")):
        try:
            contents = await file.read(MAX_IMAGE_BYTES + 1)
        finally:
            await file.close()
        if len(contents) > MAX_IMAGE_BYTES:
            raise HTTPException(status_code=413, detail="The image exceeds the 10 MiB limit.")
        try:
            return await run_in_threadpool(app.state.predictor.predict_bytes, contents)
        except InvalidImage as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
    return app

app = create_app()
