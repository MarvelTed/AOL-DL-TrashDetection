"""Local picture-upload API. Run scripts/serve_images.py, then open /docs."""
import os
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("KERAS_HOME", str(ROOT / ".tools/keras"))
os.environ.setdefault("KERAS_BACKEND", "tensorflow")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "4")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "2")
from contextlib import asynccontextmanager
from fastapi import FastAPI, File, HTTPException, UploadFile
from starlette.concurrency import run_in_threadpool
from trashvision.predict import ImagePredictor, InvalidImage, MAX_IMAGE_BYTES

def create_app(model_path=None):
    @asynccontextmanager
    async def lifespan(app):
        app.state.predictor = ImagePredictor(model_path)
        yield
        del app.state.predictor

    app = FastAPI(
        title="Trash Picture Classifier", lifespan=lifespan,
        description="Upload a picture containing one main item to predict one of six material categories. JPEG, PNG and WebP; up to 10 MiB and 25 megapixels. This classifier does not locate multiple objects or verify that an unfamiliar image contains trash.")

    @app.get("/health")
    def health():
        predictor = app.state.predictor
        return {"status": "ready", "model": predictor.model_name, "classes": predictor.names}

    @app.post("/predict")
    async def predict(file: UploadFile = File(...)):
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
