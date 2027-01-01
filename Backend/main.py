from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
import uvicorn

from pipeline import MLPipeline
from schemas import (
    ModelTrainRequest,
    PredictSingleRequest,
    PreprocessRequest,
    SelectModelRequest,
)

app = FastAPI(title="ML Automate & Finetune API", version="2.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

pipeline = MLPipeline()


@app.get("/test")
def test():
    return True


@app.get("/status")
def status():
    return pipeline.get_status()


@app.post("/reset_pipeline")
def reset_pipeline():
    pipeline.reset_all()
    return {"status": 1, "message": "Pipeline reset successfully."}


# ----------------------------------------------------------------------
# Stage 1: Upload / Sample Dataset
# ----------------------------------------------------------------------
@app.post("/file_upload")
async def file_upload(file: UploadFile = File(...)):
    try:
        contents = await file.read()
        return pipeline.load_csv_bytes(contents, file.filename or "dataset.csv")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/load_sample")
def load_sample(dataset: str = Query(default="iris")):
    try:
        return pipeline.load_sample_dataset(dataset)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/fetch_data")
def fetch_data(limit: int = Query(default=200, ge=1, le=5000)):
    return pipeline.get_data(limit=limit)


# ----------------------------------------------------------------------
# Stage 2: Exploratory Data Analysis
# ----------------------------------------------------------------------
@app.get("/fetch_analysis_data")
def fetch_analysis_data():
    return pipeline.get_analysis_data()


@app.get("/analysis_summary")
def analysis_summary():
    try:
        return pipeline.get_analysis_summary()
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


# ----------------------------------------------------------------------
# Stage 3: Preprocessing
# ----------------------------------------------------------------------
@app.get("/fetch_preprocess_data")
def fetch_preprocess_data():
    return pipeline.get_preprocess_data()


@app.get("/check_null_str")
def check_null_str():
    return pipeline.get_null_str()


@app.get("/fetch_describ")
def fetch_describe():
    return pipeline.get_describe()


@app.get("/fetch_unique")
def fetch_unique():
    return pipeline.get_unique()


@app.get("/preprocess_history")
def preprocess_history():
    return pipeline.get_preprocess_history()


@app.post("/preprocess")
def preprocess(request: PreprocessRequest):
    try:
        return pipeline.apply_preprocess(request.col, request.prepros)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/reset_preprocess")
def reset_preprocess():
    try:
        return pipeline.reset_preprocess()
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


# ----------------------------------------------------------------------
# Stage 4: Model Training & Export
# ----------------------------------------------------------------------
@app.get("/fetch_column")
def fetch_column():
    return pipeline.get_columns()


@app.post("/model_build")
def model_build(request: ModelTrainRequest):
    return pipeline.model_build(
        request.problem, request.algorithem, request.splitvalue, request.target
    )


@app.get("/download_model")
def download_model():
    try:
        pkl_bytes = pipeline.get_pickle_bytes()
        filename = f"{pipeline.algorithm or 'trained'}_{pipeline.selected_variant}_model.pkl"
        return Response(
            content=pkl_bytes,
            media_type="application/octet-stream",
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


# ----------------------------------------------------------------------
# Stage 5: Hyperparameter Finetuning
# ----------------------------------------------------------------------
@app.get("/fetch_parameters")
def fetch_parameters():
    try:
        return pipeline.fetch_parameters()
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/finetune_model")
@app.post("/finetune_model")
def finetune_model():
    try:
        return pipeline.finetune_model()
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/select_model")
def select_model(request: SelectModelRequest):
    try:
        return pipeline.select_model(request.variant)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


# ----------------------------------------------------------------------
# Stage 6: Prediction
# ----------------------------------------------------------------------
@app.get("/fetch_prediction_data")
def fetch_prediction_data():
    try:
        return pipeline.get_prediction_data()
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/predict")
def predict_single(request: PredictSingleRequest):
    try:
        return pipeline.predict_single(request.features)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/predict_batch")
async def predict_batch(file: UploadFile = File(...)):
    try:
        contents = await file.read()
        return pipeline.predict_batch_csv(contents)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


if __name__ == "__main__":
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)
