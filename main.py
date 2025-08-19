from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from typing import List, Optional
import joblib, numpy as np
import pathlib
from fastapi import Form
from fastapi.staticfiles import StaticFiles



app = FastAPI(title="Iris Classification API")
app.mount("/static", StaticFiles(directory="static"), name="static")

artifacts = joblib.load("best_model.pkl")
model = artifacts["model"]
FEATURES = artifacts["feature_names"]
TARGET_NAMES = artifacts["target_names"]
METRICS = artifacts["metrics"]

class PredictionInput(BaseModel):
    sepal_length: float
    sepal_width: float
    petal_length: float
    petal_width: float

class BatchInput(BaseModel):
    items: List[PredictionInput]

class PredictionOutput(BaseModel):
    prediction: str
    confidence: Optional[float] = None
    probabilities: Optional[List[float]] = None

@app.get("/")
def health_check():
    return {"status": "running", "message": "Iris Classification API is live"}

@app.get("/model-info")
def model_info():
    return {
        "model_type": str(type(model).__name__),
        "problem_type": "classification",
        "features": FEATURES,
        "classes": TARGET_NAMES,
        "metrics": METRICS
    }

@app.post("/predict", response_model=PredictionOutput)
def predict(input_data: PredictionInput):
    try:
        X = np.array([[input_data.sepal_length, input_data.sepal_width, input_data.petal_length, input_data.petal_width]])
        pred_idx = int(model.predict(X)[0])
        if hasattr(model, "predict_proba"):
            probs = model.predict_proba(X)[0].tolist()
            confidence = max(probs)
        else:
            probs, confidence = None, None
        return PredictionOutput(prediction=TARGET_NAMES[pred_idx], confidence=confidence, probabilities=probs)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.post("/predict-batch", response_model=List[PredictionOutput])
def predict_batch(batch: BatchInput):
    outputs = []
    for item in batch.items:
        X = np.array([[item.sepal_length, item.sepal_width, item.petal_length, item.petal_width]])
        pred_idx = int(model.predict(X)[0])
        if hasattr(model, "predict_proba"):
            probs = model.predict_proba(X)[0].tolist()
            confidence = max(probs)
        else:
            probs, confidence = None, None
        outputs.append(PredictionOutput(prediction=TARGET_NAMES[pred_idx], confidence=confidence, probabilities=probs))
    return outputs

@app.get("/form", response_class=HTMLResponse)
async def form_page(request: Request):
    html = """
    <html>
    <head>
        <title>Iris Prediction Form</title>
        <link rel="stylesheet" type="text/css" href="/static/style.css">
    </head>
    <body>
        <div class="container">
            <h2>🌸 Iris Prediction Form 🌸</h2>
            <form action='/predict' method='post'>
                <label>Sepal Length:</label>
                <input type='text' name='sepal_length'>

                <label>Sepal Width:</label>
                <input type='text' name='sepal_width'>

                <label>Petal Length:</label>
                <input type='text' name='petal_length'>

                <label>Petal Width:</label>
                <input type='text' name='petal_width'>

                <input type='submit' value='Predict'>
            </form>
        </div>
    </body>
    </html>
    """
    return HTMLResponse(content=html)
