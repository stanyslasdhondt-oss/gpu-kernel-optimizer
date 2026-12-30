from fastapi import FastAPI
from pydantic import BaseModel
from typing import Literal
from predict import predict_runtime, optimize
import pandas as pd 
app = FastAPI()


class GPUConfiguration(BaseModel):
    """Validate GPU parameters based on the values observed in the dataset."""

    MWG: Literal[16, 32, 64, 128]
    NWG: Literal[16, 32, 64, 128]
    KWG: Literal[16, 32]
    MDIMC: Literal[8, 16, 32]
    NDIMC: Literal[8, 16, 32]
    MDIMA: Literal[8, 16, 32]
    NDIMB: Literal[8, 16, 32]
    KWI: Literal[2, 8]
    VWM: Literal[1, 2, 4, 8]
    VWN: Literal[1, 2, 4, 8]
    STRM: Literal[0, 1]
    STRN: Literal[0, 1]
    SA: Literal[0, 1]
    SB: Literal[0, 1]


class OptimizationRequest(BaseModel):
    """Receive a list of GPU configurations and an optional benchmark budget."""
    configurations: list[GPUConfiguration]
    budget: int | None = None


class PredictionResponse(BaseModel):
    """Return the predicted execution time in milliseconds."""

    predicted_runtime: float


class OptimizedConfiguration(GPUConfiguration):
    """Return a GPU configuration with its predicted runtime."""

    predicted_runtime: float


#endpoints
@app.post("/predict", response_model=PredictionResponse)
def predict(config: GPUConfiguration):
    """Predict the execution time of a GPU configuration."""

    df = pd.DataFrame([config.model_dump()])
    prediction = predict_runtime(df)

    return {"predicted_runtime": round(float(prediction[0]), 4)}

@app.post("/optimize", response_model=list[OptimizedConfiguration])
def optimize_configurations(request: OptimizationRequest):
    """Return the most promising GPU configurations to benchmark."""
    df = pd.DataFrame([config.model_dump() for config in request.configurations])

    res = optimize(df, budget=request.budget)
    res["predicted_runtime"] = res["predicted_runtime"].round(4)


    return res.to_dict(orient="records")