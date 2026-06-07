from pydantic import BaseModel

class PredictionRequest(BaseModel):
    image_path: str

class PredictionResponse(BaseModel):
    prediction: str
    confidence: float
