from fastapi import APIRouter
from fastapi import UploadFile
from fastapi import File
import tempfile

from src.pipeline.prediction_pipeline import (
    PredictionPipeline
)

from src.api.schemas import (
    PredictionResponse
)

router = APIRouter()

predictor = PredictionPipeline()


@router.post(
    "/predict",
    response_model=PredictionResponse
)
async def predict(
    file: UploadFile = File(...)
):

    with tempfile.NamedTemporaryFile(
        delete=False,
        suffix=".png"
    ) as temp_file:

        content = await file.read()

        temp_file.write(content)

        result = predictor.predict(
            temp_file.name
        )


    return PredictionResponse(
        prediction=result["prediction"],
        confidence=result["confidence"]
    )