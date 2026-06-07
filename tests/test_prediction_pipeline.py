from src.pipeline.prediction_pipeline import PredictionPipeline
from pathlib import Path

img_path = Path("data/raw/test/angry/im0.png")

if not img_path.exists():
    raise FileNotFoundError("File not found")

pred = PredictionPipeline()

result = pred.predict(img_path)

print(result)