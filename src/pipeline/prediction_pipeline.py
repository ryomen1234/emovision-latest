from PIL import Image
import torch

from src.model.model_factory import get_model
from src.transform.transform import get_transform

from config.labels import IDX_TO_CLASS
from utils.load_config import load_config


class PredictionPipeline:

    def __init__(self):

        config = load_config()

        model_dir = config.data_paths.model_path
        model_path = model_dir / "best_model.pth"
        
        self.transform = get_transform()
        self.model = get_model()

        checkpoint = torch.load(
            model_path,
            map_location="cpu"
        )

        self.model.load_state_dict(checkpoint)

        self.model.eval()

    def predict(self, image):

        if not isinstance(image, Image.Image):
            image = Image.open(image).convert("RGB")

        image = self.transform(image)

        image = image.unsqueeze(0)

        with torch.no_grad():

            logits = self.model(image)

            probabilities = torch.softmax(
                logits,
                dim=1
            )

            confidence, pred_idx = torch.max(
                probabilities,
                dim=1
            )

        return {
            "prediction": IDX_TO_CLASS[
                pred_idx.item()
            ],
            "confidence": round(
                confidence.item() * 100,
                2
            )
        }