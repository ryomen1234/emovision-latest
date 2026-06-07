from src.pipeline.training_pipeline import (
    TrainingPipeline
)
from utils.load_config import load_config

import torch

def run():

    config = load_config()

    model_dir = config.data_paths.model_path
    model_dir.mkdir(parents=True, exist_ok=True)

    model_path = model_dir / "best_model.pth"

    trainer = TrainingPipeline()

    model = trainer.run(config=config)

    torch.save(model.state_dict(), model_path)

    print(f"Model saved successfully at {model_path}")


if __name__ == "__main__":
    run()
