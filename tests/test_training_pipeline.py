from src.pipeline.training_pipeline import TrainingPipeline
from utils.load_config import load_config

def test_training_pipeliene():
    config = load_config()
    train = TrainingPipeline()
 
    model = train.run(config=config)
    print(type(model))

if __name__ == "__main__":
    test_training_pipeliene()

