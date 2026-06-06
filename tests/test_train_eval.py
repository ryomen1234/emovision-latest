from src.pipeline.run_training_and_evaluation import main

from utils.load_config import load_config

def test_training_pipeliene():
    config = load_config()

    model = main(config)

if __name__ == "__main__":
    test_training_pipeliene()

