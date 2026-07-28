from src.pipeline.data_pipeline import data_pipeline

from utils.load_config import load_config

def test_data_pipeline():

    config = load_config()

    train_loader, test_loader, result = data_pipeline(config=config)

    X, _ = next(iter(train_loader))
    X2, _ = next(iter(test_loader))

    print("Train input size: ", X.shape)
    print("Test input size: ", X2.shape)

if __name__ == "__main__":
    test_data_pipeline()