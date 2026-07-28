from src.model.model_factory import get_model_factory
from utils.load_config import load_config


def test_model():
    config = load_config()

    model = get_model_factory(config)

    assert model is not None

    print(f"✓ Model Loaded : {config.model.name}")
    print(f"✓ Device       : {next(model.parameters()).device}")
    print(f"✓ Parameters   : {sum(p.numel() for p in model.parameters()):,}")

    print(model)

if __name__ == "__main__":
    test_model()