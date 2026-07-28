from utils.load_config import load_config
from src.model.optimizer import get_optimizer

from src.model.model_factory import get_model_factory

def test_optimizer():

    config = load_config()

    model = get_model_factory(config=config)

    optimizer = get_optimizer(config=config, model=model)

    print(type(optimizer))

if __name__ == "__main__":
    test_optimizer()