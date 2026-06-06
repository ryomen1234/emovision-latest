from utils.load_config import load_config
from src.components.data_validation import DataValidation

def test_data_validation():

    config = load_config()

    # print(config.data_paths.raw_dir_path)

    # print(config.data_validation.expected_classes)

    d = DataValidation(config)

    result = d.run()

    for item in result.items():
        print(item)

if __name__ == "__main__":
    test_data_validation()