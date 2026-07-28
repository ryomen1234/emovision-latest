from torchvision.models import resnet18
import torch

import timm

from src.model.prepare_model import prepare_model

def get_model_factory(config):
    """
    This function return the resnet18 model.
    """

    model_name = config.model.name
    pre_trained_value = config.model.pretrained
    num_classes = config.model.num_classes 

    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

    strategy = config.transfer_learning.strategy

    model = timm.create_model(
        model_name,
        pretrained=pre_trained_value
    )

    model = prepare_model(
        model=model,
        num_classes=num_classes,
        strategy=strategy
    )


    return model.to(DEVICE)