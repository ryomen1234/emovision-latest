from torchvision.models import resnet18, ResNet18_Weights
import torch.nn as nn

def get_model():
    """
    This function return the model.
    """

    model = resnet18(weights="DEFAULT")

    for param in model.parameters():
        param.requires_grad = False 
    
    num_features = model.fc.in_features
    
    model.fc = nn.Linear(
        in_features=num_features,
        out_features=7
    )

    return model