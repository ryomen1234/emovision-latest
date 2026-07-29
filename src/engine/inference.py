import torch
from config.labels import IDX_TO_CLASS

def inference(model, image, device):

    model.to(device)
    model.eval()

    image = image.unsqueeze(0).to(device)  # (1, 3, H, W)

    with torch.no_grad():
        outputs = model(image)
        probs = torch.softmax(outputs, dim=1)

        confidence, pred = torch.max(probs, dim=1)

    label = IDX_TO_CLASS[pred.item()]

    return label, confidence.item()