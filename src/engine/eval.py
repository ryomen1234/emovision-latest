import torch 
from sklearn.metrics import accuracy_score, f1_score

def evaluate(model, loader, DEVICE):

    model.eval()

    preds = []
    targets = []

    with torch.no_grad():

        for images, labels in loader:

            images = images.to(DEVICE)

            outputs = model(images)

            pred = outputs.argmax(1)

            preds.extend(pred.cpu().numpy())
            targets.extend(labels.numpy())

    acc = accuracy_score(targets, preds)
    f1 = f1_score(targets, preds, average="macro")

    return acc, f1