import torch 
import torch.nn as nn
from torch.utils.data import DataLoader

class Evaluater:
        
    @torch.inference_mode()
    def validate(
          self,
          model: nn.Module,
          dataloader: DataLoader,
          criterion: nn.Module,
          device
    ):
        
        model.eval()

        total_correct = 0
        total_loss = 0
        total_sample = 0

        for X, y in dataloader:
            X, y = X.to(device), y.to(device)

            logits = model(X)
            loss = criterion(logits, y)

            total_loss += loss.item()*X.size(0)
            
            preds = torch.argmax(logits, dim=1)
            total_correct += (preds == y).sum().item()
            total_sample += y.size(0)

        avg_loss = total_loss / total_sample
        accuracy = total_correct / total_sample
        return avg_loss, accuracy