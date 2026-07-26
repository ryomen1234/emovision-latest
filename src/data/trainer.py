import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader


class Trainer:
        def __init__(self,
                     model: nn.Module,
                     criterion: nn.Module,
                     optimizer: optim.AdamW,
                     device):
             
             self.model = model 
             self.criterion = criterion 
             self.optimizer = optimizer
             self.device = device 
             

        def train_epoch(self, dataloader: DataLoader):
            
            self.model.train()

            total_correct = 0
            total_loss = 0
            total_sample = 0

            for x, y in dataloader:
                x = x.to(self.device)
                y = y.to(self.device)

                logits = self.model(x)
                # print(y_pred.shape, "/n")
                loss = self.criterion(logits, y)   # this give avg on batch total_loss / 32(atch_size)
                # print(loss)

                self.optimizer.zero_grad()

                loss.backward()
                self.optimizer.step()

                preds = torch.argmax(logits, dim=1)
                total_correct += (y == preds).sum().item()

                total_loss += loss.item()*x.size(0)
                total_sample += y.size(0)
            
            epoch_loss = total_loss / total_sample
            accuracy = total_correct / total_sample
            
            return  epoch_loss, accuracy


    