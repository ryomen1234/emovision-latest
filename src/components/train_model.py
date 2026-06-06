import torch

def train_epoch(
        model,
        dataloader,
        criterion,
        optimizer,
        device 
):
    
    model.train()

    total_correct = 0
    total_loss = 0
    total_sample = 0

    for x, y in dataloader:
        x = x.to(device)
        y = y.to(device)

        logits = model(x)
        # print(y_pred.shape, "/n")
        loss = criterion(logits, y)   # this give avg on batch total_loss / 32(atch_size)
        # print(loss)

        optimizer.zero_grad()

        loss.backward()
        optimizer.step()

        preds = torch.argmax(logits, dim=1)
        total_correct += (y == preds).sum().item()

        total_loss += loss.item()*x.size(0)
        total_sample += y.size(0)
    
    epoch_loss = total_loss / total_sample
    accuracy = total_correct / total_sample
    
    return  epoch_loss, accuracy


    