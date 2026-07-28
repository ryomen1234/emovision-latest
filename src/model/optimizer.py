import torch 
import torch.optim as optim 

def get_optimizer(config, model):

    strategy = config.transfer_learning.strategy

    lr = config.optimizer.lr[strategy]

    weight_decay = config.optimizer.weight_decay

    params = filter(lambda p: p.requires_grad, model.parameters())

    optimizer = optim.AdamW(
        params=params,
        lr=lr,
        weight_decay=weight_decay
    )

    return optimizer



    