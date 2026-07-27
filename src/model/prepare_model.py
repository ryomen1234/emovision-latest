
def prepare_model(model, num_classes, strategy):

    # model name 
    name = type(model).__name__

    # froze all parameters
    for param in model.parameters():
        param.requires_grad = False 

    #change classifier 
    model.reset_classifier(num_classes=num_classes)


    if strategy == "partial":

        if name == "ConvNeXt":
          for param in model.stages[3].parameters():
             param.requires_grad = True

        elif name == "VisionTransformer":
            for param in model.blocks[-1].parameters():
               param.requires_grad = True 

        elif name == "SwinTransformer":
            for param in model.layers[3].parameters():
               param.requires_grad = True

        else:
            raise ValueError("Model Not Implamented")
            
    elif strategy == "full":
        for param in model.parameters():
            param.requires_grad = True 

        return model 

    elif strategy != "head":
        raise ValueError("Invalid strategy")

    return model
