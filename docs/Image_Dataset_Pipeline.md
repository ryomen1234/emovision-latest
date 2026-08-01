Image Dataset Pipeline
Overview

A well-designed data pipeline is essential for training reliable deep learning models. In EmoVision, the image dataset pipeline is responsible for validating the dataset, preprocessing images, creating PyTorch datasets, and efficiently loading batches for training and evaluation.

The pipeline is modular, allowing each stage to be maintained, tested, and extended independently.

Pipeline Workflow

Raw Dataset
     │
     ▼
Dataset Validation
     │
     ▼
Image Transformations
     │
     ▼
ImageFolder Dataset
     │
     ▼
DataLoader
     │
     ▼
Training & Evaluation

Dataset Organization

The project expects the dataset to follow the standard directory structure supported by torchvision.datasets.ImageFolder.

data/
├── train/
│   ├── angry/
│   ├── disgusted/
│   ├── fearful/
│   ├── happy/
│   ├── neutral/
│   ├── sad/
│   └── surprised/
│
└── test/
    ├── angry/
    ├── disgusted/
    ├── fearful/
    ├── happy/
    ├── neutral/
    ├── sad/
    └── surprised/

Using this structure allows PyTorch to automatically assign labels based on folder names without requiring separate annotation files.

Dataset Validation

Before training begins, the dataset is validated to detect common issues that could interrupt training or produce unreliable results.

The validation process checks for:

Dataset availability
Required directory structure
Presence of all emotion classes
Missing or empty class folders

Running validation before training helps catch problems early and avoids wasting computational resources.

Image Preprocessing

Images are transformed into a format compatible with pretrained ImageNet models before being passed to the neural network.

The preprocessing pipeline includes:

| Transformation         | Purpose                                                |
| ---------------------- | ------------------------------------------------------ |
| Resize                 | Resize images to the model's expected input resolution |
| Random Horizontal Flip | Increase dataset diversity and improve generalization  |
| ToTensor               | Convert images into PyTorch tensors                    |
| Normalize              | Scale pixel values using ImageNet statistics           |


Each transformation is applied consistently to ensure that all models are trained under the same conditions.

Why Data Augmentation?

Deep learning models often overfit when trained on limited datasets. To improve generalization, lightweight data augmentation is applied during training.

The project currently uses horizontal flipping because facial expressions remain semantically valid after mirroring.

This enables the model to learn more robust facial representations without modifying the underlying emotion labels.

Creating the Dataset

The project uses TorchVision's ImageFolder class to load images directly from the directory structure.

This provides several advantages:

Automatic class indexing
Simple integration with PyTorch
Minimal custom code
Easy dataset expansion

Since the dataset follows a standard layout, additional images can be added without changing the data loading logic.

DataLoader

Once the dataset is created, it is wrapped by a DataLoader, which is responsible for efficiently supplying mini-batches during training.

The DataLoader provides:

Mini-batch generation
Dataset shuffling during training
Efficient memory usage
Parallel data loading through worker processes

Separating dataset creation from data loading keeps the pipeline modular and reusable.

Integration with the Training Pipeline

The image dataset pipeline serves as the interface between raw image data and the model training process.

Dataset
    │
Transforms
    │
ImageFolder
    │
DataLoader
    │
Training Loop

This separation ensures that improvements to preprocessing or augmentation can be made without modifying the training logic.

Design Considerations

Several design decisions were made to keep the pipeline scalable and maintainable:

Use the standard ImageFolder API instead of implementing a custom dataset.
Keep validation independent from preprocessing.
Apply transformations through configurable pipelines.
Maintain identical preprocessing across all benchmarked models for fair comparison.

These decisions make it straightforward to replace the dataset or introduce additional preprocessing techniques in the future.

    