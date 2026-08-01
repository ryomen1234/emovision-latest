Fine-Tuning Pretrained Vision Models
Overview

Training deep neural networks from scratch requires large datasets, significant computational resources, and long training times. Instead of learning visual features from random initialization, EmoVision leverages transfer learning by starting from models pretrained on the ImageNet dataset.

These pretrained models already understand general visual patterns such as edges, textures, shapes, and object structures. Fine-tuning adapts this knowledge to the facial emotion recognition task, enabling faster convergence and better performance on a relatively smaller dataset.

Why Transfer Learning?

Training from scratch was not the primary objective of this project. Instead, the goal was to evaluate how modern pretrained computer vision models perform on a facial emotion recognition task.

Transfer learning provides several advantages:

Faster model convergence
Reduced training time
Better feature representations
Higher accuracy with limited training data
Ability to compare multiple architectures under the same training pipeline

This approach allows experimentation with state-of-the-art models while keeping computational requirements manageable.

Training Workflow

Pretrained Model
        │
        ▼
Load ImageNet Weights
        │
        ▼
Replace Classification Head
        │
        ▼
Train on FER Dataset
        │
        ▼
Fine-Tune Model Parameters
        │
        ▼
Evaluate Performance
        │
        ▼
Save Best Model

Classification Head Replacement

Pretrained models are originally designed for ImageNet classification, which contains 1,000 output classes. Since EmoVision performs seven-class facial emotion recognition, the final classification layer is replaced with a new fully connected layer.

This modification allows the network to predict the following emotion categories:

Angry
Disgusted
Fearful
Happy
Neutral
Sad
Surprised

Only the task-specific output layer changes, while the pretrained feature extractor is reused.

Fine-Tuning Strategy

Each benchmarked architecture follows the same high-level training strategy:

Initialize the model with ImageNet pretrained weights.
Replace the original classification head with a seven-class output layer.
Train the model using the FER dataset.
Evaluate performance on the validation dataset.
Save the trained model and evaluation metrics.

Using a consistent training procedure ensures that differences in performance reflect the model architectures rather than changes in the training process.

Supported Architectures

The training pipeline is model-agnostic and supports multiple pretrained vision architectures, including:

| Architecture      | Family                          |
| ----------------- | ------------------------------- |
| ResNet-18         | CNN                             |
| MobileNetV3-Small | CNN                             |
| EfficientNet-B0   | CNN                             |
| ConvNeXt-Tiny     | Modern CNN                      |
| ViT-Tiny          | Vision Transformer              |
| Swin-Tiny         | Hierarchical Vision Transformer |


Because the pipeline abstracts model initialization and training, new architectures can be added with minimal modifications.

Benchmarking Under a Unified Pipeline

One objective of the project was to compare different vision architectures fairly. To achieve this, every model was trained using the same:

Dataset
Image preprocessing pipeline
Data augmentation strategy
Optimizer configuration
Number of epochs
Evaluation metrics

Standardizing the training process makes benchmark results more meaningful and easier to interpret.

Why Fine-Tuning Instead of Feature Extraction?

Rather than using pretrained models as fixed feature extractors, the project fine-tunes them on the facial emotion recognition dataset.

Fine-tuning allows the network to adapt its learned representations to facial expressions, improving its ability to distinguish subtle differences between emotion classes such as Neutral, Sad, and Fearful.

Benefits of This Approach

The fine-tuning pipeline offers several advantages:

Reuses powerful pretrained visual features
Reduces training time compared to training from scratch
Supports benchmarking across diverse architectures
Produces a reusable and extensible training workflow
Simplifies experimentation with additional pretrained models