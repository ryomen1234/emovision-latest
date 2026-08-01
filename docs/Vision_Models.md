Vision Models
Overview

The Vision Models module benchmarks multiple pretrained computer vision architectures to identify the most suitable model for facial emotion recognition. Every model is trained under the same experimental conditions, ensuring that performance differences reflect the strengths of the architecture rather than differences in the training pipeline.

The Problem

Choosing a deep learning architecture is one of the biggest challenges in computer vision projects.

Without a standardized benchmarking process:

Different models are trained under different settings.
Performance comparisons become unreliable.
It is difficult to know whether improvements come from the model or the training pipeline.
Selecting a production model becomes a trial-and-error process.
Computational cost is often ignored in favor of accuracy alone.

For a production-ready emotion recognition system, a fair and repeatable evaluation process is essential.

The Solution

EmoVision introduces a standardized model benchmarking framework that evaluates multiple pretrained vision architectures using the exact same training pipeline.

Instead of optimizing each model differently, every candidate shares:

The same dataset
The same train/test split
The same preprocessing pipeline
The same data augmentation
The same optimizer
The same number of training epochs
The same evaluation metrics

This controlled setup makes benchmarking objective, reproducible, and easy to extend with new architectures.

The framework also evaluates models based on both predictive performance and computational efficiency, enabling informed production decisions instead of relying solely on accuracy.

How It Works
1. Select Candidate Architectures

The benchmark includes multiple pretrained architectures representing different design philosophies.

| Model             | Architecture Type                  |
| ----------------- | ---------------------------------- |
| ResNet-18         | Convolutional Neural Network (CNN) |
| MobileNetV3-Small | Lightweight CNN                    |
| EfficientNet-B0   | Efficient CNN                      |
| ConvNeXt-Tiny     | Modern CNN                         |
| ViT-Tiny          | Vision Transformer                 |
| Swin-Tiny         | Hierarchical Vision Transformer    |


2. Standardize the Training Pipeline

Every model follows the exact same workflow.

Dataset
      │
      ▼
Image Preprocessing
      │
      ▼
Data Augmentation
      │
      ▼
Load Pretrained Model
      │
      ▼
Fine-Tuning
      │
      ▼
Validation
      │
      ▼
Performance Metrics
      │
      ▼
Benchmark Comparison

3. Evaluate Each Model

Each architecture is evaluated using consistent metrics:

Accuracy
F1-Score
Training Time

These metrics provide a balanced view of both prediction quality and computational cost.

4. Compare Benchmark Results

Performance from all candidate models is collected and compared.

Example benchmark results:

| Model               |   Accuracy |   F1-Score | Training Time (s) |
| :------------------ | ---------: | ---------: | ----------------: |
| ResNet-18           |     0.3706 |     0.2736 |            253.74 |
| MobileNetV3-Small   |     0.3971 |     0.3312 |            138.76 |
| EfficientNet-B0     |     0.3307 |     0.2701 |            212.56 |
| **ConvNeXt-Tiny ⭐** | **0.5448** | **0.4641** |            578.03 |
| ViT-Tiny            |     0.4584 |     0.3757 |            248.61 |
| Swin-Tiny           |     0.4654 |     0.3626 |            619.39 |

A second round of experiments further confirmed the ranking.

| Rank | Model               |   Accuracy |   F1-Score | Training Time (s) |
| :--: | :------------------ | ---------: | ---------: | ----------------: |
|  🥇  | **ConvNeXt-Tiny ⭐** | **0.6159** | **0.5611** |           1502.62 |
|  🥈  | Swin-Tiny           |     0.5444 |     0.4808 |           1426.50 |
|  🥉  | ViT-Tiny            |     0.4849 |     0.3956 |            518.67 |

5. Select the Production Model

After evaluating every candidate, ConvNeXt-Tiny was selected as the final production model because it provided the best overall balance of:

Highest validation performance
Strong feature extraction
Better generalization to unseen facial images
Efficient modern CNN architecture
Smooth integration into the existing training pipeline
6. Key Takeaways

Benchmarking revealed several important insights:

Pretrained models significantly outperform training from scratch.
Different architectures learn facial features with varying effectiveness.
Standardized experiments produce reliable and reproducible comparisons.
Production model selection should consider accuracy, F1-score, and computational efficiency, not a single metric.

Use Cases
Benchmark New Architectures

Evaluate newly released CNN or Vision Transformer models using the existing benchmarking pipeline while maintaining fair comparisons.

Select the Best Production Model

Compare multiple candidate architectures before deployment to choose the model that offers the best balance between performance and inference cost.

Reproduce Research Experiments

Run consistent experiments across different architectures to validate results, compare model families, or measure improvements under identical training conditions.