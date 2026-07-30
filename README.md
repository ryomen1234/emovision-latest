# EmoVision 😃

<p align="center">
  <img src="docs/assets/banner.png" width="800">
</p>

<p align="center">
  <strong>A Deep Learning-Based Facial Emotion Recognition System using Transfer Learning</strong>
</p>

<p align="center">
  Classify facial expressions into seven human emotions using state-of-the-art pretrained computer vision models.
</p>

<p align="center">

![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-red.svg)
![TorchVision](https://img.shields.io/badge/TorchVision-Latest-orange.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

</p>

---

# 📖 Overview

**EmoVision** is a deep learning project for **Facial Emotion Recognition (FER)** that classifies human facial expressions into seven emotional categories:

- 😠 Angry
- 🤢 Disgusted
- 😨 Fearful
- 😄 Happy
- 😐 Neutral
- 😢 Sad
- 😲 Surprised

The project follows a **modular machine learning pipeline**, covering every stage of a real-world computer vision workflow—from **data validation** and **preprocessing** to **transfer learning**, **fine-tuning**, **evaluation**, and **inference**.

Multiple pretrained architectures were benchmarked under the same training configuration to identify the most suitable model for facial emotion recognition. **ConvNeXt-Tiny** achieved the best overall performance and was selected as the final production model.

---

# 📑 Table of Contents

- [📖 Overview](#-overview)
- [🎯 Problem Statement](#-problem-statement)
- [✨ Features](#-features)
- [🚀 Model Inference Demo](#-model-inference-demo)
- [🌍 Real-World Applications](#-real-world-applications)
- [🏗️ Project Architecture](#️-project-architecture)
- [⚙️ Technology Stack](#️-technology-stack)
- [📂 Dataset](#-dataset)
  - [Dataset Statistics](#dataset-statistics)
  - [Emotion Classes](#emotion-classes)
  - [Dataset Directory Structure](#dataset-directory-structure)
  - [Why This Dataset?](#why-this-dataset)
- [🔍 Data Validation](#-data-validation)
- [🖼️ Data Preprocessing](#️-data-preprocessing)
- [🤖 Models Benchmarked](#-models-benchmarked)
- [📏 Evaluation Metrics](#-evaluation-metrics)
- [📊 Benchmark Results](#-benchmark-results)
- [🏆 Final Model Selection](#-final-model-selection)
- [📈 Training Results](#-training-results)
  - [Training & Validation Loss](#training--validation-loss)
  - [Training & Validation Accuracy](#training--validation-accuracy)
  - [Confusion Matrix](#confusion-matrix)
  - [Classification Report](#classification-report)
- [🚀 Inference Results](#-inference-results)
- [💻 Installation](#-installation)
- [▶️ Usage](#️-usage)
- [⚙️ Configuration](#️-configuration)
- [📁 Project Structure](#-project-structure)
- [💡 Key Learnings](#-key-learnings)
- [⚠️ Challenges Faced](#️-challenges-faced)
- [🚀 Future Improvements](#-future-improvements)
- [🤝 Contributing](#-contributing)
- [📜 License](#-license)
- [🙏 Acknowledgements](#-acknowledgements)

# 🎯 Problem Statement

Traditional computer systems rely solely on explicit user input and are unable to naturally interpret a person's emotional state.

Facial Emotion Recognition (FER) bridges this gap by enabling machines to recognize emotions directly from facial expressions, making AI systems more context-aware, adaptive, and capable of delivering personalized interactions.

The objective of **EmoVision** is to accurately classify facial images into seven human emotions using transfer learning and modern deep learning techniques.

---

# ✨ Features

## Machine Learning Pipeline

- Modular project architecture
- Transfer Learning
- Fine-Tuning
- Multiple Model Benchmarking
- Automated Evaluation
- Inference Pipeline

---

## Data Processing

- Dataset validation before training
- Image preprocessing using TorchVision
- Automatic image normalization
- Data augmentation
- Efficient DataLoader generation

---

## Software Engineering

- YAML-based configuration management
- Configuration validation using **Pydantic**
- Reusable project structure
- Custom testing scripts
- Clean and maintainable codebase

---

## Visualization

- Training & validation loss curves
- Accuracy visualization
- Benchmark comparison
- Performance reports
- Inference visualization

---

# 🚀 Model Inference Demo

The trained **ConvNeXt-Tiny** model predicts the emotion of unseen facial images while reporting:

- Ground Truth label
- Predicted emotion
- Confidence score
- Inference latency

<p align="center">
  <img src="docs/assets/inference_demo.png" width="600">
</p>

<p align="center">
<i>Example predictions generated using the final ConvNeXt-Tiny model.</i>
</p>

### Key Observations

- Most predictions achieve confidence scores above **90%**.
- Average inference latency is approximately **20 ms per image** (excluding the initial warm-up inference).
- Misclassifications primarily occur between visually similar emotions such as **Sad**, **Fearful**, and **Neutral**.

---

# 🌍 Real-World Applications

EmoVision can be integrated into various intelligent systems, including:

- 🤖 Conversational AI & Chatbots
- 🏥 Mental Health Monitoring
- 💻 Human-Computer Interaction (HCI)
- 🎮 Adaptive Gaming
- 🎓 Intelligent Tutoring Systems
- 📊 Customer Experience Analytics
- 🎥 Video Emotion Analysis
- 📱 Smart Mobile Applications

---

# 🏗️ Project Architecture

The project follows a modular deep learning workflow.

```
Raw Dataset
      │
      ▼
Data Validation
      │
      ▼
Image Dataset
      │
      ▼
Image Transformations
      │
      ▼
DataLoader
      │
      ▼
Transfer Learning
      │
      ▼
Fine-Tuning
      │
      ▼
Model Evaluation
      │
      ▼
Inference
```

---

## Pipeline Overview

### 1. Data Validation

- Verify dataset integrity
- Validate class names
- Detect corrupted files
- Check directory structure

### 2. Data Pipeline

- Image loading
- Data augmentation
- Image normalization
- Batch generation

### 3. Training Pipeline

- Transfer Learning
- Fine-Tuning
- Loss computation
- Optimization

### 4. Evaluation Pipeline

- Accuracy
- F1-score
- Model comparison
- Best model selection

### 5. Inference Pipeline

- Image preprocessing
- Emotion prediction
- Confidence estimation
- Inference timing

---

# ⚙️ Technology Stack

| Category | Technologies |
|------------|--------------|
| Language | Python |
| Deep Learning | PyTorch |
| Vision Library | TorchVision |
| Data Processing | NumPy, Pandas |
| Configuration | YAML |
| Validation | Pydantic |
| Visualization | Matplotlib |
| Version Control | Git & GitHub |

---

# 📂 Dataset

The project uses the **Emotion Detection (FER)** dataset available on Kaggle.

The dataset contains grayscale facial images belonging to **seven emotion classes** and is widely used as a benchmark dataset for facial emotion recognition.

---

## Dataset Statistics

| Attribute | Value |
|------------|--------|
| Dataset | Emotion Detection (FER) |
| Source | Kaggle |
| Task | Multi-Class Image Classification |
| Classes | 7 |
| Training Images | 28,709 |
| Test Images | 7,178 |
| Total Images | 35,887 |

---

## Emotion Classes

- Angry
- Disgusted
- Fearful
- Happy
- Neutral
- Sad
- Surprised

---

## Dataset Directory Structure

```text
train/
├── angry/
├── disgusted/
├── fearful/
├── happy/
├── neutral/
├── sad/
└── surprised/

test/
├── angry/
├── disgusted/
├── fearful/
├── happy/
├── neutral/
├── sad/
└── surprised/
```

---

## Why This Dataset?

The FER dataset is one of the most widely used benchmarks for facial emotion recognition research. It provides a diverse collection of facial expressions across seven emotion categories, making it well suited for evaluating transfer learning approaches and comparing different pretrained architectures under a consistent training pipeline.

# 🔍 Data Validation

Before training begins, the dataset undergoes an automated validation process to ensure its integrity and compatibility with the training pipeline. Performing these checks early helps prevent training failures caused by missing classes, corrupted files, or an incorrect directory structure.

### Validation Checks

- ✅ Verify the expected dataset directory structure
- ✅ Confirm the presence of all seven emotion classes
- ✅ Detect corrupted or unreadable image files
- ✅ Ensure training and test datasets are not empty
- ✅ Generate a validation report before training

---

## Dataset Distribution

The validation pipeline also generates class distribution statistics for both the training and test datasets.

<p align="center">
  <img src="docs/assets/class_distribution.png" width="600">
</p>

<p align="center">
<i>Distribution of emotion classes in the FER dataset.</i>
</p>

---

## Validation Summary

| Validation Check | Status |
|------------------|:------:|
| Dataset Structure | ✅ Passed |
| Required Classes | ✅ Passed |
| Corrupted Images | ✅ None Found |
| Training Dataset | ✅ Valid |
| Test Dataset | ✅ Valid |

---

# 🖼️ Data Preprocessing

Images are preprocessed before being fed into the neural network to ensure consistency across all benchmarked models.

The preprocessing pipeline is designed to improve model generalization while maintaining compatibility with ImageNet-pretrained architectures.

---

## Image Transformations

| Transformation | Purpose |
|---------------|---------|
| Resize | Resizes every image to the input size required by the pretrained model. |
| Random Horizontal Flip | Increases data diversity and reduces overfitting. |
| ToTensor | Converts images into PyTorch tensors. |
| Normalize | Normalizes images using ImageNet mean and standard deviation. |

---

## Preprocessing Pipeline

```text
Raw Image
    │
    ▼
Resize
    │
    ▼
Random Horizontal Flip
    │
    ▼
Convert to Tensor
    │
    ▼
Normalize
    │
    ▼
Ready for Training
```

---

# 🤖 Models Benchmarked

To identify the most suitable architecture for facial emotion recognition, multiple pretrained models were evaluated using the same dataset, preprocessing pipeline, optimizer, loss function, and evaluation methodology.

This ensured that every model was compared under identical experimental conditions.

---

## Benchmarked Models

| Model | Architecture | Description |
|--------|--------------|-------------|
| ResNet-18 | CNN | Lightweight residual network serving as a strong baseline. |
| MobileNetV3-Small | CNN | Optimized for speed and deployment on resource-constrained devices. |
| EfficientNet-B0 | CNN | Efficient architecture balancing accuracy and computational cost. |
| ConvNeXt-Tiny | Modern CNN | Modern convolutional architecture inspired by Vision Transformers. |
| ViT-Tiny (Patch16-224) | Vision Transformer | Applies self-attention to image patches for global feature learning. |
| Swin Transformer-Tiny | Hierarchical Vision Transformer | Uses shifted-window attention for efficient feature extraction. |

---

## Training Strategy

Each model was trained under identical settings to ensure a fair comparison.

- Transfer learning using ImageNet pretrained weights
- Fine-tuning for facial emotion recognition
- Identical preprocessing pipeline
- Same optimizer and loss function
- Consistent evaluation protocol
- Same train/test split

---

# 📏 Evaluation Metrics

Model performance was evaluated using two complementary classification metrics.

| Metric | Description |
|---------|-------------|
| Accuracy | Measures the percentage of correctly classified images. |
| F1-Score | Balances precision and recall, making it more informative for multi-class classification. |

Using both metrics ensures that the selected model performs well not only in overall accuracy but also across individual emotion classes.

---

# 📊 Benchmark Results

All benchmarked architectures were evaluated using the same training configuration.

## Model Comparison

| Model | Accuracy | F1 Score | Training Time (s) |
|--------|---------:|---------:|------------------:|
| ResNet-18 | xx.xx | xx.xx | xxxx |
| MobileNetV3-Small | xx.xx | xx.xx | xxxx |
| EfficientNet-B0 | xx.xx | xx.xx | xxxx |
| ViT-Tiny | xx.xx | xx.xx | xxxx |
| Swin Transformer-Tiny | xx.xx | xx.xx | xxxx |
| **ConvNeXt-Tiny** | **66.80** | **65.62** | **7637.84** |

> Replace the placeholder values with the benchmark results exported from `benchmark_v02.csv`.

---

## Accuracy Comparison

<p align="center">
  <img src="docs/assets/benchmark_accuracy.png" width="600">
</p>

<p align="center">
<i>Accuracy comparison of all benchmarked architectures.</i>
</p>

---

## F1-Score Comparison

<p align="center">
  <img src="docs/assets/benchmark_f1.png" width="600">
</p>

<p align="center">
<i>Macro F1-score comparison across all evaluated models.</i>
</p>

---

## Training Time Comparison

<p align="center">
  <img src="docs/assets/benchmark_training_time.png" width="600">
</p>

<p align="center">
<i>Total training time for each pretrained architecture.</i>
</p>

---

# 🏆 Final Model Selection

After benchmarking all candidate architectures, **ConvNeXt-Tiny** achieved the highest overall performance and was selected as the final production model.

Its modern convolutional design provided an excellent balance between classification accuracy, generalization capability, and computational efficiency.

---

## Final Training Configuration

| Parameter | Value |
|------------|-------|
| Final Model | ConvNeXt-Tiny |
| Loss Function | CrossEntropyLoss |
| Optimizer | AdamW |
| Epochs | 20 |
| Accuracy | **66.80%** |
| F1-Score | **65.62%** |

---

## Why ConvNeXt-Tiny?

- 🥇 Highest validation accuracy among all benchmarked models
- 🎯 Best macro F1-score
- ⚡ Efficient inference with low latency
- 📈 Strong generalization on unseen facial images
- 🔄 Excellent balance between modern CNN performance and computational efficiency

---

## Benchmark Highlights

- Six state-of-the-art pretrained architectures were benchmarked.
- All experiments used the same preprocessing and training strategy.
- ConvNeXt-Tiny consistently achieved the strongest overall performance.
- The benchmarking process established a reproducible baseline for future experimentation with newer vision architectures.

# 📈 Training Results

The final **ConvNeXt-Tiny** model was trained using transfer learning and fine-tuning on the FER dataset. During training, loss and accuracy metrics were recorded to monitor convergence and detect overfitting.

---

## Training & Validation Loss

<p align="center">
  <img src="docs/assets/train_val_loss.png" width="600">
</p>

<p align="center">
<i>Training and validation loss across epochs.</i>
</p>

### Observation

- Training loss steadily decreased throughout training.
- Validation loss followed a similar trend, indicating good generalization.
- No significant signs of severe overfitting were observed.

---

## Training & Validation Accuracy

<p align="center">
  <img src="docs/assets/train_val_accuracy.png" width="600">
</p>

<p align="center">
<i>Training and validation accuracy across epochs.</i>
</p>

### Observation

- Accuracy improved consistently over successive epochs.
- The validation curve closely followed the training curve, demonstrating stable learning.
- The model converged smoothly without major fluctuations.

---

## Confusion Matrix

The confusion matrix provides detailed insight into the model's predictions across all emotion classes.

<p align="center">
  <img src="docs/assets/confusion_matrix.png" width="600">
</p>

<p align="center">
<i>Confusion matrix of the final ConvNeXt-Tiny model.</i>
</p>

### Key Findings

- Happy and Surprised are recognized with high accuracy.
- Angry is generally classified correctly but occasionally overlaps with Sad.
- Fearful and Sad remain challenging due to similar facial expressions.
- Neutral is sometimes confused with Sad because of subtle expression differences.

---

## Classification Report

<p align="center">
  <img src="docs/assets/classification_report.png" width="600">
</p>

<p align="center">
<i>Per-class Precision, Recall, and F1-score.</i>
</p>

---

# 🚀 Inference Results

After training, the final model was evaluated on unseen facial images.

Each prediction includes:

- Ground Truth label
- Predicted emotion
- Confidence score
- Inference latency

<p align="center">
  <img src="docs/assets/inference_demo.png" width="600">
</p>

<p align="center">
<i>Predictions on unseen facial images using the trained ConvNeXt-Tiny model.</i>
</p>

---

## Sample Observations

| Observation | Description |
|------------|-------------|
| ✅ Correct Predictions | Most samples were classified correctly with high confidence. |
| ⚡ Fast Inference | Average prediction time was approximately 20 ms per image after model warm-up. |
| 🎯 High Confidence | Correct predictions often exceeded 90% confidence. |
| ⚠ Challenging Classes | Sad, Fearful, and Neutral occasionally overlap due to similar facial characteristics. |

---

# 💻 Installation

Clone the repository.

```bash
git clone https://github.com/your-username/EmoVision.git
```

Move into the project directory.

```bash
cd EmoVision
```

Create a virtual environment.

```bash
python -m venv .venv
```

Activate the environment.

### Windows

```bash
.venv\Scripts\activate
```

### Linux / macOS

```bash
source .venv/bin/activate
```

Install dependencies.

```bash
pip install -r requirements.txt
```

---

# ▶️ Usage

## Train the model

```bash
python main.py
```

---

## Run inference

```bash
python inference.py
```

---

## Run tests

```bash
pytest
```

---

# ⚙️ Configuration

Project configuration is managed through YAML files.

```text
config/
│
├── config.yaml
├── model.yaml
├── train.yaml
└── paths.yaml
```

This allows you to modify:

- Dataset paths
- Hyperparameters
- Model architecture
- Batch size
- Epochs
- Learning rate
- Optimizer
- Training options

without changing the source code.

---

# 📁 Project Structure

```text
EmoVision/
│
├── artifacts/
│   ├── models/
│   ├── plots/
│   ├── reports/
│   └── benchmark/
│
├── config/
│
├── data/
│
├── docs/
│   └── assets/
│
├── notebooks/
│
├── src/
│   ├── data/
│   ├── engine/
│   ├── model/
│   ├── pipeline/
│   └── utils/
│
├── tests/
│
├── requirements.txt
├── main.py
└── README.md
```

---

# 💡 Key Learnings

Developing EmoVision provided valuable experience in both deep learning and machine learning engineering.

Key takeaways include:

- Designing modular ML pipelines
- Building reproducible training workflows
- Applying transfer learning and fine-tuning
- Benchmarking multiple pretrained architectures
- Image preprocessing with TorchVision
- Configuration management using YAML
- Configuration validation using Pydantic
- Writing reusable and maintainable Python code
- Model evaluation using Accuracy and F1-score
- Building inference pipelines for real-world deployment

---

# ⚠ Challenges Faced

Developing EmoVision presented several practical and technical challenges.

### Understanding Modern Architectures

Learning the internal design and training strategies of modern CNNs and Vision Transformers required significant experimentation and research.

---

### Hardware Limitations

Training six pretrained architectures on a dataset containing more than 28,000 images required substantial computational resources.

Due to limited hardware availability, extensive experimentation and full fine-tuning of larger models were constrained.

---

### Emotion Similarity

Certain emotions exhibit highly similar facial expressions.

Examples include:

- Sad ↔ Fearful
- Sad ↔ Neutral
- Angry ↔ Sad

These similarities occasionally resulted in model confusion.

---

### Experimentation Constraints

Limited computational resources restricted experiments involving:

- Larger batch sizes
- Longer training schedules
- Extensive hyperparameter searches
- More aggressive data augmentation

---

# 🚀 Future Improvements

Potential enhancements include:

- Integrate **Weights & Biases (W&B)** for experiment tracking.
- Use **Optuna** for automated hyperparameter optimization.
- Add **Early Stopping** to reduce overfitting.
- Save the **best model checkpoint** automatically.
- Implement **Learning Rate Scheduling**.
- Benchmark larger ConvNeXt, EfficientNetV2, DeiT, and Vision Transformer models.
- Train on more powerful GPU hardware.
- Expand the dataset with more diverse facial expressions.
- Deploy the model using **FastAPI**.
- Build a web interface using **Streamlit** or **Gradio**.
- Support real-time webcam emotion recognition.
- Optimize the trained model through quantization or pruning for deployment on edge devices.

---

# 🤝 Contributing

Contributions are welcome!

If you have ideas for improvements, new model architectures, or performance optimizations, feel free to:

1. Fork the repository.
2. Create a new feature branch.
3. Commit your changes.
4. Open a Pull Request.

---

# 📜 License

This project is licensed under the **MIT License**.

See the `LICENSE` file for more information.

---

# 🙏 Acknowledgements

- **PyTorch**
- **TorchVision**
- **Kaggle FER Dataset**
- The open-source deep learning community for providing pretrained computer vision models and research resources.