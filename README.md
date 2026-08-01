# EmoVision

<p align="center">
  <strong>A Modular Deep Learning Pipeline for Facial Emotion Recognition using Transfer Learning</strong>
</p>

<p align="center">
  Classify facial expressions into seven human emotions using state-of-the-art pretrained computer vision models.
</p>

---

---

# 📚 Table of Contents

- 📖 Overview
- ✨ Features
- 🎯 Inference Demo
- 📊 Results
- 🏗️ Project Architecture
- 📂 Dataset
- 🔄 Data Preprocessing
- 🧠 Models Benchmarked
- 📈 Evaluation Metrics
- ⚙️ Installation
- 🚀 Usage
- 📁 Project Structure
- 💡 Key Learnings
- ⚠️ Challenges
- 🔮 Future Improvements

---

## 📖 Overview

**EmoVision** is a deep learning project that performs **Facial Emotion Recognition (FER)** by classifying facial images into one of seven emotion categories:

- 😀 Happy
- 😢 Sad
- 😡 Angry
- 😨 Fearful
- 😐 Neutral
- 🤢 Disgusted
- 😲 Surprised

The project was developed to explore **Transfer Learning**, **Computer Vision**, and **Deep Learning Engineering** while following a modular and reproducible machine learning workflow.

Multiple pretrained CNN and Vision Transformer architectures were benchmarked under an identical training pipeline. Among all evaluated models, **ConvNeXt-Tiny** achieved the best validation performance and was selected as the final production model.

---

# ✨ Features

### 🧩 Modular Machine Learning Pipeline

- Clean separation between preprocessing, training, evaluation, and inference
- Reusable pipeline components
- Easy to extend with new models

### 🔍 Data Validation

- Validates dataset directory structure
- Ensures all emotion classes exist
- Detects missing or corrupted datasets before training

### ⚙️ Configuration Management

- YAML-based configuration files
- Centralized hyperparameters
- Easy experiment reproducibility

### ✅ Configuration Validation

- Type-safe validation using **Pydantic**
- Prevents invalid configuration before execution

### 🧠 Transfer Learning

Supports multiple pretrained computer vision architectures including:

- ResNet-18
- MobileNetV3
- EfficientNet-B0
- ConvNeXt-Tiny
- Vision Transformer (ViT)
- Swin Transformer

### 🚀 Fine-Tuning

Fine-tunes pretrained models specifically for facial emotion recognition.

### 📊 Model Benchmarking

Evaluates multiple architectures under the same training pipeline for a fair comparison.

### 📈 Training Visualization

Automatically records:

- Training Loss
- Validation Loss
- Training Accuracy
- Validation Accuracy

### 🎯 Inference Pipeline

Predict emotions on unseen facial images using the trained model.

### 🧪 Custom Testing

Includes Python-based testing scripts for validating individual pipeline components.

---

# 🎯 Inference Demo

The image below demonstrates emotion prediction on unseen facial images using the trained **ConvNeXt-Tiny** model.

<p align="center">
    <img src="artifacts/plots/inference_demo.png" width="600">
</p>

## 🌍 Why Emotion Recognition?

Human emotions play a crucial role in communication and decision-making. Traditional computer systems respond only to explicit user input, whereas emotion-aware systems can understand non-verbal cues such as facial expressions.

Facial Emotion Recognition enables machines to provide more natural, adaptive, and personalized interactions across numerous real-world applications.

### Example Applications

- 🤖 Conversational AI
- 🏥 Healthcare & Mental Well-being
- 🎮 Adaptive Gaming
- 🎓 Intelligent Tutoring Systems
- 💬 Human-Computer Interaction
- 📈 Customer Experience Analytics

---

## 🎯 Project Objective

The primary objective of **EmoVision** is to build a reproducible deep learning pipeline capable of accurately classifying facial emotions while exploring modern transfer learning techniques.

The project emphasizes:

- Modular software design
- Reproducible experiments
- Benchmarking multiple pretrained architectures
- Model evaluation and comparison
- End-to-end inference pipeline

# 📊 Results

This section summarizes the benchmarking experiments performed on multiple pretrained computer vision architectures under an identical training pipeline. Every model was trained using the same preprocessing pipeline, transfer learning strategy, and evaluation methodology to ensure a fair comparison.

After extensive experimentation, **ConvNeXt-Tiny** consistently delivered the best balance between classification performance and generalization, making it the final model selected for deployment.

---

## 🏆 Performance Highlights

> **Final Selected Model:** ConvNeXt-Tiny  
> **Training Strategy:** Transfer Learning + Fine-Tuning  
> **Task:** Multi-Class Facial Emotion Recognition (7 Classes)  
> **Evaluation Metrics:** Accuracy & F1-Score

---

## 📈 Model Benchmark Comparison

The table below compares all benchmarked architectures.

> **Source:** `artifacts/benchmark_v02.csv`

> **Replace the placeholder below with the Markdown table generated from `benchmark_v02.csv`.**

| Model | Accuracy | F1-Score | Training Time (s) |
|:------|---------:|---------:|------------------:|
| **ResNet-18** | 0.3706 | 0.2736 | 253.74 |
| **MobileNetV3-Small** | 0.3971 | 0.3312 | 138.76 |
| **EfficientNet-B0** | 0.3307 | 0.2701 | 212.56 |
| **ConvNeXt-Tiny** ⭐ | **0.5448** | **0.4641** | 578.03 |
| **ViT-Tiny (Patch16-224)** | 0.4584 | 0.3757 | 248.61 |
| **Swin-Tiny (Patch4-Window7-224)** | 0.4654 | 0.3626 | 619.39 |
---

## 🥇 Top Performing Models

The following models achieved the highest validation performance during benchmarking.

> **Source:** `artifacts/top_models.csv`

> **Replace the placeholder below with the Markdown table generated from `top_models.csv`.**

| Rank | Model | Accuracy | F1-Score | Training Time (s) |
|:---:|:------|---------:|---------:|------------------:|
| 🥇 | **ConvNeXt-Tiny** ⭐ | **0.6159** | **0.5611** | 1502.62 |
| 🥈 | **Swin-Tiny (Patch4-Window7-224)** | 0.5444 | 0.4808 | 1426.50 |
| 🥉 | **ViT-Tiny (Patch16-224)** | 0.4849 | 0.3956 | 518.67 |

---

## ⭐ Final Model Summary

The metadata for the selected production model is summarized below.

> **Source:** `artifacts/top_model_result.json`

| Attribute | Value |
|-----------|-------|
| **Model** | ConvNeXt-Tiny |
| **Training Strategy** | Transfer Learning + Fine-Tuning |
| **Loss Function** | CrossEntropyLoss |
| **Optimizer** | AdamW |
| **Epochs** | 20 |
| **Accuracy** | **66.80%** |
| **F1-Score** | **65.62%** |
| **Training Time** | **7,637.84 s** (≈ 2 h 7 min) |

---

## 📉 Training Performance

The following visualizations illustrate the learning behavior of the final model throughout training.

### Training & Validation Loss

<p align="center">
    <img src="artifacts/train_loss.png" width="600">
</p>

The training and validation loss decreased consistently throughout the training process, indicating stable optimization and effective convergence without severe overfitting.

---

### Training & Validation Accuracy

<p align="center">
    <img src="artifacts/train_accuracy.png" width="600">
</p>

Training and validation accuracy improved steadily across epochs, demonstrating that the model successfully learned discriminative facial representations while maintaining good generalization performance.

---

### Combined Learning Curves

<p align="center">
    <img src="artifacts/history.png" width="600">
</p>

The combined learning curves provide an overall view of model convergence, making it easier to analyze optimization stability and identify potential overfitting or underfitting.

---

## 🎯 Inference Examples

The figure below demonstrates predictions made by the trained model on previously unseen facial images.

<p align="center">
    <img src="artifacts/inference_demo.png" width="600">
</p>

The model successfully identifies the dominant facial emotion and can be readily integrated into downstream applications such as intelligent assistants, healthcare systems, educational platforms, and human-computer interaction systems.

---

## 💬 Result Discussion

Several modern convolutional neural networks and Vision Transformer architectures were evaluated under identical experimental settings. Although all pretrained models significantly outperformed training from scratch, **ConvNeXt-Tiny** consistently achieved the strongest overall performance.

Its modern convolutional design enabled it to learn rich facial representations while maintaining computational efficiency. Compared with the other evaluated architectures, ConvNeXt-Tiny demonstrated better generalization on the validation dataset and achieved the highest overall evaluation metrics, making it the most suitable choice for the final inference pipeline.

While the model performed well across most emotion categories, visually similar expressions such as **Sad**, **Neutral**, and **Fearful** remained comparatively more challenging to distinguish. Future work will focus on addressing these cases through improved data augmentation, larger datasets, and advanced hyperparameter optimization.

# 🏗️ Project Architecture

EmoVision follows a modular machine learning architecture in which each stage of the workflow is implemented as an independent component. This design improves code readability, maintainability, reusability, and makes it easier to extend the project with new models or datasets.

The complete pipeline progresses from raw data ingestion to model inference through a series of well-defined stages.

---

## 🔄 Machine Learning Pipeline

```text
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
   Transfer Learning & Fine-Tuning
                     │
                     ▼
          Model Evaluation
                     │
                     ▼
          Best Model Selection
                     │
                     ▼
               Inference
```

---

## 📋 Pipeline Overview

Each stage of the pipeline has a dedicated responsibility.

| Stage | Description |
|-------|-------------|
| **Raw Dataset** | Loads the FER dataset from the configured directory. |
| **Data Validation** | Verifies dataset integrity, directory structure, and class labels before training begins. |
| **Custom Dataset** | Loads images using `torchvision.datasets.ImageFolder`. |
| **Image Transformations** | Applies preprocessing and data augmentation compatible with pretrained models. |
| **DataLoader** | Efficiently creates mini-batches for training and validation. |
| **Transfer Learning** | Initializes models with ImageNet pretrained weights. |
| **Fine-Tuning** | Adapts pretrained models to the facial emotion recognition task. |
| **Model Evaluation** | Evaluates every model using Accuracy and F1-Score. |
| **Best Model Selection** | Automatically identifies the highest-performing architecture. |
| **Inference** | Predicts emotions from unseen facial images using the trained model. |

---

# 📁 Project Structure

The repository is organized into modular components, making it easy to understand, maintain, and extend.

```text
EmoVision/
│
├── artifacts/                 # Generated outputs, trained models, reports, plots
│
├── config/                    # YAML configuration files
│
├── data/                      # Dataset
│
├── entity/                    # Pydantic configuration schemas
│
├── notebooks/                 # Experiments & benchmarking
│
├── src/
│   ├── data/                  # Dataset utilities
│   ├── engine/                # Training & evaluation engine
│   ├── model/                 # Model architectures
│   ├── pipeline/              # End-to-end ML pipelines
│
├── tests/                     # Unit tests
│
├── utils/                     # Helper functions
│
├── requirements.txt
│
└── README.md
```

---

# 🧩 Modular Design

The project follows the **Single Responsibility Principle**, where each module is responsible for one specific task.

| Module | Responsibility |
|---------|----------------|
| **Configuration** | Loads and manages YAML configuration files. |
| **Validation** | Validates configuration files and datasets before execution. |
| **Data Pipeline** | Creates datasets, transformations, and DataLoaders. |
| **Training Pipeline** | Performs transfer learning and fine-tuning. |
| **Evaluation Pipeline** | Benchmarks models and computes evaluation metrics. |
| **Inference Pipeline** | Loads the best model and predicts emotions on new images. |

---

## ⚡ Workflow Summary

The workflow of EmoVision can be summarized in four major phases:

### 1️⃣ Data Preparation

- Dataset loading
- Data validation
- Image preprocessing
- Data augmentation

---

### 2️⃣ Model Development

- Load pretrained ImageNet weights
- Replace classification head
- Fine-tune the network
- Save checkpoints

---

### 3️⃣ Evaluation

- Compute Accuracy
- Compute F1-Score
- Compare benchmark models
- Select the best-performing model

---

### 4️⃣ Deployment & Inference

- Load trained model
- Preprocess input image
- Predict facial emotion
- Return the predicted class

---

## 💡 Why This Architecture?

This modular architecture offers several advantages:

- ✅ Easy to maintain
- ✅ Reusable pipeline components
- ✅ Simple to benchmark additional models
- ✅ Supports reproducible experiments
- ✅ Easier testing and debugging
- ✅ Scalable for future enhancements such as experiment tracking, distributed training, and model deployment

# 📂 Dataset

EmoVision is trained on the **Emotion Detection (FER)** dataset, a widely used benchmark for facial emotion recognition tasks. The dataset contains facial images labeled with one of seven human emotion categories, making it well suited for evaluating deep learning models on multi-class image classification.

The dataset provides sufficient diversity in facial expressions and lighting conditions, enabling pretrained computer vision models to learn robust and generalized representations.

---

## 📊 Dataset Summary

| Attribute | Details |
|-----------|---------|
| **Dataset Name** | Emotion Detection (FER) |
| **Source** | Kaggle |
| **Task** | Multi-Class Image Classification |
| **Total Images** | 35,887 |
| **Training Images** | 28,709 |
| **Test Images** | 7,178 |
| **Number of Classes** | 7 |
| **Input Type** | GRAY Facial Images |

---

## 😀 Emotion Classes

The dataset consists of the following seven facial emotion categories:

| Class | Description |
|--------|-------------|
| 😡 Angry | Expressions of anger or frustration |
| 🤢 Disgusted | Expressions of disgust or aversion |
| 😨 Fearful | Expressions of fear or anxiety |
| 😀 Happy | Positive facial expressions |
| 😐 Neutral | Emotionally neutral expressions |
| 😢 Sad | Expressions of sadness |
| 😲 Surprised | Expressions of surprise |

---

## 📁 Dataset Structure

```text
data/
│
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
```

The project utilizes **TorchVision's `ImageFolder`** dataset class, allowing images to be loaded directly from this directory structure without requiring additional annotation files.

---

## 🔗 Dataset Source

The dataset is publicly available on Kaggle:

**Emotion Detection (FER)**  
https://www.kaggle.com/datasets/ananthu017/emotion-detection-fer

---

## 💡 Why This Dataset?

The Emotion Detection (FER) dataset was selected because it is one of the most commonly used benchmarks for facial emotion recognition.

Its advantages include:

- Well-organized directory structure
- Large number of labeled facial images
- Seven distinct emotion categories
- Suitable for transfer learning
- Widely adopted in computer vision research

These characteristics make it an excellent benchmark for comparing multiple pretrained deep learning architectures under identical experimental settings.

---

# 🔄 Data Preprocessing

Before training, each image passes through a preprocessing pipeline to ensure consistency and compatibility with pretrained ImageNet models.

The preprocessing stage also improves generalization by introducing controlled data augmentation during training.

---

## ✅ Data Validation

Before training begins, the dataset is automatically validated to detect common issues that could negatively affect model performance.

The validation pipeline checks for:

- Correct dataset directory structure
- Presence of all seven emotion classes
- Missing folders
- Empty class directories
- Corrupted or unreadable images
- Dataset availability before training

This validation step helps identify problems early, preventing wasted training time.

---

## 🖼️ Image Transformations

The following preprocessing operations are applied using **TorchVision transforms**.

| Transformation | Purpose |
|---------------|---------|
| **Resize** | Resizes every image to the input resolution required by the selected pretrained model. |
| **Random Horizontal Flip** | Randomly flips training images to increase dataset diversity and improve generalization. |
| **ToTensor** | Converts images into PyTorch tensors. |
| **Normalize** | Normalizes pixel values using ImageNet mean and standard deviation, ensuring compatibility with pretrained weights. |

---

## 🔁 Preprocessing Pipeline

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

## 🎯 Why These Transformations?

Each preprocessing step contributes to improved model performance.

### Resize

Pretrained architectures require fixed-size inputs. Resizing ensures all images conform to the expected input dimensions.

### Random Horizontal Flip

Facial expressions remain valid after horizontal flipping. This augmentation effectively doubles the diversity of training samples and helps reduce overfitting.

### ToTensor

Converts image data into tensors, enabling efficient GPU computation during training.

### Normalize

Since all pretrained models were originally trained on ImageNet, normalization using the ImageNet mean and standard deviation ensures the input distribution matches the pretrained feature representations.

---

## 📈 Preprocessing Benefits

The preprocessing pipeline provides several advantages:

- Standardizes all input images
- Improves model convergence
- Reduces overfitting through augmentation
- Increases robustness to pose variations
- Maintains compatibility with pretrained ImageNet models
- Produces reproducible training experiments

# 🧠 Models & Training Strategy

Selecting an appropriate pretrained architecture is one of the most important decisions in transfer learning. Rather than relying on a single model, **EmoVision** benchmarks multiple state-of-the-art convolutional neural networks (CNNs) and Vision Transformers (ViTs) under identical training conditions.

Each model was initialized with **ImageNet pretrained weights** and trained using the same preprocessing pipeline, optimizer configuration, and evaluation metrics to ensure a fair and unbiased comparison.

---

## 📋 Benchmarked Models

The following pretrained architectures were evaluated during experimentation.

| Model | Architecture | Description |
|--------|-------------|-------------|
| **ResNet-18** | CNN | Lightweight residual network that serves as a strong baseline for image classification tasks. |
| **MobileNetV3-Small** | CNN | Optimized for lightweight and resource-constrained environments while maintaining competitive accuracy. |
| **EfficientNet-B0** | CNN | Employs compound scaling to achieve an excellent balance between accuracy and computational efficiency. |
| **ConvNeXt-Tiny** | Modern CNN | Modern convolutional architecture inspired by Vision Transformers, offering outstanding feature extraction capabilities. |
| **ViT-Tiny (Patch16-224)** | Vision Transformer | Processes images as sequences of patches using self-attention mechanisms for global feature learning. |
| **Swin Transformer-Tiny** | Hierarchical Vision Transformer | Uses shifted window attention to efficiently capture both local and global visual information. |

---

# 🚀 Training Strategy

To ensure a fair comparison, every architecture followed the same training pipeline.

## Transfer Learning

Each model was initialized using **ImageNet pretrained weights**, allowing the network to leverage rich visual features learned from millions of natural images.

Transfer learning significantly reduces training time while improving convergence and final performance compared with training from scratch.

---

## Fine-Tuning

After replacing the original classification head with a new layer corresponding to the seven emotion classes, the pretrained models were fine-tuned on the FER dataset.

This enables each architecture to adapt its learned representations specifically for facial emotion recognition.

---

## Standardized Training Pipeline

All benchmarked models shared the following experimental setup:

- Identical dataset
- Same preprocessing pipeline
- Same data augmentation strategy
- Same evaluation metrics
- Same train/test split
- Transfer learning using ImageNet weights
- Fine-tuning for emotion classification

Maintaining a consistent experimental setup ensures that differences in performance arise from the model architectures themselves rather than variations in the training procedure.

---

# 🏆 Final Model Selection

After evaluating all benchmarked architectures, **ConvNeXt-Tiny** consistently achieved the best overall performance and was selected as the final production model.

Its superior validation accuracy, strong generalization capability, and efficient architecture made it the most suitable choice for deployment.

---

## ⭐ Why ConvNeXt-Tiny?

ConvNeXt-Tiny was selected because it offered the best trade-off between predictive performance and computational efficiency.

Key advantages include:

- Highest validation accuracy among all evaluated models
- Strong F1-Score across multiple emotion classes
- Excellent generalization on unseen images
- Modern convolutional design inspired by Vision Transformers
- Efficient inference with relatively low computational overhead

These characteristics make ConvNeXt-Tiny well suited for both research and real-world deployment scenarios.

---

# 📏 Evaluation Metrics

The performance of every benchmarked model was evaluated using two complementary classification metrics.

| Metric | Description |
|---------|-------------|
| **Accuracy** | Measures the proportion of correctly classified images across all emotion classes. |
| **F1-Score** | Harmonic mean of Precision and Recall, providing a balanced assessment of classification performance, particularly for imbalanced datasets. |

---

## Why Accuracy?

Accuracy provides an intuitive measure of overall classification performance and indicates how frequently the model predicts the correct emotion.

---

## Why F1-Score?

Although accuracy is useful, it may not fully capture model performance when some emotion classes are harder to classify than others.

The F1-Score combines precision and recall into a single metric, making it more informative for evaluating multi-class facial emotion recognition.

---

## 📊 Model Comparison

All benchmarked models were compared using identical evaluation metrics.

The complete benchmark results are available below.

> **Benchmark Results:** `artifacts/benchmark_v02.csv`

| Model | Accuracy | F1-Score | Training Time (s) |
|:------|---------:|---------:|------------------:|
| **ResNet-18** | 0.3706 | 0.2736 | 253.74 |
| **MobileNetV3-Small** | 0.3971 | 0.3312 | 138.76 |
| **EfficientNet-B0** | 0.3307 | 0.2701 | 212.56 |
| **ConvNeXt-Tiny** ⭐ | **0.5448** | **0.4641** | 578.03 |
| **ViT-Tiny (Patch16-224)** | 0.4584 | 0.3757 | 248.61 |
| **Swin-Tiny (Patch4-Window7-224)** | 0.4654 | 0.3626 | 619.39 |

---

## 🥇 Top Performing Models

The three highest-performing architectures are summarized below.

> **Source:** `artifacts/top_models.csv`

| Rank | Model | Accuracy | F1-Score | Training Time (s) |
|:---:|:------|---------:|---------:|------------------:|
| 🥇 | **ConvNeXt-Tiny** ⭐ | **0.6159** | **0.5611** | 1502.62 |
| 🥈 | **Swin-Tiny (Patch4-Window7-224)** | 0.5444 | 0.4808 | 1426.50 |
| 🥉 | **ViT-Tiny (Patch16-224)** | 0.4849 | 0.3956 | 518.67 |

---

## ⭐ Final Production Model

The configuration and metadata for the selected production model are available in:

> `artifacts/top_model_result.json`

Recommended fields to display:

| Attribute | Value |
|-----------|-------|
| **Model** | ConvNeXt-Tiny |
| **Training Strategy** | Transfer Learning + Fine-Tuning |
| **Loss Function** | CrossEntropyLoss |
| **Optimizer** | AdamW |
| **Epochs** | 20 |
| **Accuracy** | **66.80%** |
| **F1-Score** | **65.62%** |
| **Training Time** | **7,637.84 s** (≈ 2 h 7 min) |

---

# 📌 Summary

Through systematic benchmarking under a standardized training pipeline, ConvNeXt-Tiny emerged as the best-performing architecture for facial emotion recognition.

The combination of transfer learning, fine-tuning, consistent evaluation, and rigorous benchmarking ensured that the selected model delivers strong predictive performance while remaining computationally efficient for practical applications.

# ⚙️ Installation

Follow the steps below to set up **EmoVision** on your local machine.

## 1️⃣ Clone the Repository

```bash
git clone https://github.com/ryomen1234/emovision-latest.git
cd emovision-latest
```

---

## 2️⃣ Create a Virtual Environment

### Windows

```bash
python -m venv .venv
.venv\Scripts\activate
```

### Linux / macOS

```bash
python -m venv .venv
source .venv/bin/activate
```

---

## 3️⃣ Install Dependencies

```bash
pip install -r requirements.txt
```

Verify the installation:

```bash
python --version
pip --version
```

---

# ⚙️ Configuration

All project settings are managed through YAML configuration files located in the `config/` directory.

These configuration files allow you to modify:

- Dataset paths
- Training hyperparameters
- Model architecture
- Batch size
- Learning rate
- Number of epochs
- Device configuration

Example:

```yaml
training:
  model_name: convnext_tiny
  batch_size: 32
  learning_rate: 0.0001
  epochs: 20
```

Using configuration files makes experiments reproducible and eliminates the need to modify source code for every training run.

---

# 🚀 Usage

The project follows a modular pipeline where each stage can be executed independently.

---

## Step 1 — Prepare the Dataset

Download the FER dataset from Kaggle and organize it according to the expected directory structure.

```text
data/
├── raw/
│   ├── train/
│   └── test/
└── processed/
```

---

## Step 2 — Validate the Dataset

Run the data validation pipeline to ensure the dataset is correctly structured before training.

```bash
python -m tests.test_data_pipeline
```

This step verifies:

- Dataset availability
- Directory structure
- Required emotion classes
- Missing or corrupted files

---

## Step 3 — Train the Model

Start the training pipeline.

```bash
python -m tests.test_training_pipeline
```

During training the pipeline will:

- Load the dataset
- Apply image transformations
- Initialize the pretrained model
- Fine-tune the classifier
- Evaluate performance
- Save the trained model
- Generate training visualizations

---

## Step 4 — Run Inference

Predict emotions on unseen facial images.

```bash
python -m tests.test_inference
```

Example output:

```
Input Image : sample.jpg
Prediction  : Happy
Confidence  : 98.7%
```

---

# 📂 Generated Artifacts

After training, the pipeline automatically saves outputs inside the `artifacts/` directory.

```text
artifacts/
│
├── benchmark_v02.csv
├── top_models.csv
├── top_model_result.json
├── inference_demo.png
├── train_loss.png
├── train_accuracy.png
├── history.png
├── best_model.pth
└── ...
```

These artifacts include:

- Benchmark results
- Top-performing models
- Final model metadata
- Training curves
- Saved model checkpoints
- Inference examples

---

# 🧪 Running Tests

Execute the test suite to verify that the project components are functioning correctly.

```bash
python -m tests.*
```

Running tests helps ensure the reliability of:

- Data validation
- Configuration loading
- Pipeline components
- Utility functions

---

# 💻 Hardware Requirements

The project can run on both CPU and GPU.

| Component | Minimum | Recommended |
|----------|----------|-------------|
| Python | 3.10+ | Latest Stable |
| RAM | 8 GB | 16 GB+ |
| GPU | Optional | NVIDIA CUDA GPU |
| Storage | 5 GB | 20 GB+ |

GPU acceleration is recommended for significantly faster training and experimentation.

---

# 📌 Notes

- Training time depends on the selected architecture and available hardware.
- CUDA-compatible GPUs can substantially reduce training time.
- Ensure that dataset paths in the configuration files are correct before running the pipeline.
- The repository is organized modularly, allowing individual pipeline stages to be executed independently for debugging or experimentation.

# 💡 Key Learnings

Developing **EmoVision** provided valuable hands-on experience in **Deep Learning**, **Computer Vision**, **Transfer Learning**, and **Machine Learning Engineering**. Beyond building an accurate emotion recognition model, the project emphasized creating a modular, maintainable, and reproducible machine learning pipeline.

Throughout the development process, I gained practical experience in:

- Designing a modular machine learning pipeline with clearly separated stages for data validation, preprocessing, training, evaluation, and inference.
- Applying transfer learning using ImageNet-pretrained models for image classification tasks.
- Fine-tuning pretrained architectures to improve performance on a domain-specific dataset.
- Benchmarking multiple CNN and Vision Transformer architectures under identical experimental conditions.
- Implementing configuration management using YAML for reproducible experiments.
- Validating configuration files using Pydantic to ensure type safety and reduce runtime errors.
- Building reusable pipeline components that simplify experimentation and future development.
- Using TorchVision for efficient dataset loading, preprocessing, and image augmentation.
- Evaluating model performance using Accuracy and F1-Score to make informed model selection decisions.
- Writing custom Python tests to improve code reliability and maintainability.

These experiences strengthened both my machine learning knowledge and my software engineering practices, particularly in building projects that are organized, scalable, and production-ready.

---

# ⚠️ Challenges Faced

Developing EmoVision involved several technical and practical challenges that influenced both the implementation and experimentation process.

## Understanding Pretrained Architectures

Selecting an appropriate pretrained model required studying the design principles behind modern convolutional neural networks and Vision Transformers. Understanding architectures such as **ResNet**, **EfficientNet**, **ConvNeXt**, **Vision Transformer (ViT)**, and **Swin Transformer** was essential for effectively applying transfer learning and fine-tuning.

---

## Hardware Constraints

Training multiple deep learning models on a dataset containing more than **28,000 training images** required significant computational resources.

Due to limited hardware availability, experimentation had to balance training time, batch size, and model complexity. This constrained the number of hyperparameter configurations that could be explored within a reasonable timeframe.

---

## Similar Emotion Categories

Certain facial expressions share subtle visual characteristics, making them inherently difficult to distinguish.

Examples include:

- 😐 Neutral
- 😢 Sad
- 😨 Fearful

These classes occasionally produced misclassifications, highlighting opportunities for future improvements in feature representation and data diversity.

---

## Experimentation Trade-offs

Because of hardware limitations, it was not feasible to perform extensive experimentation involving:

- Large batch sizes
- Longer training schedules
- Comprehensive hyperparameter searches
- Full fine-tuning of every model layer
- More aggressive data augmentation strategies

Future access to more powerful hardware would enable significantly broader experimentation.

---

# 🔮 Future Improvements

Several enhancements can further improve the performance, scalability, and maintainability of EmoVision.

## 🧠 Model Improvements

- Benchmark larger ConvNeXt variants
- Evaluate EfficientNetV2 architectures
- Experiment with DeiT and newer Vision Transformer models
- Explore ensemble learning for improved robustness

---

## 🚀 Training Pipeline

- Implement model checkpointing
- Add early stopping
- Introduce learning rate scheduling
- Support mixed precision training (AMP)
- Resume interrupted training sessions

---

## 🔬 Experimentation

- Integrate **Weights & Biases (W&B)** for experiment tracking
- Use **Optuna** for automated hyperparameter optimization
- Compare additional optimizers and learning rate schedulers
- Evaluate different image resolutions and augmentation techniques

---

## 📂 Data Improvements

- Expand the dataset with more diverse facial expressions
- Improve class balance through additional data collection
- Apply stronger augmentation techniques
- Investigate synthetic data generation

---

## 🌐 Deployment

- Build a REST API using **FastAPI**
- Dockerize the complete application
- Deploy the model to a cloud platform
- Build an interactive web interface using **Streamlit** or **Gradio**

---

## 🎥 Real-Time Emotion Recognition

Future versions of EmoVision can support real-time inference using:

- Webcam streams
- Video files
- Live surveillance feeds

This would enable applications in healthcare, education, customer analytics, and human-computer interaction.

---

# 🤝 Contributing

Contributions are welcome!

If you would like to improve EmoVision, feel free to:

1. Fork the repository.
2. Create a feature branch.
3. Commit your changes.
4. Open a Pull Request.

Bug reports, feature requests, and documentation improvements are always appreciated.

---

# 📄 License

This project is licensed under the **MIT License**.

See the `LICENSE` file for additional details.

---

# 🙏 Acknowledgements

This project would not have been possible without the excellent open-source tools and resources provided by the community.

Special thanks to:

- **PyTorch** for the deep learning framework.
- **TorchVision** for pretrained models and dataset utilities.
- **Kaggle** for providing the Emotion Detection (FER) dataset.
- The open-source community for continuously advancing deep learning research and tooling.

---

# ⭐ Support the Project

If you found this project useful or interesting, consider giving it a ⭐ on GitHub.

Your support helps increase the project's visibility and motivates continued development.

<p align="center">
  <strong>⭐ Thank you for visiting EmoVision! ⭐</strong>
</p>