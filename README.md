# 🎭 EmoVision

> **A Modular Deep Learning Pipeline for Facial Emotion Recognition using Transfer Learning**

<p align="center">

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![TorchVision](https://img.shields.io/badge/TorchVision-Computer%20Vision-EE4C2C?style=for-the-badge)
![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)
![Status](https://img.shields.io/badge/Status-Active-success?style=for-the-badge)

</p>

<p align="center">
    <img src="artifacts/plots/inference_demo.png" alt="Inference Demo" width="750">
</p>

<p align="center">
    <a href="#-quick-start"><strong>Quick Start</strong></a> •
    <a href="#-results"><strong>Results</strong></a> •
    <a href="#-documentation"><strong>Documentation</strong></a>
</p>

---

# 📖 Overview

**EmoVision** is a production-inspired deep learning project for **Facial Emotion Recognition (FER)** built with **PyTorch** and modern **Transfer Learning** techniques.

Instead of training a single model, the project benchmarks multiple state-of-the-art **Convolutional Neural Networks (CNNs)** and **Vision Transformers (ViTs)** under an identical training pipeline to identify the best-performing architecture.

The project emphasizes not only model performance but also **software engineering best practices**, including modular design, configuration-driven development, reproducible experimentation, and reusable deep learning pipelines.

---

# 🚀 What This Project Demonstrates

This repository is designed to showcase practical machine learning engineering skills commonly expected in industry.

- 🧩 Modular Deep Learning Pipeline
- 🧠 Transfer Learning & Fine-Tuning
- 🔍 Benchmarking Multiple Vision Models
- 📊 Model Evaluation & Comparison
- ⚙️ Configuration-Driven Development
- ✅ Dataset & Configuration Validation
- 📈 Training Visualization
- 🧪 Unit Testing
- ♻️ Reusable Pipeline Components
- 📁 Production-Style Project Organization

---

# ✨ Key Features

- Modular project architecture following separation of responsibilities
- Support for multiple pretrained CNN and Vision Transformer models
- Transfer Learning with ImageNet pretrained weights
- Fine-Tuning for Facial Emotion Recognition
- Automated model benchmarking pipeline
- YAML-based configuration management
- Pydantic configuration validation
- Dataset validation before training
- Training metric visualization
- End-to-end inference pipeline
- Easy integration of new models
- Reproducible experimentation

---

# 🧠 Emotion Classes

The trained model predicts one of the following facial expressions.

| 😀 Happy | 😢 Sad | 😡 Angry | 😨 Fearful | 😐 Neutral | 🤢 Disgusted | 😲 Surprised |
|:--------:|:------:|:--------:|:----------:|:----------:|:------------:|:------------:|

---

# 🛠️ Tech Stack

| Category | Technologies |
|-----------|--------------|
| **Programming Language** | Python |
| **Deep Learning Framework** | PyTorch, TorchVision |
| **Transfer Learning Models** | ResNet18, MobileNetV3, EfficientNet-B0, ConvNeXt-Tiny, ViT, Swin Transformer |
| **Configuration Management** | YAML |
| **Configuration Validation** | Pydantic |
| **Visualization** | Matplotlib |
| **Experimentation** | Jupyter Notebook |
| **Version Control** | Git & GitHub |

---

# 🎯 Project Goals

The primary objective of this project is to build a modular and reproducible deep learning pipeline while exploring modern computer vision architectures for Facial Emotion Recognition.

The project focuses on:

- Comparing multiple pretrained vision models
- Applying transfer learning and fine-tuning
- Building reusable pipeline components
- Maintaining reproducible experiments
- Organizing code using production-inspired software engineering practices

---

---

# 📊 Results

Multiple pretrained computer vision models were trained and evaluated using the same preprocessing pipeline, transfer learning strategy, optimizer, and evaluation metrics to ensure a fair comparison.

## 🏆 Benchmark Results

| Model | Accuracy | F1-Score | Training Time (s) |
|:------|---------:|---------:|------------------:|
| ResNet-18 | 0.3706 | 0.2736 | 253.74 |
| MobileNetV3-Small | 0.3971 | 0.3312 | 138.76 |
| EfficientNet-B0 | 0.3307 | 0.2701 | 212.56 |
| **ConvNeXt-Tiny ⭐** | **0.5448** | **0.4641** | **578.03** |
| ViT-Tiny (Patch16-224) | 0.4584 | 0.3757 | 248.61 |
| Swin-Tiny (Patch4-Window7-224) | 0.4654 | 0.3626 | 619.39 |

---

## 🥇 Top Performing Models

| Rank | Model | Accuracy | F1-Score |
|:---:|:------|---------:|---------:|
| 🥇 | **ConvNeXt-Tiny** | **66.80%** | **65.62%** |
| 🥈 | Swin Transformer-Tiny | 54.44% | 48.08% |
| 🥉 | ViT-Tiny | 48.49% | 39.56% |

---

## ⭐ Final Production Model

After benchmarking multiple CNN and Vision Transformer architectures, **ConvNeXt-Tiny** achieved the best overall performance and was selected as the final production model.

| Attribute | Value |
|-----------|-------|
| **Model** | ConvNeXt-Tiny |
| **Task** | Facial Emotion Recognition |
| **Training Strategy** | Transfer Learning + Fine-Tuning |
| **Loss Function** | CrossEntropyLoss |
| **Optimizer** | AdamW |
| **Epochs** | 20 |
| **Accuracy** | **66.80%** |
| **F1-Score** | **65.62%** |

> 📌 **Detailed benchmarking methodology, training strategy, and evaluation are available in the documentation.**

---

# 📂 Project Structure

```text
EmoVision/
│
├── artifacts/          # Trained models, plots and benchmark results
├── config/             # YAML configuration files
├── docs/               # Project documentation
├── notebooks/          # Research & experiments
├── src/
│   ├── data/
│   ├── engine/
│   ├── model/
│   ├── pipeline/
│   └── utils/
├── tests/              # Unit tests
├── requirements.txt
└── README.md
```

The project follows a **modular architecture**, making it easier to maintain, extend, and benchmark additional vision models without modifying the overall pipeline.

---

# ⚡ Quick Start

### 1️⃣ Clone the Repository

```bash
git clone https://github.com/ryomen1234/emovision-latest.git
cd emovision-latest
```

### 2️⃣ Install Dependencies

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# Linux / macOS
source .venv/bin/activate

pip install -r requirements.txt
```

### 3️⃣ Train the Model

```bash
python -m src.pipeline.main
```

> Adjust the command above if your training entry point differs (for example, a pipeline module or script).

---

# 🚀 Inference

Run emotion prediction on any image using the trained model.

### Command

```bash
python predict.py --image data/raw/test/angry/im1.png
```

### Example Output

```text
==================================================
Image      : data/raw/test/angry/im1.png
Prediction : Angry
Confidence : 97.37%
Inference  : 2529.66 ms
==================================================
```

### Features

- Predict emotion from a single image
- Displays prediction confidence
- Reports inference time
- Uses the best trained model automatically
- Simple command-line interface
---

---

# 📚 Documentation

Detailed implementation and design decisions have been moved to the **`docs/`** directory to keep this README concise and focused.

| Documentation | Description |
|---------------|-------------|
| 📐 [Project Architecture](docs/Project_Architecture.md) | End-to-end pipeline architecture, workflow, and modular design |
| 🧠 [Fine-Tuning](docs/Fine_Tuning.md) | Transfer learning strategy, fine-tuning workflow, and training approach |
| 🖼️ [Image Dataset Pipeline](docs/Image_Dataset_Pipeline.md) | Dataset organization, preprocessing pipeline, and data loading |
| 👁️ [Vision Models](docs/Vision_Models.md) | Overview and comparison of benchmarked CNNs and Vision Transformers |

---

# 🛣️ Roadmap

The project will continue evolving with additional MLOps and deployment capabilities.

### Model Improvements

- [ ] Benchmark newer ConvNeXt variants
- [ ] Evaluate EfficientNetV2 models
- [ ] Experiment with DeiT and other Vision Transformers
- [ ] Ensemble learning

### Training Pipeline

- [ ] Mixed Precision Training (AMP)
- [ ] Early Stopping
- [ ] Learning Rate Scheduling
- [ ] Resume Interrupted Training
- [ ] Automatic Checkpointing

---

# 💡 What I Learned

Building **EmoVision** strengthened my understanding of both **Deep Learning** and **Machine Learning Engineering**.

### Machine Learning

- Transfer Learning
- Fine-Tuning
- Vision Transformers
- CNN Architectures
- Model Benchmarking
- Performance Evaluation

### Software Engineering

- Modular Project Design
- Configuration-Driven Development
- Reusable Pipeline Components
- Project Organization
- Unit Testing
- Documentation

---

# 🤝 Contributing

Contributions are welcome.

If you would like to improve the project:

1. Fork the repository
2. Create a feature branch

```bash
git checkout -b feature/my-feature
```

3. Commit your changes

```bash
git commit -m "Add new feature"
```

4. Push your branch

```bash
git push origin feature/my-feature
```

5. Open a Pull Request

Please ensure that new code follows the existing project structure and includes appropriate documentation where necessary.

---

# 📄 License

This project is distributed under the **MIT License**.

See the [LICENSE](LICENSE) file for more information.

---

# 🙏 Acknowledgements

Special thanks to the open-source community and the tools that made this project possible.

- **PyTorch** — Deep Learning Framework
- **TorchVision** — Pretrained Vision Models & Dataset Utilities
- **Kaggle** — Emotion Detection (FER) Dataset
- The researchers behind **ResNet**, **EfficientNet**, **ConvNeXt**, **Vision Transformer**, and **Swin Transformer**

---

# ⭐ Support

If you found this project helpful or interesting, consider giving it a **⭐ Star** on GitHub.

It helps increase the visibility of the project and motivates future improvements.

---

<p align="center">

### Thanks for visiting EmoVision! 🎭

**If you like this project, don't forget to ⭐ star the repository.**

</p>

