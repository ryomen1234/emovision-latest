# Vision Models

## **Overview**

The **Vision Models** module benchmarks multiple pretrained computer vision architectures to identify the most suitable model for facial emotion recognition. Every model is trained under the same experimental conditions, ensuring that performance differences reflect the strengths of each architecture rather than differences in the training pipeline.

---

## **The Problem**

Selecting the right deep learning architecture is one of the biggest challenges in computer vision projects.

Without a standardized benchmarking process:

- Different models are trained under different settings.
- Performance comparisons become unreliable.
- Improvements may come from the training pipeline rather than the architecture itself.
- Selecting a production model becomes a trial-and-error process.
- Computational efficiency is often overlooked in favor of accuracy alone.

For a production-ready facial emotion recognition system, benchmarking must be **fair, repeatable, and reproducible**.

---

## **The Solution**

EmoVision introduces a **standardized benchmarking framework** that evaluates multiple pretrained vision architectures using the exact same experimental setup.

Each candidate model shares:

- The same dataset
- The same train/test split
- The same preprocessing pipeline
- The same data augmentation strategy
- The same optimizer
- The same number of training epochs
- The same evaluation metrics

By keeping every component constant, performance differences primarily reflect the strengths and limitations of each architecture.

The framework also considers **predictive performance** and **computational efficiency**, making production model selection more reliable.

---

## **How It Works**

### **1. Select Candidate Architectures**

The benchmark includes a diverse set of pretrained CNN and Transformer-based models.

| Model | Architecture Type |
|-------|-------------------|
| ResNet-18 | Convolutional Neural Network (CNN) |
| MobileNetV3-Small | Lightweight CNN |
| EfficientNet-B0 | Efficient CNN |
| ConvNeXt-Tiny | Modern CNN |
| ViT-Tiny | Vision Transformer |
| Swin-Tiny | Hierarchical Vision Transformer |

---

### **2. Standardize the Training Pipeline**

Every architecture follows the exact same workflow.

```mermaid
flowchart TD
    A[Dataset]
    B[Image Preprocessing]
    C[Data Augmentation]
    D[Load Pretrained Model]
    E[Fine-Tuning]
    F[Validation]
    G[Performance Evaluation]
    H[Benchmark Comparison]

    A --> B
    B --> C
    C --> D
    D --> E
    E --> F
    F --> G
    G --> H
```

This ensures that every model is evaluated under identical conditions.

---

### **3. Evaluate Each Model**

Each architecture is evaluated using the same metrics:

- **Accuracy**
- **F1-Score**
- **Training Time**

Together, these metrics measure both prediction quality and computational efficiency.

---

### **4. Compare Benchmark Results**

The benchmark results are collected and compared to identify the strongest candidate.

#### **Initial Benchmark**

| Model | Accuracy | F1-Score | Training Time (s) |
|-------|---------:|---------:|------------------:|
| ResNet-18 | 0.3706 | 0.2736 | 253.74 |
| MobileNetV3-Small | 0.3971 | 0.3312 | 138.76 |
| EfficientNet-B0 | 0.3307 | 0.2701 | 212.56 |
| **ConvNeXt-Tiny ⭐** | **0.5448** | **0.4641** | 578.03 |
| ViT-Tiny | 0.4584 | 0.3757 | 248.61 |
| Swin-Tiny | 0.4654 | 0.3626 | 619.39 |

---

#### **Final Benchmark**

| Rank | Model | Accuracy | F1-Score | Training Time (s) |
|:---:|-------|---------:|---------:|------------------:|
| 🥇 | **ConvNeXt-Tiny ⭐** | **0.6159** | **0.5611** | 1502.62 |
| 🥈 | Swin-Tiny | 0.5444 | 0.4808 | 1426.50 |
| 🥉 | ViT-Tiny | 0.4849 | 0.3956 | 518.67 |

---

### **5. Select the Production Model**

After benchmarking every architecture, **ConvNeXt-Tiny** was selected as the production model because it provided the best balance between predictive performance and computational efficiency.

Its key advantages include:

- Highest validation performance
- Strong feature extraction capabilities
- Better generalization on unseen facial images
- Modern CNN architecture with efficient inference
- Seamless integration into the existing training pipeline

---

### **6. Key Takeaways**

The benchmarking process provided several important insights:

- Pretrained models significantly outperform training from scratch.
- Different architectures learn facial representations with varying effectiveness.
- Standardized experiments produce reliable and reproducible comparisons.
- Production model selection should consider both predictive performance and computational efficiency instead of accuracy alone.

---

## **Use Cases**

### **Benchmark New Architectures**

Evaluate newly released CNN or Vision Transformer models using the same experimental pipeline for fair comparisons.

---

### **Select a Production Model**

Compare multiple architectures to choose the model that offers the best balance between prediction quality and inference efficiency.

---

### **Reproduce Research Experiments**

Run consistent experiments across different architectures to validate research findings and compare new model designs under identical conditions.