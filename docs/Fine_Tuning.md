# Fine-Tuning Pretrained Vision Models

## **Overview**

Training deep neural networks from scratch requires large datasets, significant computational resources, and long training times. Instead, EmoVision uses **transfer learning**, starting from ImageNet-pretrained models and fine-tuning them for facial emotion recognition.

These pretrained models already capture general visual features such as edges, textures, and shapes. Fine-tuning adapts this knowledge to facial expressions, enabling faster convergence and better performance on a relatively smaller dataset.

---

## **The Problem**

Training vision models from scratch presents several challenges:

- Large labeled datasets are required.
- Training is computationally expensive.
- Convergence takes significantly longer.
- Models are more prone to overfitting on smaller datasets.
- Comparing multiple architectures becomes time-consuming and resource-intensive.

For a project focused on benchmarking modern architectures, training every model from scratch would be inefficient and impractical.

---

## **The Solution**

EmoVision adopts a **transfer learning** approach by initializing every architecture with **ImageNet-pretrained weights**.

Instead of learning visual representations from scratch, each model:

- Starts with pretrained ImageNet features.
- Replaces the original ImageNet classification head.
- Fine-tunes the network on the FER dataset.
- Evaluates performance using a standardized training pipeline.

This approach significantly reduces training time while producing stronger feature representations and enabling fair comparisons across different architectures.

---

## **How It Works**

### **1. Initialize a Pretrained Model**

Each architecture is loaded with weights pretrained on the ImageNet dataset.

These pretrained weights already capture useful visual patterns, allowing the model to focus on learning facial emotions rather than basic image features.

---

### **2. Replace the Classification Head**

ImageNet models are designed to classify **1,000 object categories**.

For facial emotion recognition, the final classification layer is replaced with a new **7-class output layer**.

The model predicts the following emotion classes:

- Angry
- Disgusted
- Fearful
- Happy
- Neutral
- Sad
- Surprised

Only the classification head is replaced, while the pretrained feature extractor is retained.

---

### **3. Fine-Tune the Model**

Each architecture follows the same training workflow.

```mermaid
flowchart TD
    A[Load Pretrained Model]
    B[Load ImageNet Weights]
    C[Replace Classification Head]
    D[Train on FER Dataset]
    E[Fine-Tune Model Parameters]
    F[Evaluate Performance]
    G[Save Best Model]

    A --> B
    B --> C
    C --> D
    D --> E
    E --> F
    F --> G
```

This standardized workflow ensures that every architecture is trained under identical conditions.

---

### **4. Apply a Unified Training Strategy**

Every benchmarked model follows the same high-level procedure:

1. Initialize with ImageNet pretrained weights.
2. Replace the original classification head.
3. Train using the FER dataset.
4. Validate model performance.
5. Save the best-performing model and evaluation metrics.

Keeping the training strategy consistent ensures that benchmark differences reflect the model architecture rather than variations in the training process.

---

### **5. Supported Architectures**

The training pipeline is model-agnostic and supports multiple pretrained architectures.

| Architecture | Family |
|--------------|--------|
| ResNet-18 | CNN |
| MobileNetV3-Small | CNN |
| EfficientNet-B0 | CNN |
| ConvNeXt-Tiny | Modern CNN |
| ViT-Tiny | Vision Transformer |
| Swin-Tiny | Hierarchical Vision Transformer |

New architectures can be integrated with minimal modifications to the training pipeline.

---

### **6. Standardized Benchmarking**

To ensure fair comparisons, every model is trained using the same experimental setup.

The following components remain constant:

- Dataset
- Image preprocessing pipeline
- Data augmentation strategy
- Optimizer configuration
- Number of training epochs
- Evaluation metrics

This unified pipeline produces reliable and reproducible benchmark results.

---

### **7. Why Fine-Tuning Instead of Feature Extraction?**

Instead of freezing the pretrained backbone and training only the classifier, EmoVision fine-tunes the model parameters on the facial emotion dataset.

Fine-tuning enables the network to adapt its learned visual representations, improving its ability to distinguish subtle facial expressions such as **Neutral**, **Sad**, and **Fearful**.

---

## **Use Cases**

### **Train on Small Datasets**

Leverage pretrained ImageNet features to achieve strong performance without requiring massive labeled datasets.

---

### **Benchmark Multiple Architectures**

Evaluate CNNs and Vision Transformers under a unified training pipeline for fair and reproducible comparisons.

---

### **Extend to New Vision Models**

Integrate newly released pretrained architectures into the existing pipeline with minimal code changes, enabling rapid experimentation and future model upgrades.