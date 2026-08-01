# Project Architecture

## **Overview**

The **Project Architecture** organizes the EmoVision workflow into modular components, where each stage is responsible for a single task. This separation improves readability, maintainability, and extensibility while enabling multiple vision models to share the same training and evaluation pipeline.

---

## **The Problem**

Building an entire deep learning workflow inside a single training script creates several challenges:

- Data preparation and model logic become tightly coupled.
- Updating one stage can unintentionally affect others.
- Reusing components across experiments is difficult.
- Benchmarking multiple architectures requires duplicated code.
- Testing and debugging become more complex as the project grows.

A modular architecture is essential for developing a scalable and maintainable deep learning project.

---

## **The Solution**

EmoVision adopts a **modular pipeline architecture** where each component has a single responsibility.

The workflow is divided into independent modules responsible for:

- Dataset validation
- Image preprocessing
- Dataset and DataLoader creation
- Model initialization
- Transfer learning and fine-tuning
- Model evaluation
- Inference

This separation allows components to evolve independently while maintaining a consistent end-to-end training pipeline.

---

## **How It Works**

### **1. End-to-End Pipeline**

The complete workflow is shown below.

```mermaid
flowchart TD
    A[Raw Dataset]
    B[Dataset Validation]
    C[Image Preprocessing]
    D[PyTorch Dataset (ImageFolder)]
    E[DataLoader]
    F[Transfer Learning & Fine-Tuning]
    G[Model Evaluation]
    H[Inference]

    A --> B
    B --> C
    C --> D
    D --> E
    E --> F
    F --> G
    G --> H
```

Each stage performs a dedicated task before passing its output to the next component.

---

### **2. Dataset Validation**

The pipeline begins by validating the dataset before training starts.

**Responsibilities**

- Validate dataset path
- Verify `train/` and `test/` directories
- Ensure all seven emotion classes are present
- Detect missing or empty folders

Early validation prevents training failures caused by invalid datasets.

---

### **3. Image Preprocessing**

Images are transformed into a format compatible with pretrained ImageNet models.

The preprocessing pipeline includes:

- Resize
- Random Horizontal Flip
- Tensor conversion
- ImageNet normalization

Training and evaluation use consistent preprocessing to ensure fair benchmarking.

---

### **4. Dataset & DataLoader**

The project uses TorchVision's **ImageFolder** dataset to automatically map folder names to class labels.

The **DataLoader** is responsible for:

- Mini-batch generation
- Dataset shuffling
- Parallel data loading
- Efficient memory utilization

This separation keeps data preparation independent from model training.

---

### **5. Model Training**

The training module initializes a pretrained vision model and replaces its classification head with a seven-class output layer.

Using a shared training pipeline allows multiple architectures to be benchmarked without changing the surrounding workflow.

---

### **6. Model Evaluation**

Each trained model is evaluated using the same validation dataset and evaluation metrics.

The recorded metrics include:

- Accuracy
- F1-Score
- Training Time

Using identical evaluation criteria ensures reliable comparisons between architectures.

---

### **7. Best Model Selection**

After benchmarking, the highest-performing model is selected for production.

The pipeline stores:

- Trained model checkpoints
- Evaluation metrics
- Model metadata

These artifacts are reused during inference without requiring retraining.

---

### **8. Inference**

The inference module loads the selected production model and predicts emotions for previously unseen facial images.

Because inference is separated from training, the deployed model can be used independently without executing the training pipeline again.

---

### **9. Project Structure**

The source code is organized into focused modules.

```text
src/
├── data/          # Dataset loading and preprocessing
├── engine/        # Training and evaluation logic
├── model/         # Model initialization
├── pipeline/      # End-to-end workflow
├── utils/         # Shared helper functions
└── ...
```

Each directory has a well-defined responsibility, making the project easier to navigate, maintain, and extend.

---

### **10. Design Principles**

The architecture follows several key design principles:

- **Modularity** – Each component has a single responsibility.
- **Maintainability** – Changes to one module have minimal impact on others.
- **Reusability** – Shared components can be reused across different experiments.
- **Scalability** – New pretrained architectures can be integrated with minimal code changes.
- **Configurability** – Training behavior can be adjusted without modifying core logic.
- **Testability** – Independent modules simplify unit testing and debugging.

---

## **Use Cases**

### **Benchmark Multiple Models**

Reuse the same training pipeline to evaluate different CNN and Vision Transformer architectures under identical conditions.

---

### **Extend the Training Pipeline**

Add new preprocessing steps, datasets, or pretrained models without modifying unrelated components.

---

### **Deploy for Inference**

Load the best-performing model independently for prediction without rerunning the training pipeline.