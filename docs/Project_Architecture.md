Project Architecture
Overview

The EmoVision project is designed as a modular deep learning pipeline where each stage has a single responsibility. Rather than implementing the entire workflow in a single training script, the project separates data validation, preprocessing, model training, evaluation, and inference into independent modules.

This architecture improves code readability, maintainability, and extensibility while making it easier to benchmark different computer vision models under a common training pipeline.

Pipeline Overview

                    Raw Dataset
                         │
                         ▼
                Dataset Validation
                         │
                         ▼
                 Image Preprocessing
                         │
                         ▼
              PyTorch Dataset (ImageFolder)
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
                     Inference

Pipeline Components
1. Dataset Validation

Before training begins, the dataset is validated to ensure that the expected directory structure and emotion classes are present. This step helps identify missing folders or invalid datasets before computationally expensive training starts.

Responsibilities

Validate dataset path
Verify train/test folders
Check all seven emotion classes
Detect missing or empty directories

2. Image Preprocessing

Images are transformed into a format suitable for pretrained ImageNet models. Training images also undergo lightweight data augmentation to improve generalization.

Typical preprocessing includes:

Resize
Random Horizontal Flip
Tensor conversion
ImageNet normalization

3. Dataset & DataLoader

The project uses TorchVision's ImageFolder dataset to automatically map directory names to class labels.

DataLoader is responsible for:

Efficient mini-batch loading
Data shuffling during training
Parallel data loading
Memory-efficient iteration

4. Model Training

The training stage initializes a pretrained vision model, replaces the classification head for the seven emotion classes, and fine-tunes the network using transfer learning.

This implementation allows multiple architectures to share the same training pipeline, making benchmarking straightforward.

5. Model Evaluation

Each trained model is evaluated using the same validation dataset and metrics.

The evaluation stage records:

Accuracy
F1-Score
Training time

Using identical evaluation criteria ensures a fair comparison across all benchmarked models.

6. Best Model Selection

After benchmarking, the model with the strongest validation performance is selected as the production model.

Its metadata, checkpoints, and evaluation results are stored as project artifacts for later inference.

7. Inference

The inference pipeline loads the selected model and predicts the emotion of previously unseen facial images.

This stage is independent of training, allowing the trained model to be deployed without retraining.

Project Structure

src/
├── data/          # Dataset loading and preprocessing
├── engine/        # Training and evaluation logic
├── model/         # Model initialization
├── pipeline/      # End-to-end workflow
├── utils/         # Shared helper functions
└── ...

Each module focuses on a single responsibility, making the codebase easier to understand, test, and extend.

Why This Architecture?

The project follows a modular architecture instead of a monolithic training script for several reasons:

Maintainability – Individual components can be modified without affecting the rest of the pipeline.
Reusability – The same preprocessing and training logic can be reused across different models.
Scalability – New pretrained architectures can be benchmarked with minimal code changes.
Experimentation – Configuration-driven design simplifies testing different training settings.
Testing – Independent modules are easier to validate through unit tests.