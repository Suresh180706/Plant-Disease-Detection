# Plant Disease Detection

## Project Overview
A deep learning-based project that identifies plant leaf diseases (and healthy leaves) across 39 classes using a Convolutional Neural Network (CNN) trained on `Plant_leave_diseases_dataset_with_augmentation`.

## Why Healthy Leaves Previously Failed & How It Was Solved
1. **Background Bias in PlantVillage**: Most dataset images are photographed on uniform gray studio backgrounds. A small 3-layer CNN trained from scratch at 128×128 (`results_verified/best_custom_cnn.pth`) memorized studio background brightness (causing real-world white/sky-background healthy leaves to be misclassified as `Blueberry___healthy` or `Background_without_leaves`).
2. **Class Imbalance**: Majority classes (e.g., `Soybean___healthy` with 5,090 images) overwhelmed 1,000-image healthy classes (`Grape___healthy`, `Potato___healthy`, etc.).
3. **Fixes Implemented**:
   - **Pretrained CNN Backbone (`model.py`)**: Upgraded default architecture to `efficientnet_b0` at 224×224 resolution with ImageNet normalization (while keeping `PlantDiseaseCNN` for legacy checkpoint compatibility).
   - **Synthetic Background-Swap Augmentation (`augmentations.py`)**: During training, leaf foregrounds are blended onto white, sky-gradient, blurred foliage/soil, and neutral backgrounds (`RandomBackgroundSwap`), alongside `RandomResizedCrop`, rotation, perspective, color jitter, blur, and random erasing.
   - **Class-Balanced Loss (`train.py`)**: Inverse square-root class weighting with label smoothing (`0.05`) and `AdamW` + cosine annealing LR schedule.
   - **Portable Dataset Resolution (`dataset_utils.py`)**: Uses `dataset_splits_portable.json` mapped to `dataset/Plant_leave_diseases_dataset_with_augmentation`.

## Model Performance (`results_improved/best_improved_cnn.pth`)
- **Test Accuracy (9,217 images)**: 99.78%
- **Healthy Classes Accuracy (12 healthy classes)**: 99.93%
- **Macro F1-score**: 99.75%
- **Weighted F1-score**: 99.78%
- **Real-World Healthy Leaf Evaluation (`real_world_dataset/`)**: Improved from 0/11 (0.00%) exact and 2/11 healthy-status to 5/11 (45.45%) exact species+healthy and 9/11 (81.82%) healthy-status, plus 3/3 on `comparison_images/` and >90% `Apple___healthy` confidence across all brightness/contrast levels in `test_brightness.py`.

## Project Structure
- `model.py` — `build_model`, `load_model_from_checkpoint`, and legacy `PlantDiseaseCNN`
- `augmentations.py` — `RandomBackgroundSwap` and train/eval transforms
- `dataset_utils.py` — Portable split loader and `PlantDataset`
- `train.py` — Training script (saves checkpoints, curves, and history to `results_improved/`)
- `evaluate.py` — Full test set evaluation and confusion matrix generation
- `evaluate_real_world.py` — Held-out real-world healthy leaf evaluation (`--tta` supported)
- `predict_external_image.py` — Single-image CLI prediction
- `compare_apple_images.py` & `test_brightness.py` — Domain-shift diagnostic scripts
- `results_improved/` — Trained `efficientnet_b0` checkpoint and evaluation artifacts
- `dataset_splits_portable.json` — Portable train/val/test split definitions

## Usage

### Train
```bash
python train.py
```

### Evaluate on Test Set
```bash
python evaluate.py
```

### Evaluate on Real-World Healthy Leaves
```bash
python evaluate_real_world.py --tta
```

### Predict on an External Image
```bash
python predict_external_image.py "test_images/apple_healthy.JPG"
```

## Note
This project is developed for educational purposes. Predictions should be verified before making agricultural decisions.
