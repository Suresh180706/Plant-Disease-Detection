# Plant Disease Detection and Pesticide Recommendation

## Project Overview
A deep learning-based project that identifies plant leaf diseases
using a Convolutional Neural Network (CNN).

## Model Architecture
- Custom CNN
- PyTorch
- 39 disease classes
- Image size: 128 × 128

## Technologies Used
- Python
- PyTorch
- Torchvision
- NumPy
- Pandas
- Matplotlib
- Scikit-learn

## Model Performance
- Test Accuracy: 93.14%
- Macro F1-score: 92.01%
- Weighted F1-score: 93.12%

## Project Structure
- model.py
- train.py
- evaluate.py
- predict_external_image.py
- results_verified/
- similarity_check/
- dataset_splits_portable.json

## Installation

1. Clone the repository.
2. Create a virtual environment.
3. Install dependencies:

   pip install -r requirements.txt

4. Install PyTorch and Torchvision using:
   https://pytorch.org/get-started/locally/

5. Download and extract the dataset into the project folder.

## Dataset
The dataset contains 39 plant disease classes.
Dataset files are not included in this repository.

## Prediction
Run:

python predict_external_image.py "path/to/leaf_image.jpg"

## Model Results
The trained model checkpoint and evaluation results
are available in results_verified/.

## Note
This project is developed for educational purposes.
Predictions should be verified before making agricultural decisions.