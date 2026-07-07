# TV Show Transition Detection using Machine Learning

This repository contains the source code of my bachelor's thesis focused on detecting transitions between television programs in IPTV broadcasts using machine learning and multimodal feature extraction.

The system combines visual and audio features extracted from video segments and evaluates several classical machine learning models for binary classification of program transitions.

> **Note**
> The original project was developed using an internal ModernTV dataset, which cannot be publicly distributed. This repository therefore contains only example CSV files demonstrating the expected input format.

---

## Features

- Dataset preparation and train/test split
- Visual feature extraction
- Audio feature extraction
- Multimodal feature fusion (177 features)
- Comparison of multiple machine learning models:
  - Logistic Regression
  - Random Forest
  - Gradient Boosting
  - XGBoost
- Evaluation using Precision, Recall and F1-score

---

## Technologies

- Python
- NumPy
- pandas
- OpenCV
- scikit-learn
- XGBoost

---

## Installation

Python 3.8 or newer is recommended.

Install all required dependencies:

```bash
pip install -r requirements.txt
```

Some scripts also require **FFmpeg** to be installed and available in the system PATH.

---

## Project Structure

```
sort/
    Dataset preparation

extract/
    Feature extraction

model/
    Model training and evaluation

requirements.txt
README.md
```

---

## Pipeline

The project is divided into three stages.

### 1. Dataset Preparation (`sort`)

Prepares the dataset before feature extraction.

- `sort.py`
  - Splits `samples.csv` into training and testing sets according to `splits.json`.
- `fix_paths.py`
  - Converts file paths to match the execution environment.

Outputs:

- `train.csv`
- `test.csv`

---

### 2. Feature Extraction (`extract`)

Extracts visual and audio features from video segments.

Available scripts:

- `extract_video.py`
  - HSV histograms
  - Frame difference features

- `extract_audio.py`
  - Zero Crossing Rate
  - RMS Energy
  - Spectral Centroid
  - Frequency band energies

- `extract_full.py`
  - Combines both modalities into a 177-dimensional feature vector.
  - Supports class balancing through negative class downsampling.

Outputs:

- `train_features.npz`
- `test_features.npz`

---

### 3. Model Training (`model`)

Trains and evaluates machine learning classifiers.

Implemented models:

- Logistic Regression
- Random Forest
- Gradient Boosting
- XGBoost

The script automatically:

- trains all models,
- evaluates them,
- selects the best-performing model,
- saves it as `best_model.pkl`,
- exports evaluation metrics into `results.json`.

---

## Results

The best performance was achieved using **XGBoost** trained on multimodal features.

The project demonstrates that combining audio and visual information provides better performance than using either modality independently.

---

## Limitations

This repository contains only demonstration input files.

The original IPTV recordings and metadata belong to ModernTV.

Some scripts may require path adjustments before execution on another machine.

---

## Thesis

The complete bachelor's thesis is available here:

[Bachelor's Thesis (PDF)](docs/bachelors_thesis.pdf)

---

## Author

**Miroslav Sekerka**

Bachelor's thesis  
Faculty of Applied Informatics  
Tomas Bata University in Zlín