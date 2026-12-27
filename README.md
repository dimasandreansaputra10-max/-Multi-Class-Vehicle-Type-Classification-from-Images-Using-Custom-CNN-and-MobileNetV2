# 🚦 TransitVision AI

**Deep Learning-Based Vehicle Type Classification from Images: Custom CNN vs MobileNetV2**

![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Deep%20Learning-orange?logo=tensorflow&logoColor=white)
![Keras](https://img.shields.io/badge/Keras-API-red?logo=keras&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Web%20App-ff4b4b?logo=streamlit&logoColor=white)
![Kaggle](https://img.shields.io/badge/Kaggle-Vehicle%20Images-20beff?logo=kaggle&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-yellow)

![Test Accuracy](https://img.shields.io/badge/Test%20Accuracy-98.78%25-brightgreen)
![Models](https://img.shields.io/badge/Models-2-blue)
![Classes](https://img.shields.io/badge/Classes-7-purple)
![Dataset](https://img.shields.io/badge/Dataset-5%2C446%20Images-blueviolet)

[**Open the live demo**](https://transitvision-ai.streamlit.app)

---

## 📋 Table of Contents

- [Overview](#-overview)
- [Dataset](#-dataset)
- [Data Preprocessing](#-data-preprocessing)
- [Models Architecture](#-models-architecture)
- [Performance Comparison](#-performance-comparison)
- [Detailed Per-Class Performance](#-detailed-per-class-performance)
- [Error Analysis](#-error-analysis)
- [Key Features](#-key-features)
- [Installation](#-installation)
- [Usage](#-usage)
- [Live Demo](#-live-demo)
- [Project Structure](#-project-structure)
- [Technologies Used](#-technologies-used)
- [Limitations and Future Improvements](#-limitations-and-future-improvements)
- [References](#-references)
- [License](#-license)
- [Contact](#-contact)

---

## 🎯 Overview

TransitVision AI is a web application that recognizes the type of a vehicle from a photo. A user uploads an image (or takes one with the camera), and the app returns the predicted class, the model's confidence, and the top three candidates.

The project compares two deep learning approaches on the same data:

1. **Custom CNN**, a small network built and trained from scratch (baseline).
2. **MobileNetV2**, an ImageNet-pretrained network adapted with transfer learning and fine-tuning.

The goal is to show how much a pretrained model helps when the dataset is only a few thousand images, and to wrap the best model in a usable web interface.

### 🎓 Academic Context

- **Developer:** Dimas Andrean Saputra
- **Student ID (NIM):** 202510370110157
- **Course:** Pembelajaran Mesin (Machine Learning)
- **Institution:** Universitas Muhammadiyah Malang
- **Project Type:** Final Exam (Ujian Akhir) 2026
- **Theme:** Transportation
- **Data Type:** Image

### ✨ Project Highlights

- Two deep learning models: Custom CNN and MobileNetV2.
- Seven vehicle classes: auto rickshaw, bicycle, car, motorcycle, plane, ship, train.
- Duplicate images removed (MD5 hash) before splitting, to avoid data leakage.
- Stratified 70 / 15 / 15 split with a fixed random seed (42).
- Best held-out test accuracy of **98.78%** (MobileNetV2) against **79.37%** for the Custom CNN.
- Streamlit interface with model selection, camera input, top-3 predictions, and a model analytics page.

> TransitVision AI is a student project for 7 vehicle categories. It is not a general-purpose vehicle recognition system.

---

## 📊 Dataset

| Attribute | Description |
|---|---|
| Dataset | Vehicle Image Classification |
| Source | [Kaggle: mohamedmaher5/vehicle-classification](https://www.kaggle.com/datasets/mohamedmaher5/vehicle-classification) |
| Original image files | 5,587 (790 to 800 per class) |
| Unique images after duplicate removal | 5,446 |
| Classes | 7 |
| Format | JPEG (.jpg) |
| Model input size | 224 x 224 x 3 |
| License | CC0 |

**Classes:** Auto Rickshaws, Bikes, Cars, Motorcycles, Planes, Ships, Trains.

### Class Distribution

After removing duplicates and splitting (70 / 15 / 15):

| Class | Training | Validation | Testing | Total |
|---|---:|---:|---:|---:|
| Auto Rickshaws | 481 | 103 | 104 | 688 |
| Bikes | 555 | 119 | 119 | 793 |
| Cars | 548 | 117 | 118 | 783 |
| Motorcycles | 560 | 120 | 120 | 800 |
| Planes | 550 | 118 | 118 | 786 |
| Ships | 559 | 120 | 120 | 799 |
| Trains | 557 | 120 | 120 | 797 |
| **Total** | **3,810** | **817** | **819** | **5,446** |

Auto Rickshaws lost the most images to duplicate removal (800 files down to 688 unique images) and is now the smallest class. The classes are slightly imbalanced but close enough that no resampling or class weighting was applied.

---

## ⚙️ Data Preprocessing

```
Kaggle Vehicle Dataset (5,587 files)
        ↓
Duplicate removal (MD5 hash of file content): 141 duplicates removed → 5,446 unique images
        ↓
Stratified split per class (70 / 15 / 15, seed = 42)
        ↓
Resize to 224 x 224, RGB
        ↓
Augmentation (training only) + model-specific scaling
        ↓
Training / Validation / Held-out Testing
```

### Augmentation

Augmentation layers are part of the model and are active only during training:

| Transformation | Setting |
|---|---|
| Random horizontal flip | on |
| Random rotation | 0.08 |
| Random zoom | 0.15 |
| Random contrast | 0.15 |
| Random brightness | 0.15 |

### Input Scaling

| Model | Scaling |
|---|---|
| Custom CNN | Rescaling to [0, 1] |
| MobileNetV2 | `preprocess_input` (scaling to [-1, 1]) |

Because both models contain their own scaling, the web app sends raw pixel values (0 to 255) and the models handle the rest.

---

## 🏗️ Models Architecture

### 1. Custom CNN

A baseline network trained from scratch with 423,655 parameters.

```
Input (224 x 224 x 3)
   ↓
Augmentation → Rescaling (1/255)
   ↓
[Conv2D(32)  → BatchNorm → ReLU → MaxPool]
[Conv2D(64)  → BatchNorm → ReLU → MaxPool]
[Conv2D(128) → BatchNorm → ReLU → MaxPool]
[Conv2D(256) → BatchNorm → ReLU → MaxPool]
   ↓
GlobalAveragePooling2D → Dropout(0.4)
   ↓
Dense(128, ReLU) → Dropout(0.3)
   ↓
Dense(7, Softmax)
```

**Training configuration:** Adam (learning rate 0.001), categorical cross-entropy, batch size 32, up to 30 epochs, EarlyStopping (patience 6), ReduceLROnPlateau, best checkpoint by validation accuracy.

### 2. MobileNetV2

An ImageNet-pretrained network (2,266,951 parameters in total) trained in two stages.

```
Input (224 x 224 x 3)
   ↓
Augmentation → MobileNetV2 preprocess_input
   ↓
MobileNetV2 (ImageNet weights, include_top=False)
   ↓
GlobalAveragePooling2D → Dropout(0.3)
   ↓
Dense(7, Softmax)
```

**Stage 1 (feature extraction):** backbone frozen, Adam (learning rate 0.001), up to 10 epochs, EarlyStopping (patience 4).

**Stage 2 (fine-tuning):** last 30 backbone layers unfrozen, Adam (learning rate 0.00001), up to 15 epochs, EarlyStopping (patience 5), best checkpoint by validation accuracy.

---

## 📈 Performance Comparison

Both models are evaluated on the same held-out test set of **819 images**.

| Model | Test Accuracy | Precision (macro) | Recall (macro) | F1-Score (macro) |
|---|---:|---:|---:|---:|
| Custom CNN | 79.37% | 80.01% | 78.95% | 79.00% |
| **MobileNetV2** | **98.78%** | **98.82%** | **98.71%** | **98.75%** |

![Model comparison](results/model_comparison.png)

### Computational Efficiency

| Model | Parameters | Inference (ms/image) | Saved Model Size (MiB) |
|---|---:|---:|---:|
| Custom CNN | 423,655 | 4.09 | 4.95 |
| MobileNetV2 | 2,266,951 | 4.31 | 20.97 |

Inference time is the average per image during batched prediction on the 819 test images (Google Colab T4 GPU), including data loading and resizing. It is not a guaranteed single-image or webcam latency. Model size is the saved `.keras` file, not runtime memory.

The Custom CNN is about four times smaller and its measured inference time is close to MobileNetV2's, but its accuracy is almost 19.4 percentage points lower. MobileNetV2 offers the better trade-off here.

### Training Curves

| Custom CNN | MobileNetV2 |
|---|---|
| ![CNN curves](results/training_curves_custom_cnn.png) | ![MobileNetV2 curves](results/training_curves_mobilenetv2.png) |

### Why MobileNetV2 Performs Better

- It starts from features learned on ImageNet, so edges, textures, and shapes are already known. The Custom CNN has to learn all of this from roughly 5 thousand images.
- Two-stage training adapts the pretrained features gently: first the new classifier, then the top layers with a very small learning rate.
- Both models use the same split, the same augmentation, and the same input size, so the gap mostly reflects pretrained knowledge and not data differences.

---

## 🎯 Detailed Per-Class Performance

### Custom CNN

| Class | Precision | Recall | F1-Score | Support |
|---|---:|---:|---:|---:|
| Auto Rickshaws | 0.7763 | 0.5673 | 0.6556 | 104 |
| Bikes | 0.9904 | 0.8655 | 0.9238 | 119 |
| Cars | 0.7603 | 0.7797 | 0.7699 | 118 |
| Motorcycles | 0.7951 | 0.8083 | 0.8017 | 120 |
| Planes | 0.8333 | 0.8475 | 0.8403 | 118 |
| Ships | 0.7097 | 0.9167 | 0.8000 | 120 |
| Trains | 0.7355 | 0.7417 | 0.7386 | 120 |
| **Macro average** | **0.8001** | **0.7895** | **0.7900** | **819** |

### MobileNetV2

| Class | Precision | Recall | F1-Score | Support |
|---|---:|---:|---:|---:|
| Auto Rickshaws | 1.0000 | 0.9519 | 0.9754 | 104 |
| Bikes | 1.0000 | 1.0000 | 1.0000 | 119 |
| Cars | 0.9669 | 0.9915 | 0.9791 | 118 |
| Motorcycles | 0.9833 | 0.9833 | 0.9833 | 120 |
| Planes | 1.0000 | 0.9831 | 0.9915 | 118 |
| Ships | 0.9836 | 1.0000 | 0.9917 | 120 |
| Trains | 0.9836 | 1.0000 | 0.9917 | 120 |
| **Macro average** | **0.9882** | **0.9871** | **0.9875** | **819** |

Full reports: [results/](results/) (`classification_report_*.csv`).

---

## 🔍 Error Analysis

| Model | Correct | Incorrect |
|---|---:|---:|
| Custom CNN | 650 | 169 |
| **MobileNetV2** | **809** | **10** |

### Custom CNN

- **Auto Rickshaws** is the weakest class: 59 of 104 images were recognized (recall 0.57). The errors went mostly to Cars (20) and Trains (11).
- **Planes, Ships, and Trains** are confused with each other: 14 planes and 14 trains were predicted as Ships, and 7 trains as Planes. As a result Ships has the lowest precision (0.71) even though its recall is high (0.92).
- **Bikes** are often recognized (103 of 119), but 13 were predicted as Motorcycles.
- Cars (92 of 118) and Motorcycles (97 of 120) are in the middle.

These classes share visual context (sky, sea, rails, roads), and a small network trained from scratch on roughly 3,800 training images probably relies on coarse cues such as background and overall shape. This explanation was not tested directly, so it remains a hypothesis.

![Custom CNN confusion matrix](results/confusion_matrix_custom_cnn.png)

### MobileNetV2

Only 10 of 819 test images were wrong:

- Auto Rickshaws: 5 errors (3 predicted as Cars, 1 as Motorcycles, 1 as Trains).
- Planes: 2 errors (both predicted as Ships).
- Motorcycles: 2 errors (1 predicted as Cars, 1 as Trains).
- Cars: 1 error (predicted as Motorcycles).
- Bikes, Ships, and Trains: every test image was recognized (recall 1.00).

Auto Rickshaws is still the hardest class for MobileNetV2, which fits its smaller number of unique training images and its visual similarity to small enclosed cars.

![MobileNetV2 confusion matrix](results/confusion_matrix_mobilenetv2.png)

### Note on the very high accuracy

Exact duplicate images were removed before the split. Near-duplicates (the same photo resized or slightly edited) are not detected by an MD5 hash, so a small amount of leakage between splits cannot be ruled out. The test images are also cleaner than typical street photos, so real-world accuracy may be lower.

---

## 🧩 Key Features

- Upload an image, use the camera, or pick a sample image.
- Choose between MobileNetV2 and the Custom CNN.
- Top-3 predictions with confidence bars and a low-confidence warning.
- Model Analytics tab with the comparison table, charts, training curves, and confusion matrices.
- Responsive layout with a themed header.

---

## 🛠️ Installation

```bash
# 1. Clone the repository
git clone https://github.com/dimasandreansaputra10-max/transitvision-ai.git
cd transitvision-ai

# 2. Create and activate a virtual environment (Windows)
python -m venv .venv
.venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt
```

Python 3.11 or 3.12 is recommended (the pinned Keras 3.15.1 requires Python 3.11 or newer). The models were trained with TensorFlow 2.22.0 and Keras 3.15.1.

---

## 🚀 Usage

```bash
streamlit run app.py
```

Open `http://localhost:8501`, choose a model, and upload a vehicle image.

To retrain the models, open the notebook in `notebooks/` in Google Colab (GPU runtime), run all cells, and copy the generated `.keras` files into `models/`.

---

## 🌐 Live Demo

**Streamlit Community Cloud:** https://transitvision-ai.streamlit.app

---

## 📁 Project Structure

```
transitvision-ai/
├── .streamlit/
│   └── config.toml
├── assets/
│   └── sample_images/
├── models/
│   ├── custom_cnn.keras
│   ├── mobilenetv2_final.keras
│   └── class_names.json
├── notebooks/
│   └── transitvision.ipynb
├── results/
│   ├── model_comparison.csv
│   ├── model_comparison.png
│   ├── classification_report_*.csv
│   ├── confusion_matrix_*.png
│   └── training_curves_*.png
├── utils/
│   └── inference.py
├── .gitignore
├── LICENSE
├── README.md
├── app.py
└── requirements.txt
```

---

## 💻 Technologies Used

Python, TensorFlow / Keras, NumPy, pandas, scikit-learn, Matplotlib, Pillow, Streamlit, Google Colab, Kaggle, GitHub.

---

## 🔮 Limitations and Future Improvements

- Only 7 classes. Buses, trucks, and other vehicles are not recognized and will be forced into one of the 7 classes.
- Near-duplicate detection (perceptual hashing) would give a stricter test split.
- Neural network training is not fully deterministic. Re-running the notebook gives slightly different numbers, so the reported results come from the saved models in `models/`.
- Try other backbones (EfficientNet, ResNet) and compare training time and size.
- Evaluate on photos taken outside the dataset to measure real-world performance.
- Add object detection so that scenes with several vehicles can be handled.

---

## 📚 References

- Sandler, M. et al. (2018). *MobileNetV2: Inverted Residuals and Linear Bottlenecks.* CVPR.
- Dataset: Mohamed Maher, [Vehicle Image Classification](https://www.kaggle.com/datasets/mohamedmaher5/vehicle-classification), Kaggle.
- TensorFlow and Keras documentation. Streamlit documentation.

---

## 📄 License

Released under the [MIT License](LICENSE). The dataset follows its own license (CC0) on Kaggle.

---

## 📬 Contact

**Dimas Andrean Saputra**, Informatics Engineering, Universitas Muhammadiyah Malang.
GitHub: [@dimasandreansaputra10-max](https://github.com/dimasandreansaputra10-max)
