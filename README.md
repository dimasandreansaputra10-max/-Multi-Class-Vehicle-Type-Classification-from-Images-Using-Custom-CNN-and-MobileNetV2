# 🚦 TransitVision AI

**Deep Learning-Based Vehicle Type Classification from Images: Custom CNN, MobileNetV2, and VGG16**

![Python](https://img.shields.io/badge/Python-3.12-blue?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Deep%20Learning-orange?logo=tensorflow&logoColor=white)
![Keras](https://img.shields.io/badge/Keras-API-red?logo=keras&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Web%20App-ff4b4b?logo=streamlit&logoColor=white)
![Kaggle](https://img.shields.io/badge/Kaggle-Vehicle%20Images-20beff?logo=kaggle&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-yellow)

![Best Test Accuracy](https://img.shields.io/badge/Best%20Test%20Accuracy-98.05%25-brightgreen)
![Models](https://img.shields.io/badge/Models-3-blue)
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

TransitVision AI is a web application that recognizes the type of a vehicle from a photo. A user uploads an image (or takes one with the camera, or picks a sample), chooses one of three models, and the app returns the predicted class, the model's confidence, and the top three candidates.

The project compares three deep learning approaches on exactly the same data split:

1. **Custom CNN**, a small network built and trained from scratch (baseline).
2. **MobileNetV2**, an ImageNet-pretrained network adapted with transfer learning and fine-tuning.
3. **VGG16**, a larger ImageNet-pretrained network adapted the same way.

The goal is to show how much a pretrained model helps when the dataset is only a few thousand images, and how the two pretrained architectures compare in accuracy, size, and speed.

### 🎓 Academic Context

- **Developer:** Dimas Andrean Saputra
- **Student ID (NIM):** 202510370110157
- **Course:** Pembelajaran Mesin (Machine Learning)
- **Institution:** Universitas Muhammadiyah Malang
- **Project Type:** Final Exam (Ujian Akhir) 2026
- **Theme:** Transportation
- **Data Type:** Image

### ✨ Project Highlights

- Three deep learning models: Custom CNN, MobileNetV2, and VGG16.
- Seven vehicle classes: auto rickshaw, bicycle, car, motorcycle, plane, ship, train.
- Duplicate images removed (MD5 hash) before splitting, to avoid data leakage.
- Stratified 70 / 15 / 15 split with a fixed random seed (42). The list of files in each split is stored in [`results/split_manifest.csv`](results/split_manifest.csv), so all three models are evaluated on the same 819 test images.
- Best held-out test accuracy of **98.05%** (MobileNetV2), followed by VGG16 (97.80%) and the Custom CNN (78.88%).
- Streamlit interface with model selection, camera input, sample images, top-3 predictions, and a model analytics page.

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

Augmentation layers are part of each model and are active only during training:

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
| VGG16 | `preprocess_input` (RGB to BGR and channel mean subtraction) |

Because every model contains its own scaling, the web app sends raw pixel values (0 to 255) and the models handle the rest.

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

### 3. VGG16

A deeper ImageNet-pretrained network (14,848,839 parameters in total) trained in two stages.

```
Input (224 x 224 x 3)
   ↓
Augmentation → VGG16 preprocess_input
   ↓
VGG16 (ImageNet weights, include_top=False)
   ↓
GlobalAveragePooling2D
   ↓
Dense(256, ReLU) → BatchNorm → Dropout(0.4)
   ↓
Dense(7, Softmax)
```

**Stage 1 (feature extraction):** backbone frozen, Adam (learning rate 0.001), up to 8 epochs, EarlyStopping (patience 3).

**Stage 2 (fine-tuning):** the last convolutional block (`block5`) unfrozen, Adam (learning rate 0.00001), up to 10 epochs, EarlyStopping (patience 4). The full training run took about 9.3 minutes on a Google Colab T4 GPU.

---

## 📈 Performance Comparison

All models are evaluated on the same held-out test set of **819 images**.

| Model | Test Accuracy | Precision (macro) | Recall (macro) | F1-Score (macro) |
|---|---:|---:|---:|---:|
| Custom CNN | 78.88% | 80.50% | 78.61% | 78.53% |
| **MobileNetV2** | **98.05%** | **98.05%** | **98.00%** | **98.01%** |
| VGG16 | 97.80% | 97.74% | 97.80% | 97.75% |

![Model comparison](results/model_comparison.png)

### Computational Efficiency

| Model | Parameters | Inference (ms/image) | Saved Model Size (MiB) |
|---|---:|---:|---:|
| Custom CNN | 423,655 | 5.64 | 4.95 |
| MobileNetV2 | 2,266,951 | 7.64 | 20.97 |
| VGG16 | 14,848,839 | 9.99 | 56.75 |

Inference time is the average per image during batched prediction on the 819 test images (Google Colab T4 GPU), including data loading and resizing. It is not a guaranteed single-image or webcam latency. Model size is the saved `.keras` file, not runtime memory.

### Training Curves

| Custom CNN | MobileNetV2 | VGG16 |
|---|---|---|
| ![CNN curves](results/training_curves_custom_cnn.png) | ![MobileNetV2 curves](results/training_curves_mobilenetv2.png) | ![VGG16 curves](results/training_curves_vgg16.png) |

### Discussion

- **Pretrained models clearly beat the baseline.** The two ImageNet models are about 19 percentage points more accurate than the Custom CNN. They start from features learned on ImageNet (edges, textures, shapes), while the Custom CNN has to learn everything from roughly 3,800 training images.
- **MobileNetV2 and VGG16 are practically tied.** MobileNetV2 classified 803 of 819 test images correctly and VGG16 801, a difference of two images. This is a single run on one split, so the gap is within what random variation could produce and should not be read as a real ranking.
- **MobileNetV2 is the better engineering choice.** It has about 6.5 times fewer parameters than VGG16, a saved file about 2.7 times smaller, and a lower measured inference time, for the same level of accuracy. It is therefore the default model in the web app.
- **The Custom CNN is the smallest and fastest,** but its accuracy is far lower, so it is only useful as a baseline.

---

## 🎯 Detailed Per-Class Performance

### Custom CNN

| Class | Precision | Recall | F1-Score | Support |
|---|---:|---:|---:|---:|
| Auto Rickshaws | 0.8148 | 0.6346 | 0.7135 | 104 |
| Bikes | 0.9821 | 0.9244 | 0.9524 | 119 |
| Cars | 0.7600 | 0.6441 | 0.6972 | 118 |
| Motorcycles | 0.8627 | 0.7333 | 0.7928 | 120 |
| Planes | 0.6250 | 0.9746 | 0.7616 | 118 |
| Ships | 0.8000 | 0.9333 | 0.8615 | 120 |
| Trains | 0.7900 | 0.6583 | 0.7182 | 120 |
| **Macro average** | **0.8050** | **0.7861** | **0.7853** | **819** |

### MobileNetV2

| Class | Precision | Recall | F1-Score | Support |
|---|---:|---:|---:|---:|
| Auto Rickshaws | 0.9802 | 0.9519 | 0.9659 | 104 |
| Bikes | 0.9917 | 1.0000 | 0.9958 | 119 |
| Cars | 0.9504 | 0.9746 | 0.9623 | 118 |
| Motorcycles | 0.9914 | 0.9583 | 0.9746 | 120 |
| Planes | 0.9832 | 0.9915 | 0.9873 | 118 |
| Ships | 0.9917 | 1.0000 | 0.9959 | 120 |
| Trains | 0.9752 | 0.9833 | 0.9793 | 120 |
| **Macro average** | **0.9805** | **0.9800** | **0.9801** | **819** |

### VGG16

| Class | Precision | Recall | F1-Score | Support |
|---|---:|---:|---:|---:|
| Auto Rickshaws | 0.9273 | 0.9808 | 0.9533 | 104 |
| Bikes | 0.9835 | 1.0000 | 0.9917 | 119 |
| Cars | 0.9732 | 0.9237 | 0.9478 | 118 |
| Motorcycles | 0.9915 | 0.9750 | 0.9832 | 120 |
| Planes | 0.9915 | 0.9915 | 0.9915 | 118 |
| Ships | 0.9917 | 1.0000 | 0.9959 | 120 |
| Trains | 0.9832 | 0.9750 | 0.9791 | 120 |
| **Macro average** | **0.9774** | **0.9780** | **0.9775** | **819** |

Full reports: [results/](results/) (`classification_report_*.csv`).

---

## 🔍 Error Analysis

| Model | Correct | Incorrect |
|---|---:|---:|
| Custom CNN | 646 | 173 |
| **MobileNetV2** | **803** | **16** |
| VGG16 | 801 | 18 |

### Custom CNN

- **Auto Rickshaws, Cars, and Trains are the weakest classes** (recall 0.63, 0.64, and 0.66).
- Auto Rickshaws were mostly confused with Cars (15) and Planes (15). Cars were spread over Planes (11), Auto Rickshaws (10), Trains (10), and Motorcycles (8).
- Trains were predicted as Planes (21) and Ships (17). The model also over-predicts Planes: its recall is high (0.97) but its precision is only 0.63, because 69 images of other classes were labelled as planes.
- Bikes (recall 0.92), Ships (0.93), and Planes (0.97) are recognized well.

The classes that get mixed up share visual context (sky, sea, rails, roads). A small network trained from scratch on roughly 3,800 images probably relies on coarse cues such as background and overall shape. This explanation was not tested directly, so it remains a hypothesis.

![Custom CNN confusion matrix](results/confusion_matrix_custom_cnn.png)

### MobileNetV2

Only 16 of 819 test images were wrong:

- Auto Rickshaws: 5 errors (all predicted as Cars).
- Motorcycles: 5 errors (2 as Planes, 1 each as Auto Rickshaws, Cars, and Trains).
- Cars: 3 errors (2 as Trains, 1 as Motorcycles).
- Trains: 2 errors, Planes: 1 error.
- Bikes and Ships: every test image was recognized (recall 1.00).

![MobileNetV2 confusion matrix](results/confusion_matrix_mobilenetv2.png)

### VGG16

Only 18 of 819 test images were wrong:

- Cars: 9 errors (7 predicted as Auto Rickshaws, 1 as Motorcycles, 1 as Trains).
- Motorcycles: 3 errors, Trains: 3 errors.
- Auto Rickshaws: 2 errors (both predicted as Cars).
- Planes: 1 error.
- Bikes and Ships: every test image was recognized (recall 1.00).

![VGG16 confusion matrix](results/confusion_matrix_vgg16.png)

### Patterns across models

The **Auto Rickshaw / Car** pair is the most persistent confusion: it is the largest error source for MobileNetV2 (5 Auto Rickshaws predicted as Cars) and VGG16 (7 Cars predicted as Auto Rickshaws), and it also appears in the Custom CNN. Both are small enclosed vehicles, and Auto Rickshaws is the smallest class after duplicate removal. **Bikes and Ships** are the easiest classes for the pretrained models.

### Note on the very high accuracy

Exact duplicate images were removed before the split. Near-duplicates (the same photo resized or slightly edited) are not detected by an MD5 hash, so a small amount of leakage between splits cannot be ruled out. The test images are also cleaner than typical street photos, so real-world accuracy may be lower.

---

## 🧩 Key Features

- Upload an image, use the camera, or pick a sample image.
- Choose between MobileNetV2, VGG16, and the Custom CNN. Only the selected model is loaded into memory.
- Top-3 predictions with confidence bars and a low-confidence warning.
- Model Analytics tab with the comparison table, charts, training curves, and confusion matrices.
- Responsive layout with a themed header.

---

## 🛠️ Installation

```bash
# 1. Clone the repository
git clone https://github.com/dimasandreansaputra10-max/-Multi-Class-Vehicle-Type-Classification-from-Images-Using-Custom-CNN-and-MobileNetV2.git
cd ./-Multi-Class-Vehicle-Type-Classification-from-Images-Using-Custom-CNN-and-MobileNetV2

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
│   ├── vgg16_final.keras
│   └── class_names.json
├── notebooks/
│   └── transitvision.ipynb
├── results/
│   ├── model_comparison.csv
│   ├── model_comparison.png
│   ├── split_manifest.csv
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
- Neural network training is not fully deterministic. Re-running the notebook gives slightly different numbers, so the reported results come from the saved models in `models/`. Repeating the experiment with several random seeds would show whether the MobileNetV2 / VGG16 gap is real.
- Try other backbones (EfficientNet, ResNet) and compare training time and size.
- Evaluate on photos taken outside the dataset to measure real-world performance.
- Add object detection so that scenes with several vehicles can be handled.

---

## 📚 References

- Sandler, M. et al. (2018). *MobileNetV2: Inverted Residuals and Linear Bottlenecks.* CVPR.
- Simonyan, K. and Zisserman, A. (2015). *Very Deep Convolutional Networks for Large-Scale Image Recognition.* ICLR.
- Dataset: Mohamed Maher, [Vehicle Image Classification](https://www.kaggle.com/datasets/mohamedmaher5/vehicle-classification), Kaggle.
- TensorFlow and Keras documentation. Streamlit documentation.

---

## 📄 License

Released under the [MIT License](LICENSE). The dataset follows its own license (CC0) on Kaggle.

---

## 📬 Contact

**Dimas Andrean Saputra**, Informatics Engineering, Universitas Muhammadiyah Malang.
GitHub: [@dimasandreansaputra10-max](https://github.com/dimasandreansaputra10-max)
