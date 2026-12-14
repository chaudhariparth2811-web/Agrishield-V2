# AgriShield: Early Blight Detection in Crops

**AgriShield** is a B.Tech Computer Science & Engineering (CSE) deep learning web application built with **Python, Streamlit, TensorFlow/Keras (MobileNetV2 transfer learning), NumPy, and Pillow**. It provides rapid foliar screening for Tomato and Potato leaves across four classes from the **PlantVillage** dataset:

- **Potato Healthy** (`Potato___healthy`)
- **Potato Early Blight** (`Potato___Early_blight`)
- **Tomato Healthy** (`Tomato___healthy`)
- **Tomato Early Blight** (`Tomato___Early_blight`)

> **Transparency Principle:** AgriShield never fabricates evaluation metrics or simulates predictions. If a trained model is unavailable in `models/`, the UI disables predictions and shows clear setup instructions.

---

## Key Features

1. **Green & White Agriculture-Themed Responsive UI (`app.py`)**
   - Project homepage introduction and live model readiness indicator.
   - Upload `JPG`, `JPEG`, or `PNG` crop leaf images with instant image preview.
   - Real CNN prediction using a genuinely trained MobileNetV2 transfer learning model.
   - Confidence score, sorted 4-class probability distribution, and multi-tier uncertainty warnings for low-confidence or ambiguous inputs.
   - Agronomic disease overview, visual symptom checklist, prevention guidance, and general non-prescriptive action recommendations.
   - Dedicated **Methodology**, **Model Performance**, and **About & Setup Guide** tabs.
   - Legitimate PlantVillage demonstration samples (copied from the held-out test split when available).
2. **Reproducible ML Pipeline (`train_model.py` & `dataset_utils.py`)**
   - Deterministic stratified **70% Train / 15% Validation / 15% Independent Test** split.
   - Consistent `224x224` RGB + `mobilenet_v2.preprocess_input` (`[-1, 1]`) preprocessing shared across training and inference.
   - Balanced class weights to handle PlantVillage class imbalance (e.g., fewer `Potato Healthy` samples).
   - Two-stage transfer learning (frozen ImageNet backbone + optional top-layer fine-tuning with frozen BatchNorm), `EarlyStopping`, `ReduceLROnPlateau`, and `ModelCheckpoint`.
   - Automatic generation of `models/agrishield_mobilenetv2.keras`, `models/class_labels.json`, `models/metrics.json`, `models/training_history.png`, and `models/confusion_matrix.png`.
3. **Google Colab Training Notebook (`notebooks/AgriShield_Colab_Training.ipynb`)**
   - Run training on a free Colab T4 GPU and download `agrishield_models.zip` directly into `models/`.

---

## Project Structure

```text
AgriShield/
├── app.py                              # Streamlit web application
├── config.py                           # Paths, canonical class names, thresholds
├── dataset_utils.py                    # PlantVillage downloader, validator, 70/15/15 splitter
├── disease_info.py                     # Symptoms, prevention, and action guidance
├── predict.py                          # Preprocessing, model loading, inference & uncertainty
├── train_model.py                      # MobileNetV2 training & independent test evaluation
├── requirements.txt                    # Python dependencies
├── README.md                           # Project documentation
├── .streamlit/
│   └── config.toml                     # Streamlit green & white theme configuration
├── notebooks/
│   └── AgriShield_Colab_Training.ipynb # Google Colab GPU training notebook
├── models/                             # Saved model, class_labels.json, metrics, plots
├── dataset/                            # raw/, train/, val/, test/ splits
├── assets/
│   └── samples/                        # Held-out PlantVillage demo images + manifest.json
└── tests/                              # Automated pytest test suite
```

---

## Obtaining the PlantVillage Dataset

AgriShield targets the 4 Tomato/Potato Early Blight & Healthy folders from the open-access **PlantVillage** dataset (Hughes & Salathé):

- **Option 1 — Automated Downloader (Official PlantVillage GitHub):**
  Fetches `Potato___Early_blight`, `Potato___healthy`, `Tomato___Early_blight`, and `Tomato___healthy` from [`spMohanty/PlantVillage-Dataset`](https://github.com/spMohanty/PlantVillage-Dataset) (`raw/color/`) and creates stratified splits:
  ```powershell
  python dataset_utils.py --download --split --export-samples
  ```
- **Option 2 — Manual Download (Kaggle / Mendeley Data):**
  1. Download PlantVillage from [Kaggle](https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset) or [Mendeley Data](https://data.mendeley.com/datasets/tywbtsjrjv/1).
  2. Place the 4 class folders inside `dataset/raw/`:
     - `dataset/raw/Potato___Early_blight/`
     - `dataset/raw/Potato___healthy/`
     - `dataset/raw/Tomato___Early_blight/`
     - `dataset/raw/Tomato___healthy/`
  3. Create stratified splits and export held-out demo samples:
     ```powershell
     python dataset_utils.py --split --export-samples
     ```

---

## Local Setup & Execution (Windows PowerShell)

1. **Create and activate a virtual environment:**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

2. **Install dependencies:**
   ```powershell
   pip install -r requirements.txt
   ```

3. **Prepare the dataset & train the model locally** *(or skip to Step 4 if using Google Colab)*:
   ```powershell
   python dataset_utils.py --download --split --export-samples
   python train_model.py
   ```
   *(Optional quick run with fewer epochs: `python train_model.py --epochs 8 --fine-tune-epochs 4`)*

4. **Using Google Colab instead of local CPU training:**
   - Open `notebooks/AgriShield_Colab_Training.ipynb` in Google Colab with **T4 GPU** enabled.
   - Run all cells and download `agrishield_models.zip`.
   - Extract the files into `AgriShield/models/` so `agrishield_mobilenetv2.keras`, `class_labels.json`, `metrics.json`, `training_history.png`, and `confusion_matrix.png` sit inside `models/`.

5. **Run automated tests:**
   ```powershell
   pytest -v
   ```

6. **Launch the Streamlit web application:**
   ```powershell
   streamlit run app.py
   ```
   Open the local URL shown in your terminal (typically `http://localhost:8501`).

---

## Disclaimer

AgriShield is built for academic demonstration and preliminary leaf screening. Predictions should be cross-checked visually and confirmed by a qualified agronomist or local agricultural extension service before applying chemical treatments.
