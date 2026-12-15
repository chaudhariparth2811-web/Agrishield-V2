# AgriShield v2.0: Multi-Crop & Multi-Disease AI Detection System

**AgriShield v2.0** is an offline-capable B.Tech Computer Science & Engineering (CSE) deep learning web application built with **Python, Streamlit, TensorFlow/Keras (MobileNetV2 transfer learning), NumPy, Pillow, ImageHash, and ReportLab**. It expands the Version 1.0 Tomato/Potato Early Blight prototype (`D:\AgriShield_V1_Backup`) into a **12-crop, 46-class** foliar disease screening and agronomic decision-support platform.

> **Transparency Principle:** AgriShield never fabricates metrics or simulates predictions. Independent unseen test performance, PlantDoc real-world domain-shift results, and per-category limitations are reported directly from verified artifacts in `models/v2/`.

---

## Supported Crops & Categories (12 Crops, 46 Classes)

| Crop | Classes | Count |
|---|---|---:|
| **Apple** | Healthy, Apple Scab, Black Rot, Cedar Apple Rust | 4 |
| **Banana** | Healthy, Sigatoka *(Black/Yellow Sigatoka consolidated)* | 2 |
| **Cotton** | Healthy, Bacterial Blight, Leaf Curl Disease | 3 |
| **Grape** | Healthy, Black Rot, Esca, Leaf Blight | 4 |
| **Maize** | Healthy, Common Rust, Northern Leaf Blight, Gray Leaf Spot | 4 |
| **Pepper** | Healthy, Bacterial Spot | 2 |
| **Potato** | Healthy, Early Blight, Late Blight | 3 |
| **Rice** | Healthy, Bacterial Leaf Blight, Brown Spot, Leaf Blast | 4 |
| **Soybean** | Healthy, Bacterial Blight, Rust | 3 |
| **Sugarcane** | Healthy, Mosaic Disease, Red Rot *(leaf/midrib screening)*, Rust | 4 |
| **Tomato** | Healthy, Bacterial Spot, Early Blight, Late Blight, Leaf Mold, Mosaic Virus, Septoria Leaf Spot, Spider Mite Damage, Target Spot, Yellow Leaf Curl Virus | 10 |
| **Wheat** | Healthy, Brown Rust, Yellow Rust | 3 |

---

## Key Verified Results (Version 2.0)

- **Curated Dataset:** `46,969` raw valid images cleaned (`4` corrupt, `807` exact duplicates, `854` near-duplicates removed) -> **`19,663`** curated images (`13,817` train / `2,998` validation / `2,848` unseen test).
- **V2 Model (`MobileNetV2`, `24.65 MB`):**
  - **Unseen Test Accuracy:** **92.13%** (`2,848` test images across 46 classes, 12 crops)
  - **Macro F1:** **91.72%** | **Weighted F1:** **92.08%** | **Test Loss:** `0.2609`
  - **Single-Image CPU Inference Latency:** `3,386.13 ms` (measured standalone via eager forward pass on Intel Core Ultra 5 135U CPU)
  - **External Real-World Domain Test (`PlantDoc`, 185 images / 21 classes):** `13.51%` accuracy (`15.92%` Macro F1), documenting studio-to-field domain shift.
- **V1 Historical Baseline (Preserved in `models/v1/`, `D:\AgriShield`, & `D:\AgriShield_V1_Backup`):** `98.93%` test accuracy on 4 Tomato/Potato classes (`3,743` images).

---

## Project Architecture

```text
AgriShield_V2/
├── app.py                              # Multi-crop Streamlit responsive web UI
├── config.py                           # V1/V2 paths, 46-class taxonomy, OOD thresholds
├── dataset_registry.py                 # 10-source provenance registry, disk checks, resumable download
├── dataset_utils.py                    # Ingestion, SHA-256 & pHash deduplication, grouped 70/15/15 split
├── image_validation.py                 # File security, blur/brightness/foliage gate, OOD entropy rejection
├── model_registry.py                   # V1 & V2 artifact validation and version registry
├── predict.py                          # Architecture-matched preprocessing, inference & mismatch handling
├── train_model.py                      # Hardware check, 2-stage transfer learning, checkpoints
├── evaluate_model.py                   # Unseen test, crop-wise, latency & PlantDoc evaluation
├── disease_info.py                     # Unified offline agronomic knowledge interface
├── recommendation_engine.py            # Treatment, healthy care, and inconclusive advice engine
├── report_generator.py                 # Offline ReportLab A4 PDF diagnosis & inconclusive reports
├── knowledge_base/                     # Modular 46-class ICAR/extension records & references
├── documentation/                      # Project report, UML/DFD diagrams, installation & user manual
├── notebooks/                          # V1 & V2 Google Colab T4 GPU training notebooks
├── models/
│   ├── v1/                             # Preserved V1 4-class prototype artifacts
│   └── v2/                             # V2 46-class model, metrics, confusion matrix & metadata
├── assets/samples/                     # 46 held-out offline demo samples + manifest.json
├── tests/                              # 26 automated pytest regression & integration tests
├── START_AGRISHIELD.bat                # One-click Windows offline launcher
├── CHANGELOG.md
└── requirements.txt
```

---

## Quick Start (Windows PowerShell)

1. **Activate virtual environment & verify dependencies:**
   ```powershell
   cd D:\AgriShield_V2
   .\.venv\Scripts\Activate.ps1
   ```
2. **Run automated tests (26 tests):**
   ```powershell
   .\.venv\Scripts\python.exe -m pytest -v
   ```
3. **Launch AgriShield v2.0 offline web app:**
   - Double-click `START_AGRISHIELD.bat`, **or** run:
     ```powershell
     .\.venv\Scripts\python.exe -m streamlit run app.py
     ```
   - Open `http://localhost:8501` in your browser.

---

## Disclaimer

AgriShield v2.0 is designed for academic demonstration and preliminary foliar disease screening. Always verify predictions visually and consult a qualified agronomist or local agricultural extension service before applying chemical treatments.
