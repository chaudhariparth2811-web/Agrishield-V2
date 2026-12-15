# Changelog

All notable changes to **AgriShield** are documented in this file.

## [2.0.0] - 2026-12-15 (Phase 2 — Multi-Crop & Multi-Disease Expansion)

### Added
- **Version Backup & Isolation:** Created complete Version 1.0 backup at `D:\AgriShield_V1_Backup` and isolated Version 2.0 development workspace at `D:\AgriShield_V2` with its own `.venv`, `models/v1/` preservation, `models/v2/`, and Git version control.
- **Multi-Source Dataset Registry & Curation (`dataset_registry.py`, `dataset_utils.py`):**
  - Registered 10 verified open agricultural sources (`PlantVillage`, `SAR-CLD-2024 Cotton`, `AgML Rice India & Bangladesh`, `Daphal & Koli Sugarcane`, `AgML Banana`, `Mendeley Soybean`, `Ethiopia & IARI Wheat`, and `PlantDoc` external test) in `dataset/dataset_registry.json`.
  - Implemented corruption filtering, SHA-256 exact deduplication (`807` removed), perceptual-hash near-deduplication (`854` removed), and leaf-group-aware 70/15/15 splitting (`13,817` train / `2,998` val / `2,848` test across `19,663` curated images) with `split_manifest.json` and `dataset_quality_report.json`.
- **Multi-Crop AI Model & Evaluation (`train_model.py`, `evaluate_model.py`, `model_registry.py`):**
  - Trained MobileNetV2 across **12 crops and 46 classes** (3 Stage-1 head epochs + Stage-2 top-30-layer fine-tuning, best checkpoint `val_accuracy = 0.9159`, `val_loss = 0.2734`), achieving **92.13%** unseen test accuracy, **91.72%** macro F1, **92.08%** weighted F1, and `0.2609` test loss (`24.65 MB` model size; `3,386.13 ms` single-image eager CPU latency).
  - Evaluated external real-world `PlantDoc` test set (`185` images / `21` classes: `13.51%` accuracy, `15.92%` macro F1), documenting studio-to-field domain shift.
  - Added hardware detection, checkpoint resume support, and Google Colab GPU training notebook (`notebooks/AgriShield_V2_Colab_Training.ipynb`).
- **Invalid Image & OOD Safeguards (`image_validation.py`, `predict.py`):**
  - Enforced file-type/size validation, EXIF orientation fix, brightness/contrast/Laplacian-sharpness/foliage-hue/spatial-correlation quality checks, Shannon-entropy OOD rejection (`7/7` synthetic/negative inputs rejected), and manual-crop mismatch detection.
- **Expanded 46-Class Knowledge Base & PDF Reporting (`knowledge_base/`, `disease_info.py`, `recommendation_engine.py`, `report_generator.py`):**
  - Added 46 distinct, reference-backed agronomic records (ICAR, UC IPM, Cornell, IRRI, CIMMYT) plus inconclusive report generation for rejected inputs.
- **Upgraded UI, Testing & Documentation (`app.py`, `tests/`, `documentation/`):**
  - Upgraded Streamlit UI with model version selector (V2 primary / V1 preserved), searchable crop selector, camera input, 46 held-out demo samples, Crop Library search, and Dataset Registry audit view.
  - Expanded automated `pytest` suite to 26 passing tests and generated full academic documentation (`PROJECT_REPORT_PHASE2.md`, `SYSTEM_DESIGN_AND_DIAGRAMS.md`, `INSTALLATION_AND_USER_MANUAL.md`).

## [1.0.0] - 2026-12-14 (Baseline Prototype)

### Baseline Features Preserved
- MobileNetV2 4-class transfer learning model (`Potato Healthy`, `Potato Early Blight`, `Tomato Healthy`, `Tomato Early Blight`) trained on 3,743 PlantVillage images with 98.93% independent test accuracy.
- Offline Streamlit interface with confidence scoring, uncertainty guardrails, agronomic treatment/prevention guidance, recovery monitoring plan, and ReportLab A4 PDF reporting.
- Automated `pytest` suite (18 tests) and `START_AGRISHIELD.bat` launcher.
