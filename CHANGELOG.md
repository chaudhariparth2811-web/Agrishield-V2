# Changelog

All notable changes to **AgriShield** are documented in this file.

## [2.0.0] - 2026-12-14 (Phase 2 — Multi-Crop & Multi-Disease Expansion)

### Added
- Created complete Version 1.0 backup at `D:\AgriShield_V1_Backup` and isolated Version 2.0 development workspace at `D:\AgriShield_V2` with its own `.venv`.
- Initialized Git version control for AgriShield V2.
- Organized modular V2 directory structure (`models/v1/`, `models/v2/`, `knowledge_base/`, `documentation/`, `dataset/{raw,processed,train,validation,test,external_test}/`).
- (Subsequent Stage B–L entries appended as each stage completes.)

## [1.0.0] - 2026-12-14 (Baseline Prototype)

### Baseline Features Preserved
- MobileNetV2 4-class transfer learning model (`Potato Healthy`, `Potato Early Blight`, `Tomato Healthy`, `Tomato Early Blight`) trained on 3,743 PlantVillage images with 98.93% independent test accuracy.
- Offline Streamlit interface with confidence scoring, uncertainty guardrails, agronomic treatment/prevention guidance, recovery monitoring plan, and ReportLab A4 PDF reporting.
- Automated `pytest` suite (18 tests) and `START_AGRISHIELD.bat` launcher.
