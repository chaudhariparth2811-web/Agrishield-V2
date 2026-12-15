# AgriShield Version 2.0: Multi-Crop and Multi-Disease AI Detection System

**B.Tech Computer Science & Engineering (CSE) — Phase 2 Project Report**

---

## 1. Abstract

Crop diseases threaten global food security and smallholder farm incomes when visual symptoms are misidentified or diagnosed too late. **AgriShield Version 1.0** established an offline deep-learning baseline using `MobileNetV2` across **2 crops and 4 categories** (Tomato and Potato Healthy vs. Early Blight, `3,743` images, historical test accuracy `98.93%`). **AgriShield Version 2.0** expands this prototype into a modular, privacy-preserving, **100% offline-capable multi-crop foliar screening and agronomic decision-support platform** supporting **12 crops and 46 validated categories** across **19,663 curated, deduplicated, and leak-resistant images** (`13,817` training, `2,998` validation, `2,848` unseen test images) sourced from 9 verified open-access training repositories plus an isolated external field test set (`185` PlantDoc photographs across 21 overlapping classes).

The system integrates automated SHA-256 and perceptual-hash (`pHash`) deduplication, leaf-group-aware stratified data splitting, two-stage `MobileNetV2` transfer learning and controlled fine-tuning, multi-layered out-of-distribution (OOD) and image-quality rejection (`image_validation.py`), a 46-record offline integrated pest management (IPM) knowledge base (`knowledge_base/`), an upgraded responsive Streamlit interface (`app.py`), and single-click A4 PDF report generation (`report_generator.py`). On the genuinely unseen `2,848`-image multi-crop test split, AgriShield v2.0 achieves **92.13% overall accuracy**, **91.72% Macro F1**, and **92.08% Weighted F1** (`0.2609` test loss; `24.65 MB` model size). On the external in-the-wild PlantDoc benchmark, test accuracy drops to **13.51%** (`15.92%` Macro F1), demonstrating and transparently documenting real-world studio-to-field domain shift. All 18 preserved V1 tests and all 26 V2 automated tests pass after final edits.

---

## 2. Problem Statement

Agricultural extension officers and small-scale farmers frequently lack timely laboratory access for diagnosing foliar plant diseases. Existing academic prototypes often suffer from four practical weaknesses:

1. **Narrow Taxonomy:** Prototypes limited to 1–2 crops (such as AgriShield v1.0's 4-class scope) cannot assist diversified farming systems.
2. **Dataset Leakage & Inflated Metrics:** Combining uncleaned datasets that contain exact duplicates, augmented copies across train/test splits, or multiple angles of the same leaf produces artificially inflated accuracy.
3. **Blind Forced Classification:** Naive softmax classifiers assign confident disease labels to blurry photos, dark frames, human portraits, vehicles, or unsupported plant species, risking inappropriate chemical treatments.
4. **Cloud Dependency & Weak Agronomic Context:** Cloud-only inference fails in rural low-connectivity areas, and returning a raw label without pathogen biology, cultural/biological controls, monitoring guidance, and diagnostic caveats limits field utility.

AgriShield v2.0 addresses these gaps with strict data hygiene, transparent multi-crop evaluation, pre- and post-inference rejection safeguards, offline agronomic guidance, and clear academic documentation of model limitations.

---

## 3. Objectives

1. Preserve AgriShield Version 1.0 intact (`D:\AgriShield` and `D:\AgriShield_V1_Backup`) alongside backward-compatible model registry access (`models/v1/`).
2. Expand coverage to **at least 10 crops and 30+ validated classes** strictly backed by verified, open-access agricultural datasets without fabricating images or categories.
3. Build a reproducible dataset provenance registry and an automated cleaning, deduplication, and leaf-group-aware `70% / 15% / 15%` split pipeline, keeping external field photos strictly separate.
4. Train, checkpoint, and evaluate a compact offline CNN classifier (`MobileNetV2` baseline) alongside a ready-to-run Google Colab GPU notebook supporting `MobileNetV2`, `MobileNetV3Large`, and `EfficientNetB0`.
5. Implement multi-stage invalid-input and OOD rejection so corrupted files, non-leaf images, blurry/dark frames, and ambiguous inputs never receive false diagnoses or chemical prescriptions.
6. Upgrade the Streamlit UI, 46-class ICAR/extension agronomic knowledge base, and ReportLab A4 PDF reporting engine for complete offline operation on standard laptops.
7. Validate correctness through automated `pytest` suites, offline socket-blocked checks, headless UI checks, and comprehensive documentation.

---

## 4. Scope & Taxonomy Decisions

AgriShield v2.0 supports **12 agricultural crops and 46 classification categories** (vs. V1's 2 crops and 4 classes):

| Crop | Validated Categories (V2.0) | Class Count | Scientific / Dataset Caveats |
|---|---|---:|---|
| **Apple** | Healthy, Apple Scab, Black Rot, Cedar Apple Rust | 4 | Studio detached-leaf captures (PlantVillage) |
| **Banana** | Healthy, Sigatoka | 2 | **Consolidated:** Black & Yellow Sigatoka merged into `Banana Sigatoka` because reliable macroscopic RGB separation without microscopy is unavailable in the source AgML dataset |
| **Cotton** | Healthy, Bacterial Blight, Leaf Curl Disease | 3 | Only un-augmented `SAR-CLD-2024` original split retained |
| **Grape** | Healthy, Black Rot, Esca, Leaf Blight | 4 | Studio detached-leaf captures (PlantVillage) |
| **Maize** | Healthy, Common Rust, Northern Leaf Blight, Gray Leaf Spot | 4 | Studio detached-leaf captures (PlantVillage) |
| **Pepper** | Healthy, Bacterial Spot | 2 | Studio detached-leaf captures (PlantVillage) |
| **Potato** | Healthy, Early Blight, Late Blight | 3 | Upgraded from 2 classes in V1 to 3 classes in V2 |
| **Rice** | Healthy, Bacterial Leaf Blight, Brown Spot, Leaf Blast | 4 | Multi-source field RGB leaves (AgML India + Bangladesh raw splits) |
| **Soybean** | Healthy, Bacterial Blight, Rust | 3 | Healthy supplemented by PlantVillage; Bacterial Blight (`99` raw) and Rust (`99` raw) field subsets have lower support (`14` and `13` unseen test samples) |
| **Sugarcane** | Healthy, Red Rot, Rust, Mosaic Disease | 4 | **Leaf/midrib screening caveat:** Definitive Red Rot confirmation requires splitting the stalk to examine internal red pith and white bands |
| **Tomato** | Healthy, Bacterial Spot, Early Blight, Late Blight, Leaf Mold, Mosaic Virus, Septoria Leaf Spot, Spider Mite Damage, Target Spot, Yellow Leaf Curl Virus | 10 | Upgraded from 2 classes in V1 to 10 classes in V2; viral infections require ELISA/PCR or vector inspection for confirmation |
| **Wheat** | Healthy, Brown Rust, Yellow Rust | 3 | Multi-source field captures (Ethiopia Stripe Rust + IARI Leaf Rust) |
| **Total** | **46 Verified Categories** | **46** | **12 Crops** |

---

## 5. Literature Survey

Deep convolutional neural networks (CNNs) have transformed automated plant pathology screening since Hughes and Salathé (2015) released the open PlantVillage repository (`54,300+` studio leaf images across crop-disease pairs). Early mobile-friendly architectures such as **MobileNetV2** (Sandler et al., 2018) introduced inverted residual blocks and linear bottlenecks, enabling real-time edge deployment with minimal parameter counts (~2.2M backbone parameters). Subsequent architectures — **MobileNetV3** (Howard et al., 2019) via hardware-aware neural architecture search and squeeze-and-excitation blocks, and **EfficientNet** (Tan & Le, 2019) via compound depth/width/resolution scaling — further improved accuracy-per-FLOP trade-offs.

However, Mohanty et al. (2016) and Singh et al. (2020, **PlantDoc**) demonstrated a critical limitation: CNNs trained solely on controlled studio photographs suffer sharp accuracy degradation when tested on unconstrained field imagery containing complex soil/canopy backgrounds, variable solar illumination, occlusions, and water droplets. Additionally, poorly deduplicated datasets containing augmented copies across training and validation splits cause systematic data leakage. AgriShield v2.0 directly incorporates these literature lessons through perceptual-hash deduplication, leaf-map group splitting, explicit PlantDoc external benchmarking, and pre/post-inference OOD rejection.

---

## 6. Dataset Sources & Registry

All training and validation sources are tracked in `dataset/dataset_registry.json` via `dataset_registry.py`:

| ID | Dataset Name | License | Crops Covered | Raw Images | Domain / Notes |
|---|---|---|---|---:|---|
| `plantvillage` | PlantVillage Leaf Disease Dataset (Color + `leaf-map.json`) | CC0-1.0 / Public Domain | Apple, Grape, Maize, Pepper, Potato, Soybean, Tomato (28 classes) | 38,962 | Standardized `256x256` studio backgrounds; `leaf-map.json` used to prevent same-leaf split leakage |
| `cotton_sar_cld_2024` | SAR-CLD-2024 Cotton Leaf Disease (`10.17632/b3jy2p6k8w.2`) | CC BY 4.0 | Cotton (3 classes) | 938 | Natural field RGB; un-augmented original split only |
| `rice_disease_bangladesh_agml` | Rice Disease Classification Bangladesh (AgML Raw) | CC BY 4.0 | Rice (Healthy, Leaf Blast) | 603 | Paddy field RGB photographs |
| `rice_leaf_india_agml` | Rice Leaf Disease Classification 2 / Sethy Field Dataset | CC BY 4.0 | Rice (BLB, Brown Spot, Leaf Blast) | 1,914 | Natural agricultural field RGB leaves |
| `sugarcane_daphal_2022` | Sugarcane Leaf Disease Dataset (`10.17632/9424skmnrk.1`) | CC BY 4.0 | Sugarcane (4 classes) | 2,016 | Maharashtra field smartphone RGB |
| `banana_agml` | Banana Leaf Disease Images (`10.17632/rjykr62kdh.1`) | CC BY 4.0 | Banana (Healthy, Sigatoka) | 474 | Natural field banana leaf imagery |
| `soybean_multiclass_mendeley` | Multi-Class Soybean Leaf Disease (`10.17632/6fhphxg297.2`) | CC BY 4.0 | Soybean (Healthy, BB, Rust) | 295 | High-resolution real-time field RGB |
| `wheat_ethiopia_agml` | Bread Wheat Leaf Disease Ethiopia (`10.17632/wgd66f8n6h.1`) | CC BY 4.0 | Wheat (Healthy, Yellow Rust) | 310 | Field bread-wheat leaves |
| `wheat_leaf_rust_iari` | Wheat Nitrogen Deficiency & Leaf Rust (`10.17632/th422bg4yd.1`) | CC BY 4.0 | Wheat (Healthy, Brown Rust) | 859 | Controlled field Sony IMX363 images (Nitrogen class excluded) |
| `plantdoc_external_test` | PlantDoc Real-World Field Test Dataset (`10.1145/3371158.3371196`) | CC BY 4.0 | 7 overlapping crops (21 classes) | 185 | Strictly isolated external test set in `dataset/external_test/` |

---

## 7. Dataset Cleaning, Deduplication & Preprocessing

### 7.1 Automated Data Hygiene (`dataset_utils.py`)
Running `dataset_utils.py --clean-and-split` logged the following exact curation pipeline (`dataset/dataset_quality_report.json`):
- **Total raw files scanned:** `46,969` valid readable images (`4` corrupted files discarded safely)
- **Exact duplicate removal (SHA-256):** `807` exact duplicates removed
- **Near-duplicate removal (64-bit Perceptual Hash `pHash`, Hamming distance <= 4):** `854` near-duplicates removed
- **Class balancing cap:** Stratified cap at maximum `500` clean unique images per class (`max_per_class=500`) to prevent dominant Tomato/Orange/Apple classes from drowning rare field crops
- **Curated Dataset Size:** **`19,663`** clean, deduplicated images across `46` classes (`min=91`, `max=506`, class imbalance ratio `5.56`, `0` insufficient-coverage classes)

### 7.2 Leak-Resistant Stratified Grouped Splitting
- Using PlantVillage's official `leaf-map.json` (`hash_to_leaf`), all images originating from the same physical leaf share a group identifier so the same leaf **never** appears in more than one split.
- Target ratio (`70% / 15% / 15%`, deterministic random seed `42`):
  - **Training (`dataset/train/`):** `13,817` images (`70.27%`)
  - **Validation (`dataset/validation/`):** `2,998` images (`15.25%`)
  - **Unseen Test (`dataset/test/`):** `2,848` images (`14.48%`)
  - **External Field Test (`dataset/external_test/`):** `185` isolated PlantDoc images (never mixed into train/val)
- **Zero-overlap verification:** Automated unit tests (`tests/test_v2_integration_and_splits.py`) confirm empty intersection (`train ∩ val = ∅`, `train ∩ test = ∅`, `val ∩ test = ∅`) on both `rel_path` and `sha256` across `dataset/split_manifest.json`.

### 7.3 Preprocessing & Training-Only Augmentation
- **Consistent Deterministic Preprocessing (`predict.py` & `evaluate_model.py`):** Safe PIL decode -> EXIF orientation normalization -> RGB conversion -> bilinear/bicubic resize to `224 × 224` -> architecture-specific input scaling (`mobilenet_v2.preprocess_input` scales `[0, 255]` to `[-1, 1]`; `MobileNetV3Large` and `EfficientNetB0` pass `[0, 255]` directly to their internal `Rescaling` layers).
- **Training-Only Augmentation (`train_model.py`):** Moderate rotation (`0.08` factor), horizontal flip, zoom (`0.10`), minor height/width translation (`0.06`), brightness (`0.12`), and contrast (`0.12`) — avoiding severe hue shifts or extreme geometric distortions that alter true necrotic/chlorotic disease lesions.

---

## 8. System Architecture & Diagrams

Complete modular responsibilities, **Data Flow Diagram (Level 0 & Level 1)**, **UML Use Case Diagram**, **Activity Diagram**, and **Sequence Diagram** are documented with Mermaid source specifications in [SYSTEM_DESIGN_AND_DIAGRAMS.md](file:///D:/AgriShield_V2/documentation/SYSTEM_DESIGN_AND_DIAGRAMS.md).

High-level runtime modules:
- **Validation & Security Layer:** `image_validation.py`
- **Inference & Model Registry Layer:** `predict.py`, `model_registry.py`, `config.py`
- **Offline Agronomic Knowledge Layer:** `knowledge_base/` (`schema.py`, `references.py`, `solanaceous.py`, `orchard_vine.py`, `cereals.py`, `industrial_tropical.py`, `diseases_catalog.json`), `disease_info.py`, `recommendation_engine.py`
- **Presentation & Export Layer:** `app.py` (Streamlit), `report_generator.py` (ReportLab PDF)
- **Offline Pipeline & Evaluation Layer:** `dataset_registry.py`, `dataset_utils.py`, `train_model.py`, `evaluate_model.py`, `notebooks/AgriShield_V2_Colab_Training.ipynb`

---

## 9. CNN Architecture, Transfer Learning & Hardware Assessment

### 9.1 Hardware Profile (`train_model.py --check-hardware`)
- **OS:** Windows 11 (`AMD64`)
- **CPU:** 14 logical processors (`Intel(R) Core(TM) Ultra 5 135U`)
- **RAM:** `31.46 GB`
- **GPU:** None available to TensorFlow (`tf.config.list_physical_devices('GPU') == []`; native Windows TF >= 2.11 disables CUDA GPU, running CPU-only)
- **Python / TensorFlow:** Python `3.14.4`, TensorFlow `2.22.0`
- **Free Disk Space (`D:\`):** `232.76 GB`

Because CPU-only training runs ~10 minutes per epoch on `13,817` images, **MobileNetV2** was trained and validated locally as the primary production model, while **`MobileNetV3Large`** and **`EfficientNetB0`** are fully implemented in `train_model.py --compare-architectures` and exported to [AgriShield_V2_Colab_Training.ipynb](file:///D:/AgriShield_V2/notebooks/AgriShield_V2_Colab_Training.ipynb) for T4/L4 Google Colab GPU benchmarking.

### 9.2 MobileNetV2 Transfer Learning Architecture
- **Input:** `(224, 224, 3)` RGB (`[-1, 1]` scaled)
- **Backbone:** ImageNet-pretrained `tf.keras.applications.MobileNetV2(include_top=False)` using depthwise separable convolutions and inverted residual blocks
- **Classification Head:** `GlobalAveragePooling2D` -> `Dropout(0.30)` -> `Dense(256, activation="relu")` -> `BatchNormalization` -> `Dropout(0.25)` -> `Dense(46, activation="softmax")`
- **Training Strategy (`batch_size=32`, balanced `compute_class_weight`):**
  1. **Stage 1 (Frozen Base, 3 epochs completed, Adam `lr=1e-3`):** Val accuracy progressed `0.8155` -> `0.8596` -> `0.8716` (`val_loss`: `0.5483` -> `0.4165` -> `0.3842`).
  2. **Stage 2 (Controlled Fine-Tuning, top 30 backbone layers unfrozen, `BatchNormalization` layers kept frozen, Adam `lr=2e-5`):** Best checkpoint saved at **`val_accuracy = 0.9159`**, **`val_loss = 0.2734`** (`EarlyStopping`, `ReduceLROnPlateau`, and `ModelCheckpoint` active; checkpoints resumable).

---

## 10. Algorithm Explanation (End-to-End Inference & Safeguards)

1. **File Security & Decoding Gate:** Verify extension (`.jpg`, `.jpeg`, `.png`), size (`<= 15 MB`), byte integrity, EXIF orientation correction, and RGB conversion in memory without saving user uploads to disk.
2. **Pre-Inference Image Quality Gate (`assess_image_quality`):** Compute resolution (`>= 64 px`), mean luminance (`32 <= L <= 240`), grayscale standard deviation (`std >= 12`), Laplacian edge variance (`blur_score >= 6.0`), foliage color ratio (HSV green/yellow-green/chlorotic/necrotic leaf fraction `>= 0.03`), and adjacent-pixel spatial correlation (`>= 0.45` to catch unstructured RGB random noise). Reject clearly invalid inputs prior to diagnosis.
3. **Architecture-Matched CNN Forward Pass:** Resize to `224 × 224`, normalize using the registered architecture transform, execute `model(batch, training=False)`, and extract 46-class softmax probabilities.
4. **Post-Inference OOD & Uncertainty Gate (`evaluate_ood_and_rejection`):**
   - Reject if `top_confidence < 0.55`
   - Reject if top-1 minus top-2 probability margin `< 0.12` while `top_confidence < 0.70`
   - Reject if normalized Shannon entropy exceeds `0.62` (flat uniform distribution characteristic of unfamiliar/out-of-domain inputs)
5. **Manual Crop Verification:** When the user selects a specific crop (instead of Auto-Detect), report both the global top prediction and crop-scoped top candidates, highlighting discrepancies clearly without overriding model integrity.
6. **Offline IPM & Report Delivery:** Validated predictions map via `class_labels.json` to `knowledge_base/` records and ReportLab PDF generation; rejected inputs receive a clear warning and optional inconclusive PDF with disease-specific treatments withheld.

---

## 11. Model Evaluation & Performance Analysis

All metrics below are directly read from verified evaluation outputs in `models/v2/metrics.json`, `models/v2/classification_report.json`, and `models/v2/model_metadata.json` (`2,848` unseen test images).

### 11.1 Overall Unseen Test Metrics (AgriShield v2.0)
- **Overall Test Accuracy:** **92.13%** (`0.921348`)
- **Macro F1 Score:** **91.72%** (`0.917224`)
- **Weighted F1 Score:** **92.08%** (`0.920772`)
- **Macro Precision:** **92.29%** | **Macro Recall:** **92.02%**
- **Unseen Test Loss:** `0.2609`
- **Model File Size:** `24.65 MB` (`models/v2/agrishield_v2_model.keras`)
- **Single-Image CPU Latency:** `3,386.13 ms` (standalone eager single-image CPU measurement on Intel Core Ultra 5 135U)

### 11.2 Crop-Wise Performance (12 Crops)

| Crop | Unseen Test Support | Exact Disease Accuracy | Crop Identification Accuracy | Macro F1 |
|---|---:|---:|---:|---:|
| **Rice** | 300 | 98.67% | 99.67% | 98.83% |
| **Wheat** | 158 | 96.20% | 99.37% | 96.32% |
| **Grape** | 279 | 95.34% | 99.64% | 96.08% |
| **Apple** | 235 | 95.32% | 98.30% | 96.22% |
| **Maize** | 300 | 95.00% | 97.67% | 95.14% |
| **Soybean** | 82 | 93.90% | 100.00% | 88.76% |
| **Cotton** | 140 | 93.57% | 97.14% | 94.59% |
| **Potato** | 164 | 92.68% | 98.17% | 92.58% |
| **Sugarcane** | 270 | 89.63% | 99.26% | 89.76% |
| **Banana** | 71 | 88.73% | 98.59% | 88.69% |
| **Tomato** | 715 | 87.97% | 98.74% | 88.44% |
| **Pepper** | 134 | 79.85% | 94.78% | 88.84% |

*(Source: `models/v2/metrics.json` -> `crop_wise_metrics`)*

### 11.3 Per-Class Unseen Test Performance (46 Classes)

| Class Name | Precision | Recall | F1-Score | Support |
|---|---:|---:|---:|---:|
| Apple Black Rot | 0.9500 | 0.9500 | 0.9500 | 60 |
| Apple Cedar Apple Rust | 0.9714 | 0.9444 | 0.9577 | 36 |
| Apple Healthy | 1.0000 | 0.9385 | 0.9683 | 65 |
| Apple Scab | 0.9474 | 0.9730 | 0.9600 | 74 |
| Banana Healthy | 0.7857 | 0.9565 | 0.8627 | 23 |
| Banana Sigatoka | 0.9762 | 0.8542 | 0.9111 | 48 |
| Cotton Bacterial Blight | 0.9714 | 0.9189 | 0.9444 | 37 |
| Cotton Healthy | 0.9722 | 0.8974 | 0.9333 | 39 |
| Cotton Leaf Curl Disease | 0.8986 | 0.9688 | 0.9323 | 64 |
| Grape Black Rot | 1.0000 | 0.8750 | 0.9333 | 72 |
| Grape Esca | 0.8987 | 1.0000 | 0.9467 | 71 |
| Grape Healthy | 0.9844 | 0.9844 | 0.9844 | 64 |
| Grape Leaf Blight | 1.0000 | 0.9583 | 0.9787 | 72 |
| Maize Common Rust | 0.9740 | 1.0000 | 0.9868 | 75 |
| Maize Gray Leaf Spot | 0.9178 | 0.8933 | 0.9054 | 75 |
| Maize Healthy | 0.9868 | 1.0000 | 0.9934 | 75 |
| Maize Northern Leaf Blight | 0.9067 | 0.9067 | 0.9067 | 75 |
| Pepper Bacterial Spot | 0.9792 | 0.6351 | 0.7705 | 74 |
| Pepper Healthy | 1.0000 | 1.0000 | 1.0000 | 60 |
| Potato Early Blight | 0.9167 | 0.9167 | 0.9167 | 72 |
| Potato Healthy | 0.9444 | 0.8500 | 0.8947 | 20 |
| Potato Late Blight | 0.8313 | 0.9583 | 0.8903 | 72 |
| Rice Bacterial Leaf Blight | 0.9733 | 0.9733 | 0.9733 | 75 |
| Rice Brown Spot | 0.9494 | 1.0000 | 0.9740 | 75 |
| Rice Healthy | 1.0000 | 1.0000 | 1.0000 | 75 |
| Rice Leaf Blast | 1.0000 | 0.9733 | 0.9865 | 75 |
| Soybean Bacterial Blight | 1.0000 | 0.7143 | 0.8333 | 14 |
| Soybean Healthy | 0.8438 | 0.9818 | 0.9076 | 55 |
| Soybean Rust | 0.6500 | 1.0000 | 0.7879 | 13 |
| Sugarcane Healthy | 0.9643 | 0.7606 | 0.8504 | 71 |
| Sugarcane Mosaic Disease | 0.7333 | 0.9649 | 0.8333 | 57 |
| Sugarcane Red Rot | 0.9351 | 0.9600 | 0.9474 | 75 |
| Sugarcane Rust | 1.0000 | 0.9104 | 0.9531 | 67 |
| Tomato Bacterial Spot | 0.8919 | 0.9296 | 0.9103 | 71 |
| Tomato Early Blight | 0.8136 | 0.6667 | 0.7328 | 72 |
| Tomato Healthy | 0.9595 | 0.9726 | 0.9660 | 73 |
| Tomato Late Blight | 0.8182 | 0.8400 | 0.8289 | 75 |
| Tomato Leaf Mold | 0.8068 | 0.9861 | 0.8875 | 72 |
| Tomato Mosaic Virus | 0.8871 | 0.9821 | 0.9322 | 56 |
| Tomato Septoria Leaf Spot | 0.7294 | 0.8267 | 0.7750 | 75 |
| Tomato Spider Mite Damage | 0.8667 | 0.9028 | 0.8844 | 72 |
| Tomato Target Spot | 0.9344 | 0.7600 | 0.8382 | 75 |
| Tomato Yellow Leaf Curl Virus | 1.0000 | 0.9595 | 0.9793 | 74 |
| Wheat Brown Rust | 1.0000 | 0.9423 | 0.9703 | 52 |
| Wheat Healthy | 0.9481 | 0.9733 | 0.9605 | 75 |
| Wheat Yellow Rust | 0.9375 | 0.9677 | 0.9524 | 31 |

### 11.4 Confusion Matrix & Training Curves Interpretation
Visual artifacts generated during evaluation:
- [models/v2/confusion_matrix.png](file:///D:/AgriShield_V2/models/v2/confusion_matrix.png)
- [models/v2/training_history.png](file:///D:/AgriShield_V2/models/v2/training_history.png)

Key diagnostic patterns observed:
- **Strong Diagonal Separation Across Most Crops:** Rice (`98.67%`), Wheat (`96.20%`), Grape (`95.34%`), Apple (`95.32%`), and Maize (`95.00%`) achieve near-diagonal precision and recall, with crop-identification accuracy exceeding `97%` for 10 of 12 crops.
- **Intra-Crop Confusions:** The lowest per-class recalls occur in visually similar lesion complexes within the same or related Solanaceous crops — notably `Pepper Bacterial Spot` (`63.51%` recall), `Tomato Early Blight` (`66.67%` recall), `Tomato Target Spot` (`76.00%` recall), and `Tomato Septoria Leaf Spot` (`72.94%` precision). Concentric target lesions and small necrotic leaf spots exhibit genuine visual overlap.
- **Sugarcane & Soybean Minorities:** `Sugarcane Healthy` vs. `Sugarcane Mosaic Disease` (`0.7333` precision for Mosaic) and `Soybean Rust` (`0.6500` precision on `13` test leaves) reflect subtle early chlorosis and smaller field sample counts (`99` raw images per Soybean disease class).

### 11.5 External Real-World Field Evaluation (PlantDoc)
On `185` isolated PlantDoc field photographs spanning 21 overlapping classes (`models/v2/metrics.json` -> `external_real_world_eval`):
- **Overall Exact Accuracy:** **13.51%** | **Macro F1:** **15.92%** | **Weighted F1:** **16.85%**
- **Crop Identification vs. Exact Disease (Selected Crops):** Maize (`53.85%` crop ID, `7.69%` exact), Grape (`50.00%` crop ID, `25.00%` exact), Soybean (`62.50%` crop ID, `50.00%` exact), Tomato (`40.58%` crop ID, `11.59%` exact).
- **Interpretation:** Because 28 of the 46 classes come from studio-captured PlantVillage backgrounds while PlantDoc contains wild cluttered backgrounds, shadows, multiple leaves, and watermarks, cross-domain generalization remains the largest technical limitation of studio-trained leaf models.

---

## 12. AgriShield Version 1.0 vs. Version 2.0 Comparison

| Metric / Capability | AgriShield v1.0 (Historical Prototype) | AgriShield v2.0 (Expanded Multi-Crop System) |
|---|---|---|
| **Location / Backup** | `D:\AgriShield` & `D:\AgriShield_V1_Backup` | `D:\AgriShield_V2` (Git-tracked, `.venv`) |
| **Supported Crops** | 2 (Tomato, Potato) | **12** (Apple, Banana, Cotton, Grape, Maize, Pepper, Potato, Rice, Soybean, Sugarcane, Tomato, Wheat) |
| **Classification Classes** | 4 | **46** |
| **Dataset Size** | 3,743 images (PlantVillage subset) | **19,663** curated images from 46,969 scanned (`4` corrupt, `1,661` exact/near dupes removed) |
| **Split Strategy** | Standard split (train/val/test) | **Leaf-group-aware `70/15/15`** (`13,817 / 2,998 / 2,848`) + `185` isolated PlantDoc external test |
| **Model Architecture** | MobileNetV2 (4-class head) | MobileNetV2 (46-class head, `24.65 MB`) + Colab GPU pipeline for MobileNetV3Large & EfficientNetB0 |
| **Reported Unseen Test Accuracy** | **98.93%** *(historical V1 metric on 4 classes)* | **92.13%** on 46 classes (`91.72%` Macro F1, `92.08%` Weighted F1) |
| **External Field Benchmark** | Not evaluated | **Evaluated on PlantDoc (`13.51%` accuracy, documented domain shift)** |
| **OOD / Invalid Image Safeguards** | Basic confidence threshold | Multi-stage file validation, quality gate (blur/brightness/contrast/foliage/noise corr), entropy + margin OOD rejection (`7/7` negative checks rejected) |
| **Agronomic Knowledge Base** | Basic 4-class dictionary | Modular 46-class knowledge base with pathogen, biological control, irrigation, nutrient, prevention, monitoring & verified ICAR/extension references |
| **PDF Reporting** | Single 4-class report | Offline A4 ReportLab PDF for all 46 classes + clearly marked Inconclusive PDF for rejected inputs |
| **Automated Test Suite** | 18 tests (`D:\AgriShield`) | **26 tests** covering splits, deduplication, registry, inference, OOD rejection, 46-class knowledge & PDFs, and socket-blocked offline run |

---

## 13. Software Testing Report

### 13.1 Preserved Version 1.0 Regression Check
- Command: `D:\AgriShield\.venv\Scripts\python.exe -m pytest -q`
- Result: **18 passed in 24.11s** (`D:\AgriShield` remains completely intact and operational).

### 13.2 Version 2.0 Automated Test Suite (`D:\AgriShield_V2\tests/`)
Verified `26/26 passed` (`tests/test_config_and_dataset.py`, `tests/test_v1_regression_in_v2.py`, `tests/test_v2_integration_and_splits.py`, `tests/test_model_and_prediction.py`, `tests/test_image_validation.py`, `tests/test_recommendations_and_pdf.py`), verifying:
- Configuration invariants, taxonomy counts (12 crops, 46 classes), and dataset quality/registry integrity.
- Exact `split_manifest.json` zero overlap (`train`, `validation`, `test` paths and SHA-256 hashes).
- V1 backward compatibility inside `models/v1/` and `model_registry.py`.
- Model loading, class-label index parity, top-k predictions, and 46/46 held-out offline sample inference.
- Unsupported/OOD rejection (`7/7` synthetic/negative cases: very dark, overexposed, severely blurred, synthetic vehicle, human portrait, animal fur texture, random RGB noise) and safe corrupted-byte handling.
- 100% knowledge-base coverage and offline ReportLab PDF generation for **every single one of the 46 enabled classes** plus inconclusive PDF output.
- Socket-blocked offline execution test (`socket.socket` monkeypatched to fail) verifying zero network dependency during prediction, recommendation generation, and PDF export.

### 13.3 Streamlit Runtime & Browser Verification Status
- **Headless Streamlit UI Verification (`streamlit.testing.v1.AppTest`):** Passed with `0` exceptions across initial page load, all 5 navigation tabs (`🌿 Leaf Diagnosis`, `🌾 Supported Crop Library`, `🧠 Methodology`, `📊 Model Performance`, `ℹ️ Dataset Registry & Setup`), searchable crop mode selector, offline Rice demo leaf inference, 4 metric cards, and markdown output rendering.
- **Automated Live Browser (Chrome DevTools) Limitation:** Automated Chrome DevTools testing failed to connect (`DevToolsActivePort` ENOENT on Windows host), so full DOM/CSS mobile viewport visual inspection must be executed manually using the checklist below before academic viva/demonstration:
  1. Double-click `START_AGRISHIELD.bat` (or run `.venv\Scripts\python.exe -m streamlit run app.py`).
  2. Verify desktop (`1366x768`) and mobile (`~390x844` responsive DevTools toggle) rendering of header, sidebar, tabs, charts (`confusion_matrix.png`, `training_history.png`), and buttons without text overlap.
  3. Pick 2–3 held-out samples in **Diagnose Leaf**, verify crop-mismatch warning when a wrong manual crop is selected, upload a blurry/non-leaf JPEG to verify the rejection banner, and click **Download Crop Diagnosis Report (PDF)** to inspect the downloaded A4 PDF in a PDF viewer.

---

## 14. Results, Limitations & Future Scope

### 14.1 Key Achievements
AgriShield successfully scaled from a 4-class Tomato/Potato script into a clean, reproducible, offline 12-crop / 46-class agricultural screening architecture with `92.13%` unseen test accuracy, audited data hygiene, non-trivial OOD rejection, ICAR-backed recommendations, and complete documentation.

### 14.2 Documented Limitations
1. **Studio-to-Field Domain Shift:** `13.51%` accuracy on external real-world PlantDoc photographs proves that PlantVillage studio dominance limits raw classification accuracy in cluttered outdoor fields unless fine-tuned with real field datasets.
2. **Hardware Constraint on Architecture Benchmarking:** Native Windows CPU-only execution (`TensorFlow 2.22.0`) permitted complete training of `MobileNetV2` locally (`~10 min/epoch`), while `MobileNetV3Large` and `EfficientNetB0` comparison runs are prepared in `train_model.py` and the Colab T4 notebook rather than locally benchmarked.
3. **Visual / Biological Limits of Leaf RGB Photos:** Systemic stalk diseases (`Sugarcane Red Rot`), microscopic fungal species distinctions (`Banana Black vs. Yellow Sigatoka`), and viral infections (`Tomato Mosaic/TYLCV`, `Cotton Leaf Curl`) cannot be conclusively diagnosed from a leaf RGB photograph alone; symptom screening must be supplemented by destructive stalk splitting, vector inspection, or lab diagnostics.
4. **Heuristic Boundary of OOD Safeguards:** HSV foliage heuristics and Shannon entropy reject common non-leaf photos and dark/blurry/random inputs reliably (`7/7` test bank), yet green-colored non-crop objects (e.g., green painted metal or ornamental green weeds) can still pass color checks if not filtered manually by crop mode.
5. **No Calibrated Severity Estimation:** Prediction confidence expresses softmax certainty over classes and does not measure % leaf area infected; no uncalibrated severity metric is presented.

### 14.3 Future Scope
1. Run `train_model.py --compare-architectures` and domain-adaptation fine-tuning on Google Colab T4/A100 GPUs mixing PlantDoc / FieldPlant / Rice / Wheat field images with background segmentation.
2. Add leaf segmentation / Grad-CAM visual saliency overlays to highlight diseased lesion regions inside Streamlit and PDF reports.
3. Convert validated checkpoints to **TFLite (`INT8`/`FP16`)** or ONNX Runtime to cut single-image CPU inference latency from `~3.4 s` down toward `< 150 ms` on edge devices and Android apps.
4. Expand regional-language support (Hindi, Marathi, Telugu, Tamil, Bengali) for farmer-facing advisories and PDF reports.

---

## 15. Conclusion

AgriShield Version 2.0 demonstrates a disciplined engineering upgrade from a single-prototype classifier to an accountable, multi-crop agricultural AI application. Rather than chasing inflated benchmark numbers through leaky splits or silent forced predictions, the platform pairs strong unseen-split accuracy (`92.13%` across 46 classes and 12 crops) with explicit leak prevention, transparent field domain-shift testing (`PlantDoc`), multi-layer invalid-input rejection, verified ICAR/university extension guidance, offline ReportLab reporting, and complete regression protection for Version 1.0.

---

## 16. References & Guides

- **Academic & Extension Knowledge Sources:** Complete verified references by crop appear in [knowledge_base/references.py](file:///D:/AgriShield_V2/knowledge_base/references.py) (Hughes & Salathé 2015; ICAR-IIHR, ICAR-CPRI, ICAR-CITH, ICAR-NRCG, ICAR-IIMR, ICAR-IIRR, ICAR-IIWBR, ICAR-CICR, ICAR-IISR, ICAR-NRCB; UC IPM; IRRI Rice Knowledge Bank; CIMMYT; Cornell Vegetable MD Online; Penn State Extension; Purdue Extension).
- **Deep Learning & Field Benchmarks:** Sandler et al. (2018), *MobileNetV2: Inverted Residuals and Linear Bottlenecks*; Singh et al. (2020), *PlantDoc: A Dataset for Visual Plant Disease Detection* (`10.1145/3371158.3371196`).
- **Setup, Diagrams & Manual:** See [INSTALLATION_AND_USER_MANUAL.md](file:///D:/AgriShield_V2/documentation/INSTALLATION_AND_USER_MANUAL.md) and [SYSTEM_DESIGN_AND_DIAGRAMS.md](file:///D:/AgriShield_V2/documentation/SYSTEM_DESIGN_AND_DIAGRAMS.md).
