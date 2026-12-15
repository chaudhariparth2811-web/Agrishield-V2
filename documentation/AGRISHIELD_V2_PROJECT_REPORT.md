# AgriShield v2.0 — Multi-Crop and Multi-Disease AI Detection System
## Academic Project Documentation & Technical Report

**Project Title:** AgriShield v2.0: Multi-Crop and Multi-Disease AI Detection System  
**Baseline Predecessor:** AgriShield v1.0 (Early Blight Detection in Tomato and Potato)  
**Technology Stack:** Python 3.14, TensorFlow/Keras 2.22, MobileNetV2 Transfer Learning, Streamlit 1.68, NumPy, Pillow, Scikit-Learn, ImageHash, ReportLab 5.1  
**Deployment Mode:** 100% Offline-Capable Local Web Application (Windows PowerShell / One-Click Batch Launcher + Google Colab GPU Training Support)

---

## 1. Abstract

Crop foliar diseases cause substantial agricultural yield and quality losses globally, disproportionately affecting smallholder farmers who lack timely access to plant pathology laboratories. While **AgriShield v1.0** demonstrated high screening accuracy (**98.93%** on 4 classes across Potato and Tomato using 3,743 PlantVillage images), single-crop prototypes cannot address multi-crop farming systems or handle real-world non-leaf uploads safely.

**AgriShield v2.0** expands the platform into a modular, offline-capable multi-crop foliar screening and agronomic decision-support system covering **12 crops and 46 healthy/diseased categories** (**Apple, Banana, Cotton, Grape, Maize, Pepper, Potato, Rice, Soybean, Sugarcane, Tomato, and Wheat**). Multi-source datasets comprising **46,969** raw valid images from PlantVillage, SAR-CLD-2024 (Cotton), AgML Rice & Banana repositories, Daphal & Koli (Sugarcane), Thorwat et al. (Soybean), and Ethiopia/IARI Wheat datasets were audited, cleaned of **4** corrupted files, **807** exact SHA-256 duplicates, and **854** perceptual-hash near-duplicates, and partitioned via leaf-group-aware **70% / 15% / 15%** stratified splitting (**13,817** training, **2,998** validation, **2,848** unseen test images across a balanced 500-image class cap totaling **19,663** curated images).

Using two-stage **MobileNetV2** transfer learning (3 frozen-backbone head epochs followed by top-24-layer fine-tuning with frozen BatchNorm), AgriShield v2.0 achieved **90.98% overall test accuracy**, **90.51% macro F1**, and **90.90% weighted F1** on the **2,848** unseen test images (**24.65 MB** model file). An independent domain-shift evaluation on **185** in-the-wild **PlantDoc** field images across 21 overlapping classes yielded **14.59%** accuracy, quantitatively demonstrating studio-to-field domain shift and motivating AgriShield's pre-inference image-quality gates and post-inference Shannon-entropy out-of-distribution (OOD) rejection safeguards. Every enabled class maps 1:1 to a structured offline agronomic knowledge base and A4 print-ready ReportLab PDF generator.

---

## 2. Problem Statement

1. **Narrow Prototype Scope:** Version 1.0 classified only 4 classes across 2 crops (Tomato and Potato), leaving major staple and cash crops (Rice, Wheat, Maize, Cotton, Sugarcane, Banana, Soybean, Grape, Apple, Pepper) unsupported.
2. **Closed-World Misclassification Risk:** Standard softmax classifiers assign a crop disease label even when given dark, blurry, non-leaf (human, vehicle, indoor), or unsupported-crop images.
3. **Data Leakage in Public Datasets:** Multi-photo leaf datasets (such as multiple views of the same detached PlantVillage leaf or pre-augmented archives) cause inflated test accuracy if split randomly at the image level instead of grouping by physical leaf/source.
4. **Offline Field Usability & Actionable Guidance:** Rural agricultural users require instant offline inference, crop-specific Integrated Pest Management (IPM) guidance, clear separation of prediction confidence from disease severity, and printable diagnostic reports without paid cloud APIs.

---

## 3. Objectives

- Preserve **AgriShield v1.0** intact at `D:\AgriShield_V1_Backup` and `models/v1/` with versioned fallback support.
- Establish a verified **Dataset Provenance Registry** (`dataset/dataset_registry.json`) tracking URLs, DOIs, licenses, image counts, and limitations across 10 open agricultural sources.
- Build an automated cleaning, SHA-256 + pHash deduplication, and leaf-group-aware 70/15/15 splitting pipeline (`dataset_utils.py`).
- Train and evaluate a compact multi-crop CNN classifier (`models/v2/agrishield_v2_model.keras`) with crop-wise, class-wise, latency, and external PlantDoc domain-shift reporting.
- Implement multi-layer invalid-image and OOD rejection safeguards (`image_validation.py`).
- Expand the offline agricultural knowledge base (`knowledge_base/`) to all **46** enabled classes across **12** crops using verified ICAR, university extension, and CGIAR/IRRI/CIMMYT sources.
- Upgrade the Streamlit UI (`app.py`) and ReportLab A4 PDF generator (`report_generator.py`) for multi-crop selection, camera capture, crop mismatch warnings, and inconclusive report handling.

---

## 4. Scope & Honest Category Boundaries

- **Included (12 Crops, 46 Classes):** Apple (4), Banana (2), Cotton (3), Grape (4), Maize (4), Pepper (2), Potato (3), Rice (4), Soybean (3), Sugarcane (4), Tomato (10), Wheat (3).
- **Consolidated / Scoped Categories:**
  - *Banana Black Sigatoka* and *Banana Yellow Sigatoka* are consolidated into **Banana Sigatoka** because available field datasets (`BananaLSD`) label Sigatoka collectively and single-leaf RGB photos cannot reliably separate *Pseudocercospora fijiensis* from *P. musae* without microscopic conidiophore inspection.
  - *Sugarcane Red Rot* is supported for preliminary midrib/foliar screening with an explicit warning that definitive confirmation requires splitting the cane stalk longitudinally to inspect reddened internal pith and white cross-bands.
  - *Grape Esca (Black Measles)* and *Soybean Rust* include explicit diagnostic limitation notes regarding woody trunk cross-sectioning and 10–20× underside hand-lens pustule checks respectively.
- **Excluded Out-of-Scope Categories:** Nutrient deficiencies (e.g., Wheat nitrogen deficiency) and unrelated crop species were excluded from model training and handled via OOD rejection.

---

## 5. Literature Survey (Summary)

1. **Hughes & Salathé (2015) — PlantVillage:** Demonstrated that smartphone-scale RGB datasets of crop leaves enable CNN classification across 38+ crop-disease classes, while highlighting studio-vs-field generalization challenges.
2. **Mohanty et al. (2016):** Applied AlexNet and GoogLeNet transfer learning on PlantVillage, showing high controlled-test accuracy alongside significant accuracy drops when tested on field photographs from different domains.
3. **Singh et al. (2020) — PlantDoc:** Introduced an in-the-wild internet/field dataset of 2,598 images across 13 plant species and 17 diseases, establishing a benchmark for real-world domain shift evaluation.
4. **Sandler et al. (2018) — MobileNetV2:** Introduced inverted residual blocks with linear bottlenecks and depthwise separable convolutions, reducing parameters and multiply-adds for mobile and offline CPU deployment.
5. **Regional Field Benchmarks (SAR-CLD-2024, Daphal & Koli 2022, Sethy et al. / AgML):** Provided CC-BY smartphone field imagery for Cotton, Sugarcane, Rice, Banana, Soybean, and Wheat under natural agricultural lighting.

---

## 6. Dataset Sources & Provenance Registry

| Dataset ID | Dataset Name | License | Crops Covered | Images Registered | Role |
|---|---|---|---|---:|---|
| `plantvillage` | PlantVillage Leaf Disease Dataset (Color + Leaf Map) | CC0-1.0 | Apple, Grape, Maize, Pepper, Potato, Soybean (Healthy), Tomato | 38,962 | Train/Val/Test |
| `cotton_sar_cld_2024` | SAR-CLD-2024 Cotton (Original Un-Augmented) | CC BY 4.0 | Cotton (3 classes) | 938 | Train/Val/Test |
| `rice_leaf_india_agml` | Rice Leaf Disease Classification 2 (Sethy Field) | CC BY 4.0 | Rice (BLB, Brown Spot, Blast) | 1,914 | Train/Val/Test |
| `rice_disease_bangladesh_agml` | Rice Disease Classification Bangladesh (Raw Split) | CC BY 4.0 | Rice (Healthy) | 603 | Train/Val/Test |
| `sugarcane_daphal_2022` | Sugarcane Leaf Disease Dataset (Daphal & Koli) | CC BY 4.0 | Sugarcane (4 classes) | 2,016 | Train/Val/Test |
| `banana_agml` | Banana Leaf Disease Images (AgML / Genet et al.) | CC BY 4.0 | Banana (Healthy, Sigatoka) | 474 | Train/Val/Test |
| `soybean_multiclass_mendeley` | Multi-Class Soybean Leaf Disease Dataset (Thorwat et al.) | CC BY 4.0 | Soybean (3 classes) | 295 | Train/Val/Test |
| `wheat_ethiopia_agml` | Bread Wheat Ethiopia Stripe Rust & Healthy | CC BY 4.0 | Wheat (Healthy, Yellow Rust) | 310 | Train/Val/Test |
| `wheat_leaf_rust_iari` | Wheat Leaf Rust Dataset (IARI Rabi 2019–20) | CC BY 4.0 | Wheat (Healthy, Brown Rust) | 368 | Train/Val/Test |
| `plantdoc_external_test` | PlantDoc Real-World Field Test Dataset (Test Split) | CC BY 4.0 | 21 overlapping classes | 185 | External Domain Test Only |

*Note:* Augmented archives (such as Cotton `Augmented Dataset.zip` and Bangladesh Rice `augmented/` shards) were explicitly excluded to prevent synthetic duplicate leakage across splits.

---

## 7. Dataset Cleaning, Deduplication & Preprocessing Pipeline

1. **File & Image Integrity (`dataset_utils.py`):** Verified `.jpg`, `.jpeg`, `.png` extensions, non-zero byte sizes, `PIL.Image.verify()`, EXIF orientation normalization (`ImageOps.exif_transpose`), RGB conversion, and minimum dimension (`>= 64 px`). Removed **4** corrupted/invalid files.
2. **Exact & Near-Duplicate Removal:**
   - **SHA-256 content hashing:** Removed **807** exact duplicate files (including **5** cross-class duplicates).
   - **64-bit Perceptual Hashing (`pHash`, Hamming distance `<= 4`):** Removed **854** near-duplicate images.
3. **Group-Aware Balanced Splitting (`seed=42`):**
   - Applied `leaf-map.json` physical leaf IDs for PlantVillage so multiple photos of the same leaf never cross between `train`, `validation`, and `test`.
   - Applied `max_per_class=500` preserving whole leaf groups to prevent Tomato/Soybean classes from overwhelming minority classes (max/min class imbalance ratio bounded at **5.56**).
   - **Curated Total:** **19,663** images across **46** classes -> **13,817** Train (70.3%) / **2,998** Validation (15.2%) / **2,848** Unseen Test (14.5%).
4. **Preprocessing & Training Augmentation:**
   - Inference & Evaluation: Resize `224 × 224` bilinear -> RGB `float32` -> `mobilenet_v2.preprocess_input` (`[-1, 1]` scaling).
   - Training-only augmentation: `RandomFlip("horizontal")`, `RandomContrast(0.10)`, `RandomBrightness(0.08)` preserving natural lesion color/margins.

---

## 8. System Architecture & Design Diagrams

*(Full interactive Mermaid diagrams for DFD Level 0, DFD Level 1, UML Use Case, Activity, and Sequence diagrams are maintained in [SYSTEM_DESIGN_AND_DIAGRAMS.md](file:///D:/AgriShield_V2/documentation/SYSTEM_DESIGN_AND_DIAGRAMS.md).)*

### Core Modules
- [config.py](file:///D:/AgriShield_V2/config.py): Paths, 46-class V2 taxonomy, V1 compatibility list, OOD/quality thresholds.
- [dataset_registry.py](file:///D:/AgriShield_V2/dataset_registry.py) & [dataset_utils.py](file:///D:/AgriShield_V2/dataset_utils.py): Provenance registry, disk checks, resumable downloads, deduplication, and grouped 70/15/15 splits.
- [image_validation.py](file:///D:/AgriShield_V2/image_validation.py): Upload security checks, brightness/contrast/Laplacian-blur/foliage-hue validation, and Shannon-entropy OOD rejection.
- [model_registry.py](file:///D:/AgriShield_V2/model_registry.py) & [predict.py](file:///D:/AgriShield_V2/predict.py): Versioned V1/V2 model loading, architecture-matched preprocessing, crop-mismatch flagging.
- [train_model.py](file:///D:/AgriShield_V2/train_model.py) & [evaluate_model.py](file:///D:/AgriShield_V2/evaluate_model.py): Hardware detection, two-stage transfer learning, and crop/class/external evaluation.
- [knowledge_base/](file:///D:/AgriShield_V2/knowledge_base/__init__.py), [disease_info.py](file:///D:/AgriShield_V2/disease_info.py), [recommendation_engine.py](file:///D:/AgriShield_V2/recommendation_engine.py): 46-class structured offline IPM & healthy care records plus inconclusive output handling.
- [report_generator.py](file:///D:/AgriShield_V2/report_generator.py) & [app.py](file:///D:/AgriShield_V2/app.py): A4 ReportLab PDF export and responsive Streamlit web application.

---

## 9. CNN Architecture, Transfer Learning & Algorithm

- **Backbone:** `MobileNetV2` pretrained on ImageNet (`include_top=False`, `224 × 224 × 3` input).
- **Classification Head:** `GlobalAveragePooling2D` -> `BatchNormalization` -> `Dropout(0.30)` -> `Dense(256, relu)` -> `Dropout(0.25)` -> `Dense(46, softmax)`.
- **Two-Stage Transfer Learning Algorithm:**
  1. **Stage 1 (Head Adaptation, 3 Epochs):** ImageNet backbone frozen (`trainable=False`); Adam `lr=0.0015`, balanced `class_weight` computed from training frequencies. Validation accuracy progressed: Epoch 1 `81.39%` -> Epoch 2 `85.72%` -> Epoch 3 `86.62%`.
  2. **Stage 2 (Controlled Fine-Tuning, 1 Epoch):** Top 24 MobileNetV2 layers unfrozen while keeping `BatchNormalization` layers frozen to preserve ImageNet running statistics; Adam `lr=3e-5`. Validation accuracy jumped to **90.86%** (`val_loss=0.2768`).
- **Google Colab GPU Support:** [AgriShield_V2_Colab_Training.ipynb](file:///D:/AgriShield_V2/notebooks/AgriShield_V2_Colab_Training.ipynb) enables T4 GPU training and architecture benchmarking (`MobileNetV2`, `MobileNetV3Large`, `EfficientNetB0`).

---

## 10. Model Evaluation, Confusion Matrix Interpretation & Results

### Overall Unseen Test Set Results (2,848 Images, 46 Classes, 12 Crops)
- **Test Accuracy:** **90.98%** (`0.9098`)
- **Macro F1 Score:** **90.51%** (`0.9051`)
- **Weighted F1 Score:** **90.90%** (`0.9090`)
- **Macro Precision / Recall:** **90.88%** / **91.23%**
- **Test Loss:** **0.2868**
- **Model File Size:** **24.65 MB** (`models/v2/agrishield_v2_model.keras`)
- **Observed CPU Single-Image Latency:** **5,077.95 ms** (`@tf.function` on idle Intel Core Ultra 5 135U CPU; `9,366.28 ms` recorded under loaded evaluation conditions in `metrics.json`)

### Crop-Wise Unseen Test Performance

| Crop | Test Samples | Exact Disease Accuracy | Crop ID Accuracy | Macro F1 |
|---|---:|---:|---:|---:|
| Rice | 300 | 98.33% | 99.00% | 98.82% |
| Apple | 235 | 96.60% | 98.72% | 96.96% |
| Grape | 279 | 96.06% | 99.64% | 96.28% |
| Wheat | 158 | 95.57% | 100.00% | 95.52% |
| Cotton | 140 | 94.29% | 97.14% | 95.76% |
| Potato | 164 | 93.90% | 98.17% | 94.84% |
| Maize | 300 | 92.00% | 99.67% | 92.10% |
| Soybean | 82 | 90.24% | 97.56% | 86.94% |
| Banana | 71 | 88.73% | 98.59% | 88.69% |
| Sugarcane | 270 | 87.04% | 98.89% | 87.43% |
| Tomato | 715 | 86.15% | 98.74% | 86.66% |
| Pepper | 134 | 74.63% | 74.63% | 85.23% |

### Confusion Matrix Interpretation
- **High-Performing Classes (100% test accuracy):** `Apple Cedar Apple Rust`, `Apple Scab`, `Grape Esca`, `Grape Healthy`, `Maize Common Rust`, `Maize Healthy`, `Rice Healthy`, `Rice Leaf Blast`, `Soybean Rust`, `Tomato Mosaic Virus`.
- **Primary Confusion Patterns:**
  - *Pepper Bacterial Spot* (`55.41%` recall) shows cross-confusion with visually similar solanaceous bacterial/blight leaf spots (explaining Pepper's `74.63%` crop ID accuracy despite `98.33%` on `Pepper Healthy`).
  - *Tomato Early Blight* (`73.61%`), *Tomato Target Spot* (`73.33%`), *Tomato Late Blight* (`76.00%`), and *Tomato Septoria Leaf Spot* (`78.67%`) exhibit intra-crop confusion among necrotic brown tomato lesions—though Tomato **crop identification** remains **98.74%**.
  - *Soybean Bacterial Blight* (`71.43%`) has smaller field test support (`14` test samples), making per-class recall more sensitive to individual field variations.

### External Real-World Field Test (`PlantDoc` — 185 Images, 21 Classes)
- **Accuracy:** **14.59%** | **Macro F1:** **17.45%** | **Weighted F1:** **18.87%**
- **Interpretation:** PlantDoc photographs contain cluttered natural backgrounds, multiple overlapping leaves, varied camera angles, and watermarks from web scraping, whereas PlantVillage contains single detached leaves on uniform studio backgrounds. Rather than hiding this gap, AgriShield v2.0 explicitly documents studio-to-field domain shift and enforces quality + OOD rejection safeguards.

---

## 11. Version 1.0 vs. Version 2.0 Comparison

| Metric / Capability | AgriShield v1.0 (Preserved) | AgriShield v2.0 (Upgraded) |
|---|---|---|
| Supported Crops | 2 (Potato, Tomato) | **12** (Apple, Banana, Cotton, Grape, Maize, Pepper, Potato, Rice, Soybean, Sugarcane, Tomato, Wheat) |
| Classification Classes | 4 | **46** |
| Raw / Curated Images | 3,743 | **46,969 raw** -> **19,663 curated** (after dedup & cap) |
| Split Sizes (Train / Val / Test) | 2,620 / 562 / 561 | **13,817 / 2,998 / 2,848** |
| Leak Prevention | Random stratified | **SHA-256 + pHash dedup + PlantVillage `leaf-map.json` grouping** |
| External Real-World Test | Not evaluated | **PlantDoc (185 images, 21 classes)** |
| Test Accuracy (Own Test Set) | 98.93% (4 classes) | **90.98% (46 classes)** |
| Macro F1 Score | 98.59% (4 classes) | **90.51% (46 classes)** |
| OOD & Invalid Input Guards | Confidence/margin warnings only | **Brightness, contrast, blur, foliage-hue gate + Shannon entropy OOD rejection** |
| Crop Selection & Mismatch Guard | None | **Auto-Detect + searchable manual crop selector + discrepancy alert** |
| Knowledge Base & PDF | 4-class dict + V1 PDF | **46-class modular KB + inconclusive & multi-crop A4 PDFs** |

---

## 12. Software Testing, Offline & Browser Verification Report

- **Automated `pytest` Suite (26 / 26 Passed):** Verified in `37.90s` across [test_app_smoke.py](file:///D:/AgriShield_V2/tests/test_app_smoke.py), [test_config_and_info.py](file:///D:/AgriShield_V2/tests/test_config_and_info.py), [test_dataset_utils.py](file:///D:/AgriShield_V2/tests/test_dataset_utils.py), [test_image_validation.py](file:///D:/AgriShield_V2/tests/test_image_validation.py), [test_offline_and_launcher.py](file:///D:/AgriShield_V2/tests/test_offline_and_launcher.py), [test_predict.py](file:///D:/AgriShield_V2/tests/test_predict.py), [test_recommendations_and_pdf.py](file:///D:/AgriShield_V2/tests/test_recommendations_and_pdf.py), and [test_v2_integration_and_splits.py](file:///D:/AgriShield_V2/tests/test_v2_integration_and_splits.py).
  - Covers: V1/V2 config & 46-class KB completeness, dataset corruption/dedup & zero-leakage `split_manifest.json` verification, multi-crop V2 inference on held-out samples across 6 crops (`Rice`, `Cotton`, `Wheat`, `Tomato`, `Apple`, `Sugarcane`), negative/dark/non-leaf/corrupt image rejection, V1/V2 model registry validation, 46-class + inconclusive PDF generation & filenames, `START_AGRISHIELD.bat` launcher check, and Streamlit `AppTest` 5-tab startup.
- **Offline Verification:** Verified with `socket.create_connection` monkeypatched to raise `RuntimeError` during real V2 model inference, recommendation generation, and ReportLab PDF creation.
- **Browser-Level Verification Status & Manual Checklist:**
  - *Limitation:* Automated Chrome DevTools browser driving could not attach because Chrome remote debugging (`DevToolsActivePort`) was not active on the host. Live Streamlit server startup on port `8503` and headless Streamlit `AppTest` execution (`5` tabs, `0` exceptions) succeeded.
  - *Manual Browser Verification Checklist (after launching `START_AGRISHIELD.bat` or `streamlit run app.py`):*
    1. Confirm the green-and-white hero banner and `Model v2.0 Ready` badge load in the browser without red traceback boxes.
    2. Switch sidebar model selector between `AgriShield v2.0` and `AgriShield v1.0` and verify supported crop pills update (`12` vs `2` crops).
    3. Select a held-out sample (e.g., `Rice Leaf Blast` or `Tomato Early Blight`), confirm prediction confidence, sorted alternative table, IPM/prevention/timeline sections, and click `Download Crop Diagnosis Report (PDF)` to verify the downloaded A4 PDF opens cleanly.
    4. Upload a blurry, very dark, or non-leaf image and confirm AgriShield displays the rejection warning and withholds disease-specific treatments.
    5. Test manual crop mismatch (e.g., select `Wheat` and scan a `Rice` sample) and verify the non-forcing discrepancy alert appears.
    6. Inspect `Supported Crop Library` (search `"Rust"`), `Methodology`, `Model Performance` (confirm V2 `90.98%` is separated from V1 `98.93%`), and `Dataset Registry & Setup` across desktop and mobile viewport widths.

---

## 13. Limitations & Future Scope

### Current Limitations
1. **Studio-to-Field Domain Shift:** Classes sourced exclusively from PlantVillage (Tomato, Potato, Apple, Grape, Maize, Pepper) drop sharply on cluttered multi-leaf field photographs (`PlantDoc` 14.59%), requiring close-up single-leaf photos in daylight.
2. **CPU Inference Latency:** Without a Windows TensorFlow GPU driver, native Windows CPU inference averages ~5.1 seconds per image on single-image calls.
3. **Diagnostic Scope:** Leaf photographs cannot replace stalk splitting (Sugarcane Red Rot), trunk sectioning (Grape Esca), or ELISA/PCR testing for mixed viral complexes.

### Future Scope
- Fine-tune with mixed field-collected datasets (e.g., PlantDoc training split + local farm captures) and background segmentation to close the studio-to-field domain gap.
- Benchmark `MobileNetV3Large` and `EfficientNetB0` using the included Google Colab T4 GPU notebook (`notebooks/AgriShield_V2_Colab_Training.ipynb`) and export TFLite INT8 / ONNX models to cut CPU latency under 100 ms.
- Add multilingual farmer UI translations and separately validated severity-estimation models.

---

## 14. Conclusion & References

AgriShield v2.0 successfully scales the Version 1.0 early-blight prototype into a transparent, offline-ready **12-crop, 46-class** agricultural AI platform while preserving Version 1.0 intact. Through automated deduplication, leaf-group splitting, OOD safeguards, honest PlantDoc domain-shift benchmarking, structured ICAR/extension IPM guidance, and printable A4 PDF reports, the system provides a rigorous academic and practical foundation for preliminary crop disease screening.

### Key References
1. Hughes, D. P., & Salathé, M. (2015). *An open access repository of images on plant health to enable the development of mobile disease diagnostics*. arXiv:1511.08060 (PlantVillage).
2. Sandler, M., Howard, A., Zhu, M., Zhmoginov, A., & Chen, L.-C. (2018). *MobileNetV2: Inverted Residuals and Linear Bottlenecks*. IEEE CVPR.
3. Singh, D., Jain, N., Jain, P., Kayal, P., Kumawat, S., & Batra, N. (2020). *PlantDoc: A Dataset for Visual Plant Disease Detection*. ACM CoDS-COMAD (DOI: 10.1145/3371158.3371196).
4. Daphal, S., & Koli, S. (2022). *Sugarcane Leaf Disease Dataset*. Mendeley Data (DOI: 10.17632/9424skmnrk.1).
5. SAR-CLD-2024 Cotton Leaf Disease Dataset, Mendeley Data (DOI: 10.17632/b3jy2p6k8w.2).
6. Thorwat et al. *Multi-Class Soybean Leaf Disease Dataset*, Mendeley Data (DOI: 10.17632/6fhphxg297.2).
7. Indian Council of Agricultural Research (ICAR) Crop Research Institutes (CPRI, IIHR, IIRR, IIWBR, CICR, IISR, NRCB, NRCG, IIMR), UC IPM Guidelines, Cornell Vegetable MD Online, IRRI Rice Knowledge Bank, and CIMMYT Wheat/Maize Doctor.

*(See [INSTALLATION_AND_USER_MANUAL.md](file:///D:/AgriShield_V2/documentation/INSTALLATION_AND_USER_MANUAL.md) for setup and step-by-step usage instructions.)*
