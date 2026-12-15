# AgriShield v2.0 — System Architecture & UML/DFD Diagrams

## 1. Modular Software Architecture

- `config.py`: Central configuration, canonical multi-crop taxonomy, status notes, and thresholds.
- `dataset_registry.py`: Dataset provenance registry, disk-space checks, resumable downloads, archive extraction.
- `dataset_utils.py`: Multi-source data ingestion, corruption filtering, SHA-256 & perceptual-hash deduplication, leaf-group-aware 70/15/15 splitting.
- `image_validation.py`: Pre-inference security, brightness/contrast/Laplacian-blur/foliage-ratio validation, and Shannon entropy OOD rejection.
- `model_registry.py`: Version registry and artifact validation for AgriShield v1.0 and v2.0.
- `predict.py`: Architecture-matched preprocessing (`MobileNetV2`, `MobileNetV3Large`, `EfficientNetB0`), inference, uncertainty scoring, and crop-mismatch handling.
- `train_model.py` & `evaluate_model.py`: Hardware assessment, two-stage transfer learning, checkpointing, crop-wise/class-wise evaluation, and external PlantDoc testing.
- `knowledge_base/` & `disease_info.py` & `recommendation_engine.py`: Structured offline agronomic knowledge records, healthy care guidance, and inconclusive/rejected recommendation handling.
- `report_generator.py`: Offline ReportLab A4 PDF report generator supporting both validated diagnoses and inconclusive/rejected screening reports.
- `app.py`: Multi-crop Streamlit responsive web interface.

---

## 2. Data Flow Diagram — Level 0 (Context Diagram)

```mermaid
flowchart LR
    Farmer["Farmer / Agronomist / Student"] -->|"Leaf Image + Crop Selection / Model Version"| System["AgriShield v2.0 Offline AI System"]
    System -->|"Diagnosis, Confidence, Safeguard Alerts & IPM Guidance"| Farmer
    System -->|"A4 PDF Crop Diagnosis Report"| Farmer
    Datasets["Open Agricultural Datasets (PlantVillage, Mendeley, AgML, PlantDoc)"] -->|"Offline Training & Validation Pipeline"| System
```

---

## 3. Data Flow Diagram — Level 1

```mermaid
flowchart TD
    U["User Upload / Camera / Sample"] --> P1["1.0 File & Quality Validator (image_validation.py)"]
    P1 -->|"Valid Leaf Image"| P2["2.0 Architecture-Matched Preprocessor (predict.py)"]
    P1 -->|"Blurry / Dark / Non-Leaf / Corrupt"| REJ["Rejected / Inconclusive Handler"]
    P2 --> P3["3.0 CNN Classifier (MobileNetV2 / V3 / EfficientNet)"]
    MReg[("Model Registry & Weights (models/v1, models/v2)")] --> P3
    P3 -->|"Softmax Probabilities"| P4["4.0 OOD Entropy & Crop-Mismatch Evaluator"]
    P4 -->|"Uncertain / OOD"| REJ
    P4 -->|"Validated Prediction"| P5["5.0 Recommendation Engine (recommendation_engine.py)"]
    KB[("Offline Knowledge Base (knowledge_base/)")] --> P5
    P5 --> P6["6.0 Streamlit UI & ReportLab PDF Generator"]
    REJ --> P6
```

---

## 4. UML Use Case Diagram

```mermaid
flowchart LR
    User(["Farmer / Researcher"])
    Admin(["ML Engineer / Student"])

    User --> UC1["Select Model Version (v1.0 / v2.0)"]
    User --> UC2["Select Crop or Auto-Detect Mode"]
    User --> UC3["Upload / Capture / Pick Sample Leaf"]
    User --> UC4["View Diagnosis, Confidence & Alternatives"]
    User --> UC5["Review IPM Treatment, Prevention & Timeline"]
    User --> UC6["Download A4 PDF Report"]
    User --> UC7["Search Supported Crop Library"]
    User --> UC8["Inspect Model Performance & Dataset Registry"]

    Admin --> UC9["Curate, Deduplicate & Split Multi-Crop Datasets"]
    Admin --> UC10["Train & Evaluate CNN Models (Local / Colab)"]
```

---

## 5. Activity Diagram (Inference & Rejection Workflow)

```mermaid
flowchart TD
    A(["Start"]) --> B["Receive Uploaded / Camera / Sample Image"]
    B --> C{"Valid File Type, Size <= 15MB & Safe Decode?"}
    C -- No --> E1["Display Safe File Error & Stop"]
    C -- Yes --> D{"Passes Resolution, Brightness, Contrast, Sharpness & Foliage Checks?"}
    D -- No --> R1["Reject Input: Issue Inconclusive Warning (No Diagnosis/Treatment)"]
    D -- Yes --> F["Resize 224x224 & Apply Model Preprocess"]
    F --> G["Run CNN Forward Pass (Softmax)"]
    G --> H{"Passes Confidence, Margin & Entropy OOD Gate?"}
    H -- No --> R1
    H -- Yes --> I{"Matches Manual Crop Selection?"}
    I -- No --> M1["Flag Crop Discrepancy + Show Scoped Candidates"]
    I -- Yes --> K["Fetch Knowledge Record & Build IPM Bundle"]
    M1 --> K
    K --> L["Render UI Dashboard & Enable PDF Export"]
    R1 --> L2["Render Inconclusive Notice & Optional Inconclusive PDF"]
```

---

## 6. Sequence Diagram

```mermaid
sequenceDiagram
    actor User
    participant UI as Streamlit UI (app.py)
    participant Val as image_validation.py
    participant Pred as predict.py
    participant Rec as recommendation_engine.py
    participant PDF as report_generator.py

    User->>UI: Select crop mode & upload leaf image
    UI->>Val: validate_uploaded_file_metadata & safe_open_rgb_image
    Val-->>UI: RGB Image (in-memory)
    UI->>Pred: predict_image(image, version, selected_crop)
    Pred->>Val: assess_image_quality(rgb_image)
    alt Fails quality or OOD entropy gate
        Val-->>Pred: Reject input
        Pred-->>UI: PredictionResult(is_rejected=True)
        UI->>Rec: build_inconclusive_recommendation_bundle()
        UI-->>User: Warning + safe next steps (no treatment)
    else Valid leaf prediction
        Pred->>Pred: preprocess_image + model.predict()
        Pred-->>UI: PredictionResult(label, confidence, probabilities)
        UI->>Rec: generate_full_recommendation(...)
        Rec-->>UI: Complete IPM, prevention & timeline bundle
        UI->>PDF: generate_diagnosis_pdf(...)
        PDF-->>UI: A4 PDF bytes (offline)
        UI-->>User: Interactive diagnosis + PDF download button
    end
```
