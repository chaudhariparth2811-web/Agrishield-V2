# AgriShield v2.0 — Installation Guide & User Manual

## 1. System Requirements
- **Operating System:** Windows 10 / 11 (64-bit) — also compatible with Linux/macOS Python 3.11–3.14 environments.
- **Python:** Python 3.11 – 3.14 (tested on Python 3.14.4).
- **RAM:** 8 GB minimum (16 GB+ recommended for local dataset curation and training).
- **Storage:** At least 6 GB free disk space for curated datasets, model artifacts, and virtual environment.
- **Runtime Connectivity:** **100% Offline** after initial setup and model installation.

---

## 2. Local Installation (Windows PowerShell)

1. Navigate to the Version 2 project directory:
   ```powershell
   cd D:\AgriShield_V2
   ```
2. Create and activate an isolated Python virtual environment:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
3. Install required dependencies:
   ```powershell
   pip install -r requirements.txt
   ```
4. Verify the installation and run automated tests:
   ```powershell
   pytest -v
   ```

*(Note: AgriShield Version 1.0 remains preserved in `D:\AgriShield` and `D:\AgriShield_V1_Backup`.)*

---

## 3. Dataset Acquisition & Training (Optional if Pre-Trained Model Is Present)

1. Download open-access datasets and generate deduplicated, leak-free splits:
   ```powershell
   python dataset_utils.py --download-plantvillage --download-crops --download-plantdoc --clean-and-split --max-per-class 500 --export-samples
   ```
2. Check local hardware (CPU / RAM / GPU):
   ```powershell
   python train_model.py --check-hardware
   ```
3. Train AgriShield v2.0 locally (or use `notebooks/AgriShield_V2_Colab_Training.ipynb` on a free Google Colab T4 GPU):
   ```powershell
   python train_model.py --architecture MobileNetV2 --epochs 8 --fine-tune-epochs 4
   ```
4. Evaluate on unseen test and external PlantDoc field images:
   ```powershell
   python evaluate_model.py
   ```

---

## 4. Launching AgriShield v2.0

### Option A: One-Click Windows Launcher
Double-click `START_AGRISHIELD.bat` inside `D:\AgriShield_V2`.

### Option B: Command Line
```powershell
cd D:\AgriShield_V2
.\.venv\Scripts\python.exe -m streamlit run app.py
```
Open the URL printed in the terminal (default `http://localhost:8501`).

---

## 5. User Manual

1. **Select Model Version (Sidebar):**
   - Defaults to **AgriShield v2.0 (Multi-Crop)** when validated; **AgriShield v1.0 (4-Class Prototype)** remains available for comparison or fallback.
2. **Choose Crop Mode:**
   - Leave **Auto-Detect (All Crops)** selected for automatic crop + disease identification, or select a specific crop from the searchable dropdown.
   - If your selected crop disagrees with the model's top prediction, AgriShield warns you transparently without forcing an incorrect label.
3. **Provide a Leaf Image:**
   - Upload a `JPG`, `JPEG`, or `PNG` photo (up to 15 MB), capture one using the **Camera** expander, or select an offline **Demonstration Sample**.
   - Use sharp, well-lit close-ups of a single leaf against a clean background.
4. **Review Results & Safeguards:**
   - If an image is blurry, too dark, overexposed, lacks plant foliage, or triggers out-of-distribution uncertainty, AgriShield rejects it with a clear warning and withholds disease-specific treatments.
   - For valid leaf scans, review **Condition**, **Confidence %** (classification certainty, not severity), **Alternative Predictions**, **Immediate Action Plan**, **IPM/Biological/Label Guidance**, **7 Prevention Measures**, and **Monitoring Schedule**.
5. **Download Offline PDF Report:**
   - Click **Download Crop Diagnosis Report (PDF)** to export an A4 print-ready report containing the Report ID, timestamp, embedded leaf thumbnail, diagnosis, agronomic guidance, references, and AI limitations.
6. **Browse Supported Crops:**
   - Open the **Supported Crop Library** tab and search by crop name, disease, scientific pathogen, or category.
