# KARAM AI

**Agentic AI-Powered Disaster Assessment and Emergency Response System**

KARAM AI is a local, offline-friendly Python + Streamlit application that analyzes disaster images and drone videos using a 4-agent pipeline to detect people, vehicles, and buildings, assess damage severity, map incident zones, recommend explainable emergency responses, and evaluate georeferencing accuracy.

---

## Project Status

- **Phase 1 (Complete):** Environment setup, folder structure, dependencies, sample rescue bases, and starter Streamlit verification app.
- **Phase 2 (Complete):** Detection Agent (`YOLO-World` / `YOLOv8n` + OpenCV) with image & video upload, bounding boxes, confidence scores, browser-playable H.264 video export, and Windows CPU optimizations.
- **Phase 3 (Complete):** Damage Assessment Agent & Spatial Intelligence Agent (EXIF/GSD pixel-to-GPS projection, interactive Folium disaster map, incident zone clustering, and honest 10 m GCP accuracy audit).
- **Phase 4 (Next):** Emergency Response Planning Agent (High/Medium/Low priorities, routing, CSV/GeoJSON/SQLite export).
- **Phase 5:** End-to-end polish, bundled demo scenario, and Windows verification.

---

## Folder Structure

```text
Karam AI/
├── app.py                  # Main Streamlit web application
├── requirements.txt        # Python dependencies
├── README.md               # Setup and usage guide
├── agents/                 # 4 AI agent modules (Phases 2-4)
├── core/                   # Orchestrator, video, geo, and export utilities
├── data/
│   ├── samples/            # Sample disaster media & benchmark GCPs
│   └── resources.json      # Sample/simulated emergency bases for testing
└── outputs/                # Generated annotated media, CSV, and GeoJSON exports
```

---

## Windows Setup & Run Guide (Beginner-Friendly)

Open **PowerShell** inside the `Karam AI` folder (`c:\Users\Yuvaraj\OneDrive\Desktop\Karam AI`) and run the steps below one at a time.

### 1. Create a Virtual Environment
A virtual environment keeps this project's packages separate from the rest of your computer:

```powershell
python -m venv .venv
```

### 2. Activate the Virtual Environment
```powershell
.\.venv\Scripts\Activate.ps1
```
*(You should see `(.venv)` appear at the start of your PowerShell prompt.)*

> **If Windows blocks script activation:** Run this once in PowerShell and try activating again:
> ```powershell
> Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned
> ```

### 3. Install Dependencies
```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```
*(First-time installation of PyTorch, Ultralytics, and OpenCV may take a few minutes.)*

### 4. Launch the Starter App
```powershell
streamlit run app.py
```
Streamlit will open automatically in your browser (usually at `http://localhost:8501`).

---

## Sample Data & Accuracy Notice

- Any coordinates in `data/resources.json` and bundled demo scenarios are **clearly labeled as sample/simulated data** for hackathon testing.
- **Georeferencing Accuracy (10 m target):** Mean positional error is only reported as verified when measured against actual Ground Control Points (GCPs). Uploads without ground-truth coordinates will display **Unverified**.
