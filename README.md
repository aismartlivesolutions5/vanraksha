# VanRaksha — Forest Encroachment Detection

Detect and quantify forest encroachment in satellite imagery using NDVI analysis and a deep-learning U-Net model.

**Target area:** Andhra Pradesh Forest (PT Circle), India  
**Time period:** 2020 → 2024  
**Imagery:** Multi-band `.img` raster tiles

---

## Pipeline Overview

The pipeline runs in three phases:

| Phase | Steps | Time |
|-------|-------|------|
| 1 — NDVI Detection | 02 → 04 → 11 → convert | ~15 min |
| 2 — AI Training (optional) | 05 → 06 | ~1.5 hrs |
| 3 — AI Inference | 07 → 08 | ~15 min |

---

## Quick Start

### Prerequisites

- Python 3.8+
- At least 15 GB free disk space
- Satellite `.img` tiles placed in the project folder
- AOI boundary file: `PT_Circle_FBL_kml.kmz`

### Install dependencies

```bash
pip install -r requirements.txt
```

> For CPU-only machines: `pip install -r requirements_cpu.txt`

---

## Phase 1 — NDVI-Based Detection (15 minutes)

```bash
# Step 1: Identify which band is Red / NIR
python 02_guess_red_nir.py

# Step 2: Build pre/post comparison stack clipped to AOI
python 03_make_prepost_stack_AOI.py

# Step 3: Compute NDVI change and generate weak labels
python 04_make_weak_labels_AOI.py

# Step 4: Vectorize polygons and produce area report
python 11_vectorize_area_report.py

# Step 5: Export to KML for Google Earth
python convert_to_kml.py
```

**Outputs** saved to `AOI_outputs/vector_report/`:
- `encroachment_polygons.geojson`
- `encroachment_area_report.csv`
- `encroachment_map.kml`

---

## Phase 2 — Train AI Model (optional, ~1.5 hours)

```bash
python 05_make_patches_npz.py   # Create training patches
python 06_train_unet.py         # Train U-Net (GPU recommended)
```

Model saved to `models/unet_best_v2.pth`.

---

## Phase 3 — AI Inference (15 minutes)

```bash
python 07_infer_full_AOI.py                    # Run model on full AOI
python 08_create_visualizations_with_bboxes.py # Generate visualizations
```

**Outputs** saved to `AOI_outputs/visualizations/`:
- `03_detection_with_bboxes.png` — detected areas with red bounding boxes
- `04_probability_heatmap.png` — model confidence map
- `05_before_after_comparison.png` — side-by-side comparison

---

## Utility Scripts

| Script | Purpose |
|--------|---------|
| `inspect_raster.py` | Inspect raster metadata and band statistics |
| `08_quick_preview.py` | Quick visual preview of a raster |
| `09_export_kmz.py` | Export results as KMZ |
| `10_post_filter_encroachment.py` | Post-process and filter detections |
| `11_preview_encroachment.py` | Preview detected encroachment areas |
| `12_report.py` | Generate final summary report |

---

## Project Structure

```
vanraksha/
├── 02_guess_red_nir.py
├── 03_make_prepost_stack_AOI.py
├── 04_make_weak_labels_AOI.py
├── 05_make_patches_npz.py
├── 06_train_unet.py
├── 07_infer_full_AOI.py
├── 08_create_visualizations_with_bboxes.py
├── 09_export_kmz.py
├── 10_post_filter_encroachment.py
├── 11_vectorize_area_report.py
├── 12_report.py
├── convert_to_kml.py
├── inspect_raster.py
├── PT_Circle_FBL_kml.kmz          # AOI boundary (tracked)
├── requirements.txt
├── requirements_cpu.txt
├── QUICK_REFERENCE.txt
└── STEP_BY_STEP_EXECUTION_GUIDE.txt
```

> Satellite `.img` tiles, model weights (`.pth`), and generated outputs are excluded from git via `.gitignore`.

---

## Troubleshooting

| Error | Fix |
|-------|-----|
| `ModuleNotFoundError` | `pip install -r requirements.txt` |
| File not found | Run steps in order — each step depends on the previous |
| Out of memory | Reduce `BATCH_SIZE` in `06_train_unet.py` |
| Disk space error | Free at least 15 GB or change `OUT_DIR` to another drive |
