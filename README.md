# Vehicle Blind Spot Detection

Group final project for the **Computer Vision** course (Universitas Udayana). Objects are detected with a YOLO model, and this module decides whether each detection is inside the vehicle's blind spot zone and raises a warning.

**My part:** blind spot zones and the warning logic (`blind_spot.py`).

## What it does
- Reads YOLO detections from `hasil_deteksi_val.csv` (image, class, confidence, bounding box)
- Uses distance estimates when available (column `jarak_m`), otherwise a size-based proximity proxy
- Assigns each detection to a zone and a warning status
- Outputs `hasil_blind_spot.csv`, `ringkasan_blind_spot.csv` and annotated images in `visualisasi/`

## How to run
```bash
pip install pandas opencv-python matplotlib
python blind_spot.py
```

**Tech:** Python, pandas, OpenCV, matplotlib, YOLO detections
