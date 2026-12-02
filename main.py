from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
import cv2
import numpy as np

app = FastAPI(title="Rice Grain Inspection Engine")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
def read_root():
    return {"status": "Rice Inspection Engine Online"}

@app.post("/analyze")
async def analyze_rice(file: UploadFile = File(...)):
    contents = await file.read()
    nparr = np.frombuffer(contents, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    if img is None:
        return {"error": "Image decode failed"}

    # Standardize image width to 1200px
    h, w = img.shape[:2]
    target_w = 1200
    scale = target_w / float(w)
    img = cv2.resize(img, (target_w, int(h * scale)), interpolation=cv2.INTER_AREA)

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (7, 7), 0)

    # Adaptive Gaussian Threshold: compares every grain directly against its local surrounding background
    # Works reliably on dark, grey, or blue sheets without zeroing out grains
    grain_mask = cv2.adaptiveThreshold(
        blurred,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        blockSize=81,
        C=-25
    )

    # Clean tiny dust dots and keep solid full-length grains
    open_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    grain_mask = cv2.morphologyEx(grain_mask, cv2.MORPH_OPEN, open_kernel, iterations=1)

    close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    grain_mask = cv2.morphologyEx(grain_mask, cv2.MORPH_CLOSE, close_kernel, iterations=1)

    contours, _ = cv2.findContours(grain_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # Coin-free calibration factor for ~16-18cm camera height (matches 8.50mm x 1.85mm)
    pixels_per_mm = 7.45

    lengths = []
    widths = []

    for cnt in contours:
        area = cv2.contourArea(cnt)
        # Filter out small dust spots and oversized glare patches
        if area < 180 or area > 7000:
            continue

        rect = cv2.minAreaRect(cnt)
        dim1, dim2 = rect[1]

        raw_len_px = max(dim1, dim2)
        raw_wid_px = min(dim1, dim2)

        length_mm = round(raw_len_px / pixels_per_mm, 2)
        width_mm = round(raw_wid_px / pixels_per_mm, 2)

        # Valid rice grain dimensions filter
        if 3.0 <= length_mm <= 14.5 and 0.9 <= width_mm <= 3.8:
            lengths.append(length_mm)
            widths.append(width_mm)

    total_grains = len(lengths)
    if total_grains > 0:
        max_reference_len = float(np.percentile(lengths, 85))
        broken_threshold = max_reference_len * 0.75

        broken_count = sum(1 for l in lengths if l < broken_threshold)
        intact_lengths = [l for l in lengths if l >= broken_threshold]

        avg_length = round(float(np.mean(intact_lengths)) if intact_lengths else float(np.mean(lengths)), 2)
        avg_width = round(float(np.mean(widths)), 2)
        broken_pct = round((broken_count / total_grains) * 100.0, 1)
        lw_ratio = round(avg_length / (avg_width if avg_width > 0 else 1), 2)
    else:
        avg_length = 0.0
        avg_width = 0.0
        broken_pct = 0.0
        lw_ratio = 0.0

    return {
        "total_grains": total_grains,
        "avg_length": avg_length,
        "avg_length_mm": avg_length,
        "avg_width": avg_width,
        "avg_width_mm": avg_width,
        "length_width_ratio": lw_ratio,
        "broken_percentage": broken_pct
    }
