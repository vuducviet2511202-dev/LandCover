from mmseg.apis import RSInferencer
from mmseg.apis.remote_sense_inferencer import RSImage
import os
import time

# ==================================================
# CONFIG
# ==================================================
CONFIG = "/home/ek2025/Projects/LandCover/mask2former_LC_Set1.py"
CHECKPOINT = "/home/ek2025/Projects/LandCover/model/iter_460000.pth"

INPUT_DIR = "/home/ek2025/Projects/LandCover/img"
OUTPUT_DIR = "/home/ek2025/Projects/LandCover/infer"

WINDOW_SIZE = (512, 512)
STRIDE = (256, 256)

BATCH_SIZE = 2
DEVICE = "cuda:0"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ==================================================
# LOG
# ==================================================
def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)

# ==================================================
# LOAD MODEL (ONCE)
# ==================================================
log("Loading RSInferencer...")
inferencer = RSInferencer.from_config_path(
    config_path=CONFIG,
    checkpoint_path=CHECKPOINT,
    batch_size=BATCH_SIZE,
    device=DEVICE
)
log("Model loaded successfully")

# ==================================================
# INFERENCE LOOP (MULTI TIFF)
# ==================================================
for fname in sorted(os.listdir(INPUT_DIR)):
    if not fname.lower().endswith((".tif", ".tiff")):
        continue

    in_path = os.path.join(INPUT_DIR, fname)
    out_path = os.path.join(OUTPUT_DIR, fname)

    log(f">>> Infer: {fname}")

    try:
        rs_img = RSImage(in_path)

        inferencer.run(
            image=rs_img,
            window_size=WINDOW_SIZE,
            strides=STRIDE,
            output_path=out_path   # xuất GeoTIFF
        )

        if os.path.exists(out_path):
            log(f"✔ Saved: {out_path}")
        else:
            log(f"✘ Failed (no output): {fname}")

    except Exception as e:
        log(f"✘ Error with {fname}: {e}")

log("=== ALL DONE ===")
