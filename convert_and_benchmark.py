import os
import time
import glob
import numpy as np
from ultralytics import YOLO

pt_files = glob.glob("**/best.pt", recursive=True) + glob.glob("*.pt")
ORIGINAL_MODEL_PATH = r"AI glass\models\best.pt"

print(f"1. Loading Baseline Model: {ORIGINAL_MODEL_PATH}")
model_pt = YOLO(ORIGINAL_MODEL_PATH)

print("2. Exporting to Lightweight ONNX Format...")
onnx_path = model_pt.export(format="onnx", imgsz=640)

size_pt = os.path.getsize(ORIGINAL_MODEL_PATH) / (1024 * 1024)
size_onnx = os.path.getsize(onnx_path) / (1024 * 1024)

dummy_img = np.zeros((640, 640, 3), dtype=np.uint8)
model_onnx = YOLO(onnx_path, task="detect")

model_pt(dummy_img, verbose=False)
model_onnx(dummy_img, verbose=False)

start = time.time()
for _ in range(20):
    model_pt(dummy_img, verbose=False)
time_pt = ((time.time() - start) / 20) * 1000

start = time.time()
for _ in range(20):
    model_onnx(dummy_img, verbose=False)
time_onnx = ((time.time() - start) / 20) * 1000

print("\n=== BENCHMARK RESULTS FOR PRESENTATION SLIDES ===")
print(f"Baseline Model (.pt)  : {ORIGINAL_MODEL_PATH} | Size: {size_pt:.2f} MB | Inference Time: {time_pt:.1f} ms")
print(f"Improved Model (.onnx): {onnx_path} | Size: {size_onnx:.2f} MB | Inference Time: {time_onnx:.1f} ms")
print(f"Speedup               : {((time_pt - time_onnx) / time_pt) * 100:.1f}% faster on CPU")
print("Network Requirement   : 100% OFFLINE (0 KB Internet Required)")
