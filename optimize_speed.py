import os
import time
import numpy as np
from ultralytics import YOLO
from onnxruntime.quantization import quantize_dynamic, QuantType

BASELINE_PT = r"AI glass\models\best.pt"
ONNX_FP32 = r"AI glass\models\best_320.onnx"
ONNX_INT8 = r"AI glass\models\best_320_int8.onnx"

print("1. Loading Baseline PyTorch Model (640x640)...")
model_pt = YOLO(BASELINE_PT)

print("2. Exporting Lightweight ONNX (320x320)...")
exported_path = model_pt.export(format="onnx", imgsz=320, simplify=True)
if os.path.exists(ONNX_FP32):
    os.remove(ONNX_FP32)
os.rename(exported_path, ONNX_FP32)

print("3. Applying Dynamic INT8 Quantization (Model Compression)...")
quantize_dynamic(
    model_input=ONNX_FP32,
    model_output=ONNX_INT8,
    weight_type=QuantType.QUInt8
)

size_pt = os.path.getsize(BASELINE_PT) / (1024 * 1024)
size_int8 = os.path.getsize(ONNX_INT8) / (1024 * 1024)
size_reduction = ((size_pt - size_int8) / size_pt) * 100

dummy_640 = np.zeros((640, 640, 3), dtype=np.uint8)
dummy_320 = np.zeros((320, 320, 3), dtype=np.uint8)

model_fast = YOLO(ONNX_INT8, task="segment")

for _ in range(5):
    model_pt(dummy_640, imgsz=640, verbose=False)
    model_fast(dummy_320, imgsz=320, verbose=False)

t0 = time.perf_counter()
for _ in range(30):
    model_pt(dummy_640, imgsz=640, verbose=False)
ms_pt = ((time.perf_counter() - t0) / 30) * 1000

t0 = time.perf_counter()
for _ in range(30):
    model_fast(dummy_320, imgsz=320, verbose=False)
ms_fast = ((time.perf_counter() - t0) / 30) * 1000

speedup = ms_pt / ms_fast

print("\n================ SPEED & COMPRESSION BENCHMARK ================")
print(f"Baseline (.pt, 640px)       : Size = {size_pt:.2f} MB | Latency = {ms_pt:.1f} ms ({1000/ms_pt:.1f} FPS)")
print(f"Optimized (.onnx INT8, 320) : Size = {size_int8:.2f} MB | Latency = {ms_fast:.1f} ms ({1000/ms_fast:.1f} FPS)")
print(f"Model Size Reduction        : {size_reduction:.1f}% smaller")
print(f"Inference Speedup           : {speedup:.2f}x faster ({((ms_pt - ms_fast)/ms_pt)*100:.1f}% latency drop)")
print("===============================================================")
