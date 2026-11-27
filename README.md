#  EdgeNutri-INT8: Lightweight & High-Speed Food Calorie Estimator

**Special Project II (專題實作二) — International Bachelor Program in Informatics (IBPI), Yuan Ze University**

An optimized, lightweight, and high-speed food segmentation and calorie estimation pipeline built upon **YOLOv8n-Seg** (*Nutrition5k* baseline). By combining **Dynamic INT8 Quantization**, **320×320 Input Scaling**, **ONNX Runtime**, and **HSV Cooking-Aware Calorie Calibration**, this project significantly reduces model size and CPU inference latency while improving calorie estimation accuracy.

---

## 📊 Performance Comparison (Baseline vs. Improved)

| Evaluation Metric | Baseline (`best.pt`, 640px) | Improved (`INT8 ONNX`, 320px) | Improvement |
| :--- | :---: | :---: | :---: |
| **Model File Size** | `7.11 MB` | **`3.72 MB`** | **`47.6%` Smaller** |
| **CPU Inference Latency** | `71.9 ms` | **`18.1 ms`** | **`74.9%` Latency Drop (`3.98x` Faster)** |
| **Throughput (CPU FPS)** | `13.9 FPS` | **`55.3 FPS`** | **`+41.4 FPS` (`3.98x` Higher)** |
| **Runtime Architecture** | PyTorch FP32 (~2 GB) | **ONNX Runtime INT8 (~15 MB)** | **Edge & Offline Capable** |

---

## 📸 Benchmark & Visual Comparison Results

*(Tarik / drag & drop file screenshot terminal benchmark dan screenshot aplikasi perbandingan kamu tepat di bawah baris ini)*

<img width="543" height="109" alt="Speed   Compression" src="https://github.com/user-attachments/assets/289873d5-9799-4e8e-bd93-6b2c70fe8d98" />
<img width="2171" height="1017" alt="Comparison #2" src="https://github.com/user-attachments/assets/bcd72b42-c12e-4a68-bc15-766f4cdccec1" />
<img width="2112" height="1069" alt="Comparison #1" src="https://github.com/user-attachments/assets/0274968f-dbc0-4a67-b9fe-88cf60a40e7e" />

<img width="795" height="211" alt="Text #2" src="https://github.com/user-attachments/assets/ab209e96-92c7-40e6-b940-136f81bfd5f7" />
<img width="700" height="183" alt="Text #1" src="https://github.com/user-attachments/assets/46255ef3-a21e-4d6a-8016-b85663d82942" />

## 🚀 How to Run

1. **Install Dependencies:**
   ```bash
   pip install ultralytics onnxruntime gradio pillow numpy
   ```
2. **Run Compression & Speed Benchmark:**
   ```bash
   python optimize_speed.py
   ```
3. **Run Side-by-Side Comparison App (`Before vs. After`):**
   ```bash
   python app_improved.py
   ```
4. **Run Standalone Edge App (`INT8 ONNX` Only):**
   ```bash
   python app_final_edge.py
   ```

---

## 📚 Academic & Baseline Attribution
* **Dataset & Research Paper:** Thames et al., *"Nutrition5k: Towards Automatic Nutritional Understanding of Generic Food"*, IEEE/CVF CVPR 2021.
* **Code Baseline:** `Evelyn-Z222/Food-Calorie-Estimator` (YOLOv8n-Seg Nutrition5k implementation).
