# Hybrid Computer Vision Pipeline

A high-performance "Gated Inference" system for Industrial Quality Assurance. This pipeline uses a lightweight OpenCV "Gatekeeper" to filter frames for motion and clarity before triggering a heavyweight YOLOv8 "Expert" detector.

## Architecture

1.  **Stage 1: The Gatekeeper** (CPU - OpenCV)
    *   **Motion Detection**: MOG2 Background Subtraction.
    *   **Clarity Check**: Laplacian Variance.
    *   Only frames with detected motion AND sufficient clarity are passed to Stage 2.

2.  **Stage 2: The Expert** (CPU/Edge - YOLOv8 ONNX)
    *   **Object Detection**: YOLOv8 Nano (exported to ONNX for speed).
    *   **Logging**: Detections are logged to an SQLite database asynchronously.

3.  **Dashboard** (Streamlit)
    *   Real-time monitoring of defects and system performance.

## Files

*   `main.py`: Primary pipeline entry point.
*   `gatekeeper.py`: Stage 1 logic.
*   `detector.py`: Stage 2 logic and ONNX export.
*   `database.py`: SQLite logging handler.
*   `dashboard.py`: Streamlit analytics dashboard.
*   `benchmark.py`: Performance comparison tool.

## Installation

1.  Create a conda environment (optional but recommended):
    ```bash
    conda create -n sentinai_env python=3.9
    conda activate sentinai_env
    ```

2.  Install dependencies:
    ```bash
    pip install -r requirements.txt
    ```

    *Alternatively, you can install packages manually:*
    ```bash
    pip install opencv-python ultralytics onnx onnxruntime streamlit pandas imutils plotly
    ```

## Usage

### 1. Run the Pipeline
```bash
# Run with default settings (Webcam 0, PyTorch model)
python main.py

# Run with ONNX model (faster)
# Note: First run benchmark.py or detector.export_onnx() to generate the file
python main.py --model yolov8n.onnx
```

### 2. Run the Dashboard
Open a separate terminal and run:
```bash
streamlit run dashboard.py
```

### 3. Run Benchmarks
To compare PyTorch vs ONNX inference speeds:
```bash
python benchmark.py
```
This will generate `benchmark_report.md` with the results.

## Key Features
*   **Threaded Database I/O**: The main video loop is never blocked by database writes.
*   **Edge Optimization**: Designed to run efficiently on CPU using ONNX Runtime.
*   **Modular Design**: Components are decoupled for easy maintenance.
