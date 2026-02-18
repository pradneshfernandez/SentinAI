import time
import cv2
import numpy as np
from ultralytics import YOLO
import argparse
import os

def benchmark_model(model_path, iterations=100, img_size=640):
    print(f"Benchmarking {model_path}...")
    
    # Load model
    model = YOLO(model_path)
    
    # Create dummy input
    img = np.random.randint(0, 255, (img_size, img_size, 3), dtype=np.uint8)
    
    # Warmup
    print("Warming up...")
    for _ in range(10):
        model(img, verbose=False)
        
    # Benchmark
    print(f"Running {iterations} iterations...")
    start_time = time.time()
    for _ in range(iterations):
        model(img, verbose=False)
    end_time = time.time()
    
    total_time = end_time - start_time
    avg_inference = total_time / iterations * 1000  # ms
    fps = iterations / total_time
    
    print(f"Results for {model_path}:")
    print(f"  Total Time: {total_time:.4f}s")
    print(f"  Avg Inference: {avg_inference:.4f}ms")
    print(f"  FPS: {fps:.2f}")
    
    return fps, avg_inference

def main():
    # Ensure model exists
    pt_model = 'yolov8n.pt'
    if not os.path.exists(pt_model):
        print(f"Downloading {pt_model}...")
        YOLO(pt_model)
        
    # Export to ONNX if not exists
    onnx_model = 'yolov8n.onnx'
    if not os.path.exists(onnx_model):
        print(f"Exporting {pt_model} to ONNX...")
        model = YOLO(pt_model)
        model.export(format='onnx')
    
    print("-" * 40)
    pt_fps, pt_time = benchmark_model(pt_model)
    print("-" * 40)
    onnx_fps, onnx_time = benchmark_model(onnx_model)
    print("-" * 40)
    
    speedup = onnx_fps / pt_fps
    
    report = f"""
# Benchmarking Report

## Environment
- Model: YOLOv8 Nano
- Iterations: 100
- Image Size: 640x640

## Results

| Format | FPS | Avg Inference (ms) |
|--------|-----|--------------------|
| PyTorch (.pt) | {pt_fps:.2f} | {pt_time:.2f} |
| ONNX (.onnx) | {onnx_fps:.2f} | {onnx_time:.2f} |

## Conclusion
ONNX is {speedup:.2f}x faster than PyTorch on this machine.
"""
    print(report)
    with open("benchmark_report.md", "w") as f:
        f.write(report)
    print("Report saved to benchmark_report.md")

if __name__ == "__main__":
    main()
