from ultralytics import YOLO
import cv2
import time

class Detector:
    def __init__(self, model_path='yolov8n.pt'):
        self.model_path = model_path
        # Load the model (downloads automatically if not found)
        self.model = YOLO(model_path)

    def detect(self, frame, conf_threshold=0.5):
        """
        Runs inference on the frame using the loaded YOLO model.
        Returns a list of detections (class_id, confidence, box).
        """
        # verbose=False to keep stdout clean
        results = self.model(frame, conf=conf_threshold, verbose=False)
        detections = []
        for result in results:
            for box in result.boxes:
                detections.append({
                    'class': int(box.cls),
                    'conf': float(box.conf),
                    'box': box.xyxy.tolist()[0] # [x1, y1, x2, y2]
                })
        return detections

    def export_onnx(self):
        """
        Exports the current model to ONNX format.
        """
        try:
            print(f"Exporting {self.model_path} to ONNX...")
            self.model.export(format='onnx')
            print("Model exported to ONNX successfully.")
            return True
        except Exception as e:
            print(f"Error exporting to ONNX: {e}")
            return False
