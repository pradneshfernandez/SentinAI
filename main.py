import cv2
import time
import threading
import queue
import argparse
from gatekeeper import Gatekeeper
from detector import Detector
from database import Database

# Global queue for database logging to prevent blocking the main loop
db_queue = queue.Queue()

def db_worker():
    """Worker thread to handle database insertions."""
    db = Database()
    while True:
        item = db_queue.get()
        if item is None:
            break
        class_id, confidence = item
        db.log_defect(class_id, confidence)
        db_queue.task_done()

# Start DB worker thread
db_thread = threading.Thread(target=db_worker, daemon=True)
db_thread.start()

def main():
    parser = argparse.ArgumentParser(description="Hybrid Computer Vision Pipeline")
    parser.add_argument("--source", type=int, default=0, help="Video source (default: 0)")
    parser.add_argument("--model", type=str, default="yolov8n.pt", help="YOLO model path")
    parser.add_argument("--onnx", action="store_true", help="Use ONNX model if available")
    args = parser.parse_args()

    # Initialize components
    gatekeeper = Gatekeeper()
    detector = Detector(args.model) 
    
    # If ONNX requested and not yet exported, might need to handle that. 
    # For now, Detector loads what is given. If args.model ends in .onnx, YOLO handles it?
    # Ultralytics YOLO class handles .pt and .onnx mostly transparently, but let's be explicit if needed.
    
    cap = cv2.VideoCapture(args.source)
    if not cap.isOpened():
        print("Error: Could not open video source.")
        return

    # Metrics
    fps_start_time = time.time()
    frame_count = 0
    fps = 0

    print("Pipeline started. Press 'q' to quit.")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame_count += 1
            current_time = time.time()
            if current_time - fps_start_time >= 1.0:
                fps = frame_count / (current_time - fps_start_time)
                frame_count = 0
                fps_start_time = current_time

            # Stage 1: Gatekeeper
            if gatekeeper.process(frame):
                # Stage 2: Expert
                detections = detector.detect(frame)
                
                # Draw detections and log
                for d in detections:
                    label = f"Class: {d['class']} Conf: {d['conf']:.2f}"
                    cv2.rectangle(frame, 
                                  (int(d['box'][0]), int(d['box'][1])), 
                                  (int(d['box'][2]), int(d['box'][3])), 
                                  (0, 255, 0), 2)
                    cv2.putText(frame, label, 
                                (int(d['box'][0]), int(d['box'][1]) - 10), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                    
                    # Log to DB via queue
                    db_queue.put((d['class'], d['conf']))
                
                status_text = f"Expert Active | Detections: {len(detections)}"
                color = (0, 255, 0)
            else:
                status_text = "Gatekeeper: No significant motion/clarity"
                color = (0, 0, 255)

            # Overlay FPS and Status
            cv2.putText(frame, f"FPS: {fps:.2f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            cv2.putText(frame, status_text, (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

            cv2.imshow("Hybrid Pipeline", frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    except KeyboardInterrupt:
        print("Stopping...")
    finally:
        cap.release()
        cv2.destroyAllWindows()
        # Stop DB worker
        db_queue.put(None)
        db_thread.join()

if __name__ == "__main__":
    main()
