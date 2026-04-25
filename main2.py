import os
import cv2
import pandas as pd
from tqdm import tqdm
from datetime import timedelta

from object_detection.detector import ClassroomDetector
from object_detection.row_estimator import RowEstimator, RowStabilizer
from face_recognition.database_manager import DatabaseManager
from face_recognition.recognizer import FaceRecognizer

def process_video(input_path, output_path, csv_output_path):
    if not os.path.exists(input_path):
        print(f"❌ ERROR: Video file NOT found at {input_path}")
        return

    db_manager = DatabaseManager(db_folder="database", cache_path="data/face_features.pkl")
    face_db = db_manager.build_or_load()
    
    detector = ClassroomDetector()
    face_recognizer = FaceRecognizer()
    row_estimator = RowEstimator()
    row_stabilizer = RowStabilizer()
    
    cap = cv2.VideoCapture(input_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w, h, fps = int(cap.get(3)), int(cap.get(4)), cap.get(5)
    out = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))

    logs = []
    print(f"✅ Starting optimized processing. Applying Ghost-Suppression...")

    for frame_idx in tqdm(range(total_frames), desc="Processing"):
        ret, frame = cap.read()
        if not ret: break
        
        timestamp = str(timedelta(seconds=frame_idx/fps))
        boxes = detector.detect_people(frame)
        
        if len(boxes) > 0:
            depth_map = detector.get_depth_map(frame)
            depth_values = detector.get_box_depths(boxes, depth_map)
            stable_rows = row_stabilizer.update(boxes, row_estimator.estimate(boxes, depth_values))
            
            for b, d, r in zip(boxes, depth_values, stable_rows):
                x1, y1, x2, y2 = map(int, b)
                box_h = y2 - y1
                
                # Layer 3: Depth-Height Ratio Sanity Check
                # If depth 'd' is high (>0.7, meaning close), height must be significant.
                # This kills small detections appearing on the shoulders of front-row people.
                if d > 0.6 and box_h < (h * 0.25): 
                    continue # Discard small ghosts in the foreground

                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w, x2), min(h, y2)
                
                crop = frame[y1:y2, x1:x2]
                name, dist, _ = face_recognizer.identify(crop, face_db)

                # Logging
                logs.append({
                    "Frame": frame_idx, "Timestamp": timestamp, "Student_Name": name,
                    "Face_Dist": round(float(dist), 3) if dist != float('inf') else "N/A",
                    "Row": r + 1, "Depth_Score": round(float(d), 3)
                })

                color = (0, 255, 0) if name != "Unknown" else (0, 165, 255)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(frame, f"{name} | R{r+1}", (x1, y1-10), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 2)
        
        out.write(frame)
        
    cap.release()
    out.release()
    if logs: pd.DataFrame(logs).to_csv(csv_output_path, index=False)
    print(f"🏁 Process Complete. Ghosts suppressed. Saved to {output_path}")

if __name__ == "__main__":
    process_video("data/input/video.mp4", "output/final_output.mp4", "output/analytics_report.csv")