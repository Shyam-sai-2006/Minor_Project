import os
import cv2
import pandas as pd  # <--- New Import
from tqdm import tqdm
from datetime import timedelta

from object_detection.detector import ClassroomDetector
from object_detection.row_estimator import RowEstimator, RowStabilizer
from face_recognition.database_manager import DatabaseManager
from face_recognition.recognizer import FaceRecognizer

def process_video(input_path, output_path, csv_output_path):
    # 1. Initialize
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

    # --- NEW: Data Logging List ---
    logs = []

    print(f"✅ Processing {total_frames} frames. Logging data to CSV...")

    for frame_idx in tqdm(range(total_frames), desc="Processing"):
        ret, frame = cap.read()
        if not ret: break
        
        # Calculate Timestamp for the CSV
        timestamp = str(timedelta(seconds=frame_idx/fps))

        boxes = detector.detect_people(frame)
        if len(boxes) > 0:
            depth_map = detector.get_depth_map(frame)
            depth_values = detector.get_box_depths(boxes, depth_map)
            stable_rows = row_stabilizer.update(boxes, row_estimator.estimate(boxes, depth_values))
            
            for b, d, r in zip(boxes, depth_values, stable_rows):
                x1, y1, x2, y2 = map(int, b)
                x1, y1, x2, y2 = max(0,x1), max(0,y1), min(w,x2), min(h,y2)
                
                if (x2 - x1) < 20 or (y2 - y1) < 20: continue

                crop = frame[y1:y2, x1:x2]
                name, dist, _ = face_recognizer.identify(crop, face_db)

                # --- NEW: Append to Log ---
                logs.append({
                    "Frame": frame_idx,
                    "Timestamp": timestamp,
                    "Student_Name": name,
                    "Face_Dist": round(float(dist), 3) if dist != float('inf') else "N/A",
                    "Row": r + 1,
                    "Depth_Score": round(float(d), 3),
                    "BBox_x1y1x2y2": [x1, y1, x2, y2]
                })

                # Visuals
                color = (0, 255, 0) if name != "Unknown" else (0, 165, 255)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(frame, f"{name} | R{r+1}", (x1, y1-10), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 2)
        
        out.write(frame)
        
    cap.release()
    out.release()

    # --- NEW: Save CSV ---
    if logs:
        df = pd.DataFrame(logs)
        df.to_csv(csv_output_path, index=False)
        print(f"📊 CSV Analytics saved to: {csv_output_path}")

    print(f"🏁 Video saved to: {output_path}")

if __name__ == "__main__":
    process_video(
        input_path="data/input/video.mp4", 
        output_path="output/final_output.mp4",
        csv_output_path="output/analytics_report.csv" # <--- New argument
    )