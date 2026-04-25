import os
import cv2
import pandas as pd
from tqdm import tqdm
from datetime import timedelta

from object_detection.detector import ClassroomDetector
from object_detection.row_estimator import RowEstimator, RowStabilizer
from face_recognition.database_manager import DatabaseManager
from face_recognition.recognizer import FaceRecognizer

def process_video(input_path, output_path, csv_path):
    if not os.path.exists(input_path):
        print(f"❌ ERROR: Video file NOT found at {input_path}")
        return

    db_manager = DatabaseManager(db_folder="database", cache_path="data/face_features.pkl")
    face_db = db_manager.build_or_load()
    
    detector = ClassroomDetector() 
    face_rec = FaceRecognizer()
    row_estimator = RowEstimator()
    row_stabilizer = RowStabilizer()

    cap = cv2.VideoCapture(input_path)
    w, h, fps = int(cap.get(3)), int(cap.get(4)), cap.get(5)
    out = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))
    
    logs = []
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    for f_idx in tqdm(range(total_frames), desc="Processing Frames"):
        ret, frame = cap.read()
        if not ret: break

        # 1. Detection (IoA filtering is handled inside this call)
        boxes = detector.detect_people(frame)
        
        if len(boxes) > 0:
            # 2. Depth and Row Estimation
            depth_map = detector.get_depth_map(frame)
            depths = detector.get_box_depths(boxes, depth_map)
            raw_rows = row_estimator.estimate(boxes, depths)
            stable_rows = row_stabilizer.update(boxes, raw_rows)

            timestamp = str(timedelta(seconds=f_idx/fps))

            for b, d, r in zip(boxes, depths, stable_rows):
                x1, y1, x2, y2 = map(int, b)

                # Safely bound cropping coordinates
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w, x2), min(h, y2)
                
                # Prevent crashing on impossibly thin boxes
                if (x2 - x1) < 10 or (y2 - y1) < 10:
                    continue

                # 3. Recognition
                crop = frame[y1:y2, x1:x2]
                name, dist, _ = face_rec.identify(crop, face_db)
                
                # 4. Drawing
                color = (0, 255, 0) if name != "Unknown" else (0, 165, 255)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(frame, f"{name} | R{r+1}", (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 2)
                
                # 5. Logging
                logs.append({
                    "Frame": f_idx, 
                    "Timestamp": timestamp, 
                    "Student_Name": name, 
                    "Face_Dist": round(float(dist), 3) if dist != float('inf') else "N/A", 
                    "Row": r + 1, 
                    "Depth_Score": round(float(d), 3)
                })

        out.write(frame)
    
    cap.release()
    out.release()
    
    if logs:
        os.makedirs(os.path.dirname(csv_path), exist_ok=True)
        pd.DataFrame(logs).to_csv(csv_path, index=False)
        print(f"📊 CSV Analytics saved to: {csv_path}")

    print(f"🏁 Video Pipeline Complete! Saved to {output_path}")

if __name__ == "__main__":
    process_video("data/input/video.mp4", "output/final_output.mp4", "output/data.csv")