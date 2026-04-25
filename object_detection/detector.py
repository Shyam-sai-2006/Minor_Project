import cv2
import torch
import numpy as np
from ultralytics import YOLO
from torchvision.ops import nms

class ClassroomDetector:
    def __init__(self, yolo_model_path="yolov8m.pt"): # Reverted to 'm' (Medium) for stable recall
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"[INFO] Initializing Stable Detector on: {self.device}")
        
        self.yolo_model = YOLO(yolo_model_path)
        
        self.midas = torch.hub.load("intel-isl/MiDaS", "DPT_Large")
        self.midas.to(self.device).eval()
        self.transform = torch.hub.load("intel-isl/MiDaS", "transforms").dpt_transform

    def filter_contained_boxes(self, boxes, scores, ioa_threshold=0.85):
        """
        Intersection over Area (IoA) Filter.
        Removes small boxes that are >= 85% inside a larger box (Shoulder Ghosts).
        """
        if len(boxes) <= 1: 
            return boxes
            
        # Calculate areas
        areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        
        # Sort boxes from largest area to smallest area
        order = np.argsort(areas)[::-1]
        
        keep = []
        for i in range(len(order)):
            idx_i = order[i]
            box_i = boxes[idx_i]
            area_i = areas[idx_i]
            
            is_ghost = False
            for idx_keep in keep:
                box_keep = boxes[idx_keep]
                
                # Calculate Intersection
                xx1 = max(box_i[0], box_keep[0])
                yy1 = max(box_i[1], box_keep[1])
                xx2 = min(box_i[2], box_keep[2])
                yy2 = min(box_i[3], box_keep[3])
                
                w = max(0, xx2 - xx1)
                h = max(0, yy2 - yy1)
                intersection = w * h
                
                # IoA: How much of the SMALL box is inside the LARGE box?
                ioa = intersection / float(area_i + 1e-5)
                
                # If 85% of this box is inside a bigger box we already kept, it's a ghost.
                if ioa > ioa_threshold:
                    is_ghost = True
                    break
                    
            if not is_ghost:
                keep.append(idx_i)
                
        return boxes[keep]

    def detect_people(self, frame):
        H, W = frame.shape[:2]
        raw_boxes = []
        raw_scores = []

        # 1. GLOBAL PASS (Your original working settings)
        res = self.yolo_model.predict(frame, imgsz=1280, conf=0.15, iou=0.7, verbose=False)
        for b in res[0].boxes:
            if int(b.cls[0]) == 0:
                raw_boxes.append(b.xyxy[0].cpu().numpy())
                raw_scores.append(float(b.conf[0]))

        # 2. TILING PASS (To find students in the back)
        tile_size, stride = 640, 480
        for y in range(0, H - tile_size + 1, stride):
            for x in range(0, W - tile_size + 1, stride):
                tile = frame[y:y+tile_size, x:x+tile_size]
                res_t = self.yolo_model.predict(tile, imgsz=640, conf=0.15, verbose=False)
                for b in res_t[0].boxes:
                    if int(b.cls[0]) == 0:
                        bx = b.xyxy[0].cpu().numpy()
                        bx[0]+=x; bx[2]+=x; bx[1]+=y; bx[3]+=y
                        raw_boxes.append(bx)
                        raw_scores.append(float(b.conf[0]))

        if not raw_boxes: return np.array([])
        
        # Format for PyTorch NMS safely
        t_boxes = torch.tensor(np.array(raw_boxes), dtype=torch.float32)
        t_scores = torch.tensor(np.array(raw_scores), dtype=torch.float32)
        
        # 3. Standard NMS to remove standard duplicates
        keep_idx = nms(t_boxes, t_scores, 0.45).numpy()
        nms_boxes = t_boxes[keep_idx].numpy()
        nms_scores = t_scores[keep_idx].numpy()
        
        # 4. IoA Filter to remove Shoulder Ghosts
        final_boxes = self.filter_contained_boxes(nms_boxes, nms_scores)
        
        return final_boxes

    def get_depth_map(self, frame):
        img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        input_batch = self.transform(img_rgb).to(self.device)
        with torch.no_grad():
            prediction = self.midas(input_batch)
            prediction = torch.nn.functional.interpolate(
                prediction.unsqueeze(1), size=img_rgb.shape[:2],
                mode="bicubic", align_corners=False).squeeze()
        depth = (prediction - prediction.min()) / (prediction.max() - prediction.min() + 1e-9)
        return depth.cpu().numpy()

    def get_box_depths(self, boxes, depth_map):
        return [float(np.median(depth_map[int(b[3]-(b[3]-b[1])*0.3):int(b[3]), int(b[0]):int(b[2])])) if b[2]>b[0] else 0.0 for b in boxes]