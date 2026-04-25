import cv2
import torch
import numpy as np
from ultralytics import YOLO
from torchvision.ops import nms

class ClassroomDetector:
    def __init__(self, yolo_model_path="yolov8m.pt"):
        if torch.cuda.is_available():
            self.device = torch.device("cuda")
        elif torch.backends.mps.is_available():
            self.device = torch.device("mps")
        else:
            self.device = torch.device("cpu")
            
        print(f"[INFO] Loading detection models on: {self.device}")
        self.yolo_model = YOLO(yolo_model_path)
        self.midas = torch.hub.load("intel-isl/MiDaS", "DPT_Large")
        self.midas.to(self.device)
        self.midas.eval()
        midas_transforms = torch.hub.load("intel-isl/MiDaS", "transforms")
        self.transform = midas_transforms.dpt_transform

    def detect_people(self, frame):
        H, W = frame.shape[:2]
        boxes = []
        scores = []
        results = self.yolo_model.predict(frame, imgsz=1280, conf=0.15, iou=0.7, verbose=False)
        for r in results:
            for b in r.boxes:
                if int(b.cls[0]) == 0:
                    boxes.append(b.xyxy[0].cpu().numpy())
                    scores.append(float(b.conf[0]))
        tile_size = 640
        stride = 480
        for y in range(0, H - tile_size + 1, stride):
            for x in range(0, W - tile_size + 1, stride):
                tile = frame[y:y+tile_size, x:x+tile_size]
                results = self.yolo_model.predict(tile, imgsz=640, conf=0.10, verbose=False)
                for r in results:
                    for b in r.boxes:
                        if int(b.cls[0]) == 0:
                            bx = b.xyxy[0].cpu().numpy()
                            bx[0] += x; bx[2] += x; bx[1] += y; bx[3] += y
                            boxes.append(bx)
                            scores.append(float(b.conf[0]))
        if len(boxes) == 0: return np.array([])
        boxes_tensor = torch.tensor(np.array(boxes))
        scores_tensor = torch.tensor(scores)
        keep = nms(boxes_tensor, scores_tensor, 0.45)
        return boxes_tensor[keep].numpy()

    def get_depth_map(self, frame):
        img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        input_batch = self.transform(img_rgb).to(self.device)
        with torch.no_grad():
            prediction = self.midas(input_batch)
            prediction = torch.nn.functional.interpolate(
                prediction.unsqueeze(1), size=img_rgb.shape[:2],
                mode="bicubic", align_corners=False).squeeze()
        depth = prediction.cpu().numpy()
        depth = (depth - depth.min()) / (depth.max() - depth.min() + 1e-9)
        return depth

    def get_box_depths(self, boxes, depth_map):
        values = []
        for b in boxes:
            x1, y1, x2, y2 = map(int, b)
            y_start = max(0, int(y2 - (y2 - y1) * 0.30))
            region = depth_map[y_start:y2, x1:x2]
            values.append(float(np.median(region)) if region.size > 0 else 0.0)
        return values