import numpy as np
from sklearn.cluster import AgglomerativeClustering
from sklearn.preprocessing import MinMaxScaler

class RowEstimator:
    def __init__(self, expected_rows=None):
        self.expected_rows = expected_rows

    def estimate(self, boxes, depth_values):
        if len(depth_values) == 0: return np.array([], dtype=int)
        depths = np.asarray(depth_values, dtype=float)
        bottoms = np.asarray(boxes, dtype=float)[:, 3]
        scaler = MinMaxScaler()
        d = scaler.fit_transform(depths.reshape(-1, 1)).ravel()
        b = scaler.fit_transform(bottoms.reshape(-1, 1)).ravel()
        row_score = 0.80 * d + 0.20 * b
        if self.expected_rows and 1 < self.expected_rows <= len(row_score):
            labels = AgglomerativeClustering(n_clusters=self.expected_rows).fit_predict(row_score.reshape(-1, 1))
        else:
            if len(row_score) == 1: labels = np.array([0])
            else:
                sorted_idx = np.argsort(row_score)
                gaps = np.diff(row_score[sorted_idx])
                thresh = max(np.median(gaps) + 0.75 * np.std(gaps), np.percentile(gaps, 75))
                split_points = np.where(gaps > thresh)[0] + 1
                labels = np.empty(len(row_score), dtype=int)
                start = 0
                for ridx, end in enumerate(list(split_points) + [len(row_score)]):
                    labels[sorted_idx[start:end]] = ridx
                    start = end
        unique = np.unique(labels)
        medians = [np.median(row_score[labels == u]) for u in unique]
        mapping = {unique[o]: i for i, o in enumerate(np.argsort(-np.array(medians)))}
        return np.array([mapping[l] for l in labels], dtype=int)

class RowStabilizer:
    def __init__(self, iou_threshold=0.30):
        self.iou_threshold = iou_threshold
        self.prev_boxes = None
        self.prev_row_ids = None

    def _box_iou(self, box1, box2):
        x1, y1 = max(box1[0], box2[0]), max(box1[1], box2[1])
        x2, y2 = min(box1[2], box2[2]), min(box1[3], box2[3])
        inter = max(0, x2 - x1) * max(0, y2 - y1)
        area1 = (box1[2]-box1[0]) * (box1[3]-box1[1])
        area2 = (box2[2]-box2[0]) * (box2[3]-box2[1])
        return inter / (area1 + area2 - inter + 1e-9)

    def update(self, current_boxes, current_rows):
        if self.prev_boxes is None or len(self.prev_boxes) == 0:
            self.prev_boxes, self.prev_row_ids = current_boxes.copy(), current_rows.copy()
            return current_rows
        stabilized = current_rows.copy()
        for i, cb in enumerate(current_boxes):
            best_iou, best_row = 0.0, None
            for pb, pr in zip(self.prev_boxes, self.prev_row_ids):
                score = self._box_iou(cb, pb)
                if score > best_iou: best_iou, best_row = score, pr
            if best_iou >= self.iou_threshold: stabilized[i] = best_row
        self.prev_boxes, self.prev_row_ids = current_boxes.copy(), stabilized.copy()
        return stabilized