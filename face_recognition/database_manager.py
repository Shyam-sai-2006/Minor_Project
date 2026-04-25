import os, pickle, cv2, numpy as np
from face_recognition.recognizer import FaceRecognizer

class DatabaseManager:
    def __init__(self, db_folder="database", cache_path="data/face_features.pkl"):
        self.db_folder, self.cache_path = db_folder, cache_path
        self.face_db = {}
        self.recognizer = FaceRecognizer()

    def build_or_load(self, force_rebuild=False):
        if os.path.exists(self.cache_path) and not force_rebuild:
            with open(self.cache_path, 'rb') as f: self.face_db = pickle.load(f)
        else:
            self.face_db = self._process_folder()
            os.makedirs(os.path.dirname(self.cache_path), exist_ok=True)
            with open(self.cache_path, 'wb') as f: pickle.dump(self.face_db, f)
        return self.face_db

    def _process_folder(self):
        temp_embeddings = {}
        if not os.path.exists(self.db_folder): return {}
        for img_name in os.listdir(self.db_folder):
            name = "_".join(img_name.split("_")[:-1]) if "_" in img_name else img_name.split(".")[0]
            img = cv2.imread(os.path.join(self.db_folder, img_name))
            if img is None: continue
            face_img, _ = self.recognizer.extract_face(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            if face_img is not None:
                if name not in temp_embeddings: temp_embeddings[name] = []
                temp_embeddings[name].append(self.recognizer.get_embedding(face_img))
        return {name: np.mean(embs, axis=0) for name, embs in temp_embeddings.items()}