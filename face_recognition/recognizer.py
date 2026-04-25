import cv2
import numpy as np
from mtcnn import MTCNN
from keras_facenet import FaceNet

class FaceRecognizer:
    def __init__(self):
        print("[INFO] Loading Face Recognition models...")
        self.detector = MTCNN()
        self.embedder = FaceNet()

    def extract_face(self, image):
        # Prevent feeding empty or non-existent arrays
        if image is None or image.size == 0:
            return None, None
        
        # Prevent TF Convolution error on tiny images
        h, w = image.shape[:2]
        if h < 20 or w < 20:
            return None, None

        # Catch underlying Keras/TF empty output exceptions
        try:
            results = self.detector.detect_faces(image)
        except Exception:
            return None, None

        if not results:
            return None, None
            
        # Get the largest detected face box
        results = sorted(results, key=lambda x: x['box'][2] * x['box'][3], reverse=True)
        x, y, bw, bh = map(abs, results[0]['box'])
        
        face = image[y:y+bh, x:x+bw]
        
        # Final shape sanity check before resizing
        if face.size == 0 or face.shape[0] == 0 or face.shape[1] == 0:
            return None, None
            
        return cv2.resize(face, (160, 160)), (x, y, bw, bh)

    def get_embedding(self, face_img):
        face_img = face_img.astype('float32')
        return self.embedder.embeddings(np.expand_dims(face_img, axis=0))[0]

    def identify(self, person_crop, database, threshold=0.9):
        # Block invalid crops at the entry point
        if person_crop is None or person_crop.size == 0:
            return "Unknown", float("inf"), None

        img_rgb = cv2.cvtColor(person_crop, cv2.COLOR_BGR2RGB)
        face_img, face_box = self.extract_face(img_rgb)
        
        if face_img is None:
            return "Unknown", float("inf"), None
            
        emb = self.get_embedding(face_img)
        
        min_dist, identity = float("inf"), "Unknown"
        
        # Compare embedding to database
        for name, db_emb in database.items():
            dist = np.linalg.norm(emb - db_emb)
            if dist < min_dist:
                min_dist, identity = dist, name
                
        return (identity if min_dist <= threshold else "Unknown"), min_dist, face_box