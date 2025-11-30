"""
Face Detection and Embedding Utilities using OpenCV (Alternative to face_recognition)
"""
import cv2
import numpy as np
from typing import List, Tuple, Optional
import config
import os


class FaceDetector:
    """Handles face detection and encoding using OpenCV"""
    
    def __init__(self, model: str = "hog"):
        """
        Initialize face detector
        
        Args:
            model: "hog" or "cnn" (for compatibility, but uses OpenCV DNN)
        """
        self.model = model
        # Load OpenCV DNN face detector
        self.face_net = None
        self._load_face_detector()
    
    def _load_face_detector(self):
        """Load OpenCV DNN face detector"""
        try:
            # Try to use OpenCV DNN face detector
            prototxt_path = "models/deploy.prototxt"
            model_path = "models/res10_300x300_ssd_iter_140000.caffemodel"
            
            if os.path.exists(prototxt_path) and os.path.exists(model_path):
                self.face_net = cv2.dnn.readNetFromCaffe(prototxt_path, model_path)
                self.detection_method = "dnn"
            else:
                # Fallback to Haar Cascade
                cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
                self.face_cascade = cv2.CascadeClassifier(cascade_path)
                self.detection_method = "haar"
        except Exception as e:
            print(f"Warning: Could not load DNN face detector, using Haar Cascade: {e}")
            cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
            self.face_cascade = cv2.CascadeClassifier(cascade_path)
            self.detection_method = "haar"
    
    def detect_faces(self, image: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """
        Detect faces in an image
        
        Args:
            image: Input image (BGR format from OpenCV)
            
        Returns:
            List of face locations as (top, right, bottom, left) tuples
        """
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        face_locations = []
        
        if self.detection_method == "dnn" and self.face_net is not None:
            # Use DNN detector
            (h, w) = image.shape[:2]
            blob = cv2.dnn.blobFromImage(cv2.resize(image, (300, 300)), 1.0, (300, 300), (104.0, 177.0, 123.0))
            self.face_net.setInput(blob)
            detections = self.face_net.forward()
            
            for i in range(0, detections.shape[2]):
                confidence = detections[0, 0, i, 2]
                if confidence > 0.5:
                    box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
                    (startX, startY, endX, endY) = box.astype("int")
                    # Convert to (top, right, bottom, left) format
                    face_locations.append((startY, endX, endY, startX))
        else:
            # Use Haar Cascade
            faces = self.face_cascade.detectMultiScale(gray, 1.1, 4)
            for (x, y, w, h) in faces:
                # Convert to (top, right, bottom, left) format
                face_locations.append((y, x + w, y + h, x))
        
        return face_locations
    
    def encode_face(self, image: np.ndarray, face_location: Optional[Tuple[int, int, int, int]] = None) -> Optional[np.ndarray]:
        """
        Generate face encoding/embedding using simple feature extraction
        Note: This is a simplified version. For production, use face_recognition library.
        
        Args:
            image: Input image (BGR format)
            face_location: Optional face location tuple. If None, uses first detected face
            
        Returns:
            128-dimensional face encoding (simplified) or None if no face found
        """
        if face_location is None:
            face_locations = self.detect_faces(image)
            if not face_locations:
                return None
            face_location = face_locations[0]
        
        top, right, bottom, left = face_location
        face_image = image[top:bottom, left:right]
        
        if face_image.size == 0:
            return None
        
        # Resize to standard size
        face_resized = cv2.resize(face_image, (128, 128))
        
        # Convert to grayscale
        gray = cv2.cvtColor(face_resized, cv2.COLOR_BGR2GRAY)
        
        # Simple feature extraction (histogram + LBP-like features)
        # This is a placeholder - real embeddings would use a trained CNN
        hist = cv2.calcHist([gray], [0], None, [64], [0, 256])
        hist = hist.flatten()
        
        # Pad to 128 dimensions (simplified embedding)
        if len(hist) < 128:
            embedding = np.pad(hist, (0, 128 - len(hist)), 'constant')
        else:
            embedding = hist[:128]
        
        # Normalize
        embedding = embedding / (np.linalg.norm(embedding) + 1e-8)
        
        return embedding
    
    def encode_faces(self, image: np.ndarray) -> Tuple[List[np.ndarray], List[Tuple[int, int, int, int]]]:
        """
        Detect and encode all faces in an image
        
        Args:
            image: Input image (BGR format)
            
        Returns:
            Tuple of (encodings list, face_locations list)
        """
        face_locations = self.detect_faces(image)
        
        if not face_locations:
            return [], []
        
        encodings = []
        for face_location in face_locations:
            encoding = self.encode_face(image, face_location)
            if encoding is not None:
                encodings.append(encoding)
        
        return encodings, face_locations

