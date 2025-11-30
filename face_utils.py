"""
Face Detection and Embedding Utilities
"""
import face_recognition
import cv2
import numpy as np
from typing import List, Tuple, Optional
import config


class FaceDetector:
    """Handles face detection and encoding"""
    
    def __init__(self, model: str = config.FACE_DETECTION_MODEL):
        """
        Initialize face detector
        
        Args:
            model: "hog" for faster processing or "cnn" for better accuracy
        """
        self.model = model
    
    def detect_faces(self, image: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """
        Detect faces in an image
        
        Args:
            image: Input image (BGR format from OpenCV)
            
        Returns:
            List of face locations as (top, right, bottom, left) tuples
        """
        # Convert BGR to RGB
        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Detect faces
        face_locations = face_recognition.face_locations(rgb_image, model=self.model)
        
        return face_locations
    
    def encode_face(self, image: np.ndarray, face_location: Optional[Tuple[int, int, int, int]] = None) -> Optional[np.ndarray]:
        """
        Generate face encoding/embedding
        
        Args:
            image: Input image (BGR format)
            face_location: Optional face location tuple. If None, uses first detected face
            
        Returns:
            128-dimensional face encoding or None if no face found
        """
        # Convert BGR to RGB
        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Get face location if not provided
        if face_location is None:
            face_locations = face_recognition.face_locations(rgb_image, model=self.model)
            if not face_locations:
                return None
            face_location = face_locations[0]
        
        # Generate encoding
        encodings = face_recognition.face_encodings(rgb_image, [face_location])
        
        if encodings:
            return encodings[0]
        return None
    
    def encode_faces(self, image: np.ndarray) -> Tuple[List[np.ndarray], List[Tuple[int, int, int, int]]]:
        """
        Detect and encode all faces in an image
        
        Args:
            image: Input image (BGR format)
            
        Returns:
            Tuple of (encodings list, face_locations list)
        """
        # Convert BGR to RGB
        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Detect faces
        face_locations = face_recognition.face_locations(rgb_image, model=self.model)
        
        if not face_locations:
            return [], []
        
        # Generate encodings
        encodings = face_recognition.face_encodings(rgb_image, face_locations)
        
        return encodings, face_locations

