"""
Age Estimation Module using DeepFace
"""
import cv2
import numpy as np
from typing import Optional, Tuple
from deepface import DeepFace
import warnings
warnings.filterwarnings('ignore')


class AgeEstimator:
    """Handles age estimation from face images"""
    
    def __init__(self):
        """Initialize age estimator"""
        self.model_name = "Age"
    
    def predict_age(self, image: np.ndarray, face_location: Optional[Tuple[int, int, int, int]] = None) -> Optional[int]:
        """
        Predict age from a face image
        
        Args:
            image: Input image (BGR format from OpenCV)
            face_location: Optional face location tuple (top, right, bottom, left)
            
        Returns:
            Predicted age as integer or None if prediction fails
        """
        try:
            # Extract face region if location is provided
            if face_location is not None:
                top, right, bottom, left = face_location
                # Add some padding
                padding = 20
                top = max(0, top - padding)
                left = max(0, left - padding)
                bottom = min(image.shape[0], bottom + padding)
                right = min(image.shape[1], right + padding)
                face_image = image[top:bottom, left:right]
            else:
                face_image = image
            
            # Convert BGR to RGB for DeepFace
            rgb_image = cv2.cvtColor(face_image, cv2.COLOR_BGR2RGB)
            
            # Predict age using DeepFace
            result = DeepFace.analyze(
                rgb_image,
                actions=['age'],
                enforce_detection=False,
                silent=True
            )
            
            # Extract age from result
            if isinstance(result, list):
                result = result[0]
            
            age = int(result.get('age', 0))
            return age
            
        except Exception as e:
            print(f"Age prediction error: {str(e)}")
            return None
    
    def predict_ages_batch(self, image: np.ndarray, face_locations: list) -> list:
        """
        Predict ages for multiple faces
        
        Args:
            image: Input image (BGR format)
            face_locations: List of face location tuples
            
        Returns:
            List of predicted ages (None for failed predictions)
        """
        ages = []
        for face_location in face_locations:
            age = self.predict_age(image, face_location)
            ages.append(age)
        return ages

