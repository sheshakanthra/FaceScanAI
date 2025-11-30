"""
Simple Age Estimation Module (Alternative to DeepFace)
Uses basic image features for age estimation
"""
import cv2
import numpy as np
from typing import Optional, Tuple


class AgeEstimator:
    """Handles age estimation from face images using simple heuristics"""
    
    def __init__(self):
        """Initialize age estimator"""
        self.model_name = "Simple"
    
    def predict_age(self, image: np.ndarray, face_location: Optional[Tuple[int, int, int, int]] = None) -> Optional[int]:
        """
        Predict age from a face image using simple heuristics
        Note: This is a simplified version. For production, use DeepFace or a trained model.
        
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
                padding = 20
                top = max(0, top - padding)
                left = max(0, left - padding)
                bottom = min(image.shape[0], bottom + padding)
                right = min(image.shape[1], right + padding)
                face_image = image[top:bottom, left:right]
            else:
                face_image = image
            
            if face_image.size == 0:
                return None
            
            # Convert to grayscale
            gray = cv2.cvtColor(face_image, cv2.COLOR_BGR2GRAY)
            
            # Simple age estimation based on face features
            # This is a placeholder - real age estimation requires trained models
            
            # Estimate based on face size (larger faces might indicate closer/more prominent)
            face_area = gray.shape[0] * gray.shape[1]
            
            # Detect edges (wrinkles increase with age)
            edges = cv2.Canny(gray, 50, 150)
            edge_density = np.sum(edges > 0) / face_area
            
            # Skin texture analysis (simplified)
            # Older faces tend to have more texture variation
            laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
            
            # Simple heuristic: combine features
            # This is very basic and not accurate - just for demonstration
            base_age = 25
            
            # Adjust based on edge density (more edges = older)
            age_adjustment = int(edge_density * 1000)
            
            # Adjust based on texture variation
            texture_adjustment = int(laplacian_var / 10)
            
            estimated_age = base_age + age_adjustment + texture_adjustment
            
            # Clamp to reasonable range
            estimated_age = max(18, min(80, estimated_age))
            
            return int(estimated_age)
            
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

