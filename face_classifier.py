"""
Face Recognition Classifier Module
"""
import pickle
import numpy as np
from sklearn.svm import SVC
from sklearn.preprocessing import LabelEncoder
from typing import Optional, Tuple, List
import os
import config

# Try to import with fallbacks
try:
    from face_utils import FaceDetector
except ImportError:
    try:
        from face_utils_opencv import FaceDetector
    except ImportError:
        raise ImportError("Could not import face detection module")


class FaceClassifier:
    """Handles face recognition using trained classifier"""
    
    def __init__(self):
        """Initialize face classifier"""
        self.classifier = None
        self.label_encoder = LabelEncoder()
        self.face_detector = FaceDetector()
        self.is_trained = False
        self.load_classifier()
    
    def train(self, embeddings: np.ndarray, labels: List[str]):
        """
        Train the face recognition classifier
        
        Args:
            embeddings: Array of face embeddings (N x 128)
            labels: List of corresponding person names
        """
        if len(embeddings) == 0 or len(labels) == 0:
            raise ValueError("Cannot train with empty embeddings or labels")
        
        # Encode labels
        encoded_labels = self.label_encoder.fit_transform(labels)
        
        # Train SVM classifier
        self.classifier = SVC(kernel='linear', probability=True)
        self.classifier.fit(embeddings, encoded_labels)
        
        self.is_trained = True
        
        # Save classifier
        self.save_classifier()
    
    def predict(self, embedding: np.ndarray) -> Tuple[Optional[str], float]:
        """
        Predict identity from face embedding
        
        Args:
            embedding: Face embedding (128-dimensional vector)
            
        Returns:
            Tuple of (predicted_name, confidence_score) or (None, 0.0) if not trained
        """
        if not self.is_trained or self.classifier is None:
            return None, 0.0
        
        try:
            # Reshape if needed
            if embedding.ndim == 1:
                embedding = embedding.reshape(1, -1)
            
            # Predict
            prediction = self.classifier.predict(embedding)
            probabilities = self.classifier.predict_proba(embedding)
            
            # Get confidence (max probability)
            confidence = float(np.max(probabilities))
            
            # Decode label
            predicted_label = self.label_encoder.inverse_transform(prediction)[0]
            
            return predicted_label, confidence
            
        except Exception as e:
            print(f"Prediction error: {str(e)}")
            return None, 0.0
    
    def predict_batch(self, embeddings: List[np.ndarray]) -> List[Tuple[Optional[str], float]]:
        """
        Predict identities for multiple embeddings
        
        Args:
            embeddings: List of face embeddings
            
        Returns:
            List of (predicted_name, confidence) tuples
        """
        results = []
        for embedding in embeddings:
            result = self.predict(embedding)
            results.append(result)
        return results
    
    def save_classifier(self):
        """Save the trained classifier to disk"""
        if not self.is_trained or self.classifier is None:
            return
        
        try:
            # Save classifier
            with open(config.CLASSIFIER_MODEL, 'wb') as f:
                pickle.dump({
                    'classifier': self.classifier,
                    'label_encoder': self.label_encoder
                }, f)
            print(f"Classifier saved to {config.CLASSIFIER_MODEL}")
        except Exception as e:
            print(f"Error saving classifier: {str(e)}")
    
    def load_classifier(self):
        """Load the trained classifier from disk"""
        if not os.path.exists(config.CLASSIFIER_MODEL):
            print(f"No trained classifier found at {config.CLASSIFIER_MODEL}")
            return
        
        try:
            with open(config.CLASSIFIER_MODEL, 'rb') as f:
                data = pickle.load(f)
                self.classifier = data['classifier']
                self.label_encoder = data['label_encoder']
                self.is_trained = True
            print(f"Classifier loaded from {config.CLASSIFIER_MODEL}")
        except Exception as e:
            print(f"Error loading classifier: {str(e)}")
            self.is_trained = False

