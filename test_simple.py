"""
Simple test script to verify the application works with OpenCV-only dependencies
"""
import sys
import os

# Try to import with fallbacks
try:
    import face_recognition
    from face_utils import FaceDetector
    FACE_RECOGNITION_AVAILABLE = True
except ImportError:
    print("face_recognition not available, using OpenCV fallback")
    from face_utils_opencv import FaceDetector
    FACE_RECOGNITION_AVAILABLE = False

try:
    from deepface import DeepFace
    from age_estimator import AgeEstimator
    DEEPFACE_AVAILABLE = True
except ImportError:
    print("DeepFace not available, using simple age estimation")
    from age_estimator_simple import AgeEstimator
    DEEPFACE_AVAILABLE = False

import cv2
import numpy as np
from face_classifier import FaceClassifier

def test_basic_functionality():
    """Test basic functionality"""
    print("=" * 60)
    print("Testing Face Recognition & Age Estimation System")
    print("=" * 60)
    print()
    
    # Test face detector
    print("1. Testing Face Detector...")
    try:
        detector = FaceDetector()
        print("   ✅ Face detector initialized")
    except Exception as e:
        print(f"   ❌ Face detector failed: {e}")
        return False
    
    # Test age estimator
    print("2. Testing Age Estimator...")
    try:
        age_est = AgeEstimator()
        print("   ✅ Age estimator initialized")
    except Exception as e:
        print(f"   ❌ Age estimator failed: {e}")
        return False
    
    # Test classifier
    print("3. Testing Face Classifier...")
    try:
        classifier = FaceClassifier()
        if classifier.is_trained:
            print("   ✅ Classifier loaded (trained model found)")
        else:
            print("   ⚠️  Classifier initialized but not trained")
    except Exception as e:
        print(f"   ❌ Classifier failed: {e}")
        return False
    
    # Test camera
    print("4. Testing Camera...")
    try:
        cap = cv2.VideoCapture(0)
        if cap.isOpened():
            ret, frame = cap.read()
            if ret:
                print("   ✅ Camera working")
                cap.release()
            else:
                print("   ⚠️  Camera opened but cannot read frames")
                cap.release()
        else:
            print("   ⚠️  Camera not available (this is okay for testing)")
    except Exception as e:
        print(f"   ⚠️  Camera test failed: {e}")
    
    print()
    print("=" * 60)
    print("Basic functionality test completed!")
    print("=" * 60)
    
    if not FACE_RECOGNITION_AVAILABLE:
        print("\n⚠️  Note: Using OpenCV fallback for face detection")
        print("   For better accuracy, install face_recognition:")
        print("   pip install face-recognition")
        print("   (Requires dlib - may need Visual Studio Build Tools)")
    
    if not DEEPFACE_AVAILABLE:
        print("\n⚠️  Note: Using simple age estimation")
        print("   For better accuracy, install DeepFace:")
        print("   pip install deepface tensorflow")
        print("   (Note: TensorFlow may not be available for Python 3.14)")
    
    return True

if __name__ == "__main__":
    success = test_basic_functionality()
    sys.exit(0 if success else 1)

