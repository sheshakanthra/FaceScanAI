"""
Training Script for Face Recognition System
Generates face embeddings from a dataset and trains a classifier
"""
import os
import cv2
import numpy as np
import pickle
from pathlib import Path
from typing import List, Tuple
import config

# Try to import with fallbacks
try:
    from face_utils import FaceDetector
except ImportError:
    try:
        from face_utils_opencv import FaceDetector
        print("Warning: Using OpenCV fallback for face detection. For better accuracy, install face_recognition.")
    except ImportError:
        raise ImportError("Could not import face detection module")


def load_training_data(train_dir: str) -> Tuple[List[np.ndarray], List[str]]:
    """
    Load training images and generate embeddings
    
    Args:
        train_dir: Directory containing subdirectories named after each person
        
    Returns:
        Tuple of (embeddings list, labels list)
    """
    embeddings = []
    labels = []
    face_detector = FaceDetector()
    
    # Supported image extensions
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.gif'}
    
    # Iterate through person directories
    person_dirs = [d for d in os.listdir(train_dir) 
                   if os.path.isdir(os.path.join(train_dir, d))]
    
    if not person_dirs:
        raise ValueError(f"No person directories found in {train_dir}")
    
    print(f"Found {len(person_dirs)} person(s) to process...")
    
    for person_name in person_dirs:
        person_dir = os.path.join(train_dir, person_name)
        image_files = [f for f in os.listdir(person_dir) 
                      if os.path.splitext(f.lower())[1] in image_extensions]
        
        if not image_files:
            print(f"Warning: No images found for {person_name}")
            continue
        
        print(f"\nProcessing {person_name} ({len(image_files)} images)...")
        processed_count = 0
        
        for image_file in image_files:
            image_path = os.path.join(person_dir, image_file)
            
            try:
                # Load image
                image = cv2.imread(image_path)
                if image is None:
                    print(f"  Warning: Could not load {image_file}")
                    continue
                
                # Detect and encode face
                encoding = face_detector.encode_face(image)
                
                if encoding is not None:
                    embeddings.append(encoding)
                    labels.append(person_name)
                    processed_count += 1
                else:
                    print(f"  Warning: No face detected in {image_file}")
                    
            except Exception as e:
                print(f"  Error processing {image_file}: {str(e)}")
                continue
        
        print(f"  Successfully processed {processed_count}/{len(image_files)} images")
    
    if len(embeddings) == 0:
        raise ValueError("No face embeddings generated. Check your training data.")
    
    print(f"\nTotal embeddings generated: {len(embeddings)}")
    print(f"Unique persons: {len(set(labels))}")
    
    return embeddings, labels


def save_embeddings(embeddings: List[np.ndarray], labels: List[str]):
    """Save embeddings and labels to disk"""
    # Convert to numpy arrays
    embeddings_array = np.array(embeddings)
    
    # Save embeddings
    with open(config.EMBEDDINGS_FILE, 'wb') as f:
        pickle.dump(embeddings_array, f)
    print(f"\nEmbeddings saved to {config.EMBEDDINGS_FILE}")
    
    # Save labels
    with open(config.LABELS_FILE, 'wb') as f:
        pickle.dump(labels, f)
    print(f"Labels saved to {config.LABELS_FILE}")


def main():
    """Main training function"""
    print("=" * 60)
    print("Face Recognition Training Script")
    print("=" * 60)
    
    # Check if training directory exists
    if not os.path.exists(config.TRAIN_DIR):
        print(f"\nError: Training directory not found: {config.TRAIN_DIR}")
        print("\nPlease create the directory structure:")
        print(f"  {config.TRAIN_DIR}/")
        print("    person1/")
        print("      image1.jpg")
        print("      image2.jpg")
        print("    person2/")
        print("      image1.jpg")
        print("      ...")
        return
    
    try:
        # Load training data
        print(f"\nLoading training data from {config.TRAIN_DIR}...")
        embeddings, labels = load_training_data(config.TRAIN_DIR)
        
        # Save embeddings
        save_embeddings(embeddings, labels)
        
        # Train classifier
        print("\nTraining classifier...")
        from face_classifier import FaceClassifier
        
        classifier = FaceClassifier()
        classifier.train(np.array(embeddings), labels)
        
        print("\n" + "=" * 60)
        print("Training completed successfully!")
        print("=" * 60)
        print(f"\nYou can now run the Streamlit app:")
        print("  streamlit run app.py")
        
    except Exception as e:
        print(f"\nError during training: {str(e)}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()

