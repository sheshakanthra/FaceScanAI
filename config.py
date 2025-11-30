"""
Configuration file for Face Recognition and Age Estimation System
"""
import os

# Directory paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
TRAIN_DIR = os.path.join(DATA_DIR, "train")
MODELS_DIR = os.path.join(BASE_DIR, "models")
EMBEDDINGS_DIR = os.path.join(MODELS_DIR, "embeddings")

# Model files
CLASSIFIER_MODEL = os.path.join(MODELS_DIR, "face_classifier.pkl")
EMBEDDINGS_FILE = os.path.join(EMBEDDINGS_DIR, "face_embeddings.pkl")
LABELS_FILE = os.path.join(EMBEDDINGS_DIR, "face_labels.pkl")

# Create directories if they don't exist
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(TRAIN_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(EMBEDDINGS_DIR, exist_ok=True)

# Face detection settings
FACE_DETECTION_MODEL = "hog"  # Options: "hog" or "cnn" (cnn is more accurate but slower)
TOLERANCE = 0.6  # Lower is more strict (0.6 is default)

# Age estimation settings
AGE_MODEL = "DeepFace"  # Using DeepFace for age estimation

# Streamlit settings
STREAM_WIDTH = 640
STREAM_HEIGHT = 480
FRAME_SKIP = 2  # Process every Nth frame for better performance

