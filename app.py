"""
Streamlit Application for Real-time Face Recognition and Age Estimation
"""
import streamlit as st
import cv2
import numpy as np
from PIL import Image
import time
from typing import Optional, Tuple
import config

# Try to import with fallbacks
try:
    from face_utils import FaceDetector
    FACE_RECOGNITION_AVAILABLE = True
except ImportError:
    try:
        from face_utils_opencv import FaceDetector
        FACE_RECOGNITION_AVAILABLE = False
    except ImportError:
        st.error("Could not import face detection module")
        st.stop()

try:
    from age_estimator import AgeEstimator
    DEEPFACE_AVAILABLE = True
except ImportError:
    try:
        from age_estimator_simple import AgeEstimator
        DEEPFACE_AVAILABLE = False
    except ImportError:
        st.error("Could not import age estimation module")
        st.stop()

from face_classifier import FaceClassifier


# Page configuration
st.set_page_config(
    page_title="Face Recognition & Age Estimation",
    page_icon="👤",
    layout="wide"
)

# Initialize session state
if 'camera_active' not in st.session_state:
    st.session_state.camera_active = False
if 'frame_count' not in st.session_state:
    st.session_state.frame_count = 0
if 'last_processing_time' not in st.session_state:
    st.session_state.last_processing_time = 0


def draw_face_info(image: np.ndarray, face_location: Tuple[int, int, int, int], 
                   name: Optional[str], age: Optional[int], confidence: float) -> np.ndarray:
    """
    Draw bounding box and information on face
    
    Args:
        image: Input image
        face_location: Face location tuple (top, right, bottom, left)
        name: Recognized person name
        age: Predicted age
        confidence: Recognition confidence
        
    Returns:
        Image with annotations
    """
    top, right, bottom, left = face_location
    
    # Draw bounding box
    color = (0, 255, 0) if name else (0, 0, 255)
    cv2.rectangle(image, (left, top), (right, bottom), color, 2)
    
    # Prepare text
    if name:
        label = f"{name} ({age} years)" if age else name
        if confidence < 1.0:
            label += f" ({confidence:.1%})"
    else:
        label = "Unknown"
        if age:
            label += f" ({age} years)"
    
    # Calculate text size and position
    font = cv2.FONT_HERSHEY_DUPLEX
    font_scale = 0.6
    thickness = 1
    (text_width, text_height), baseline = cv2.getTextSize(label, font, font_scale, thickness)
    
    # Draw background for text
    cv2.rectangle(
        image,
        (left, top - text_height - 10),
        (left + text_width, top),
        color,
        -1
    )
    
    # Draw text
    cv2.putText(
        image,
        label,
        (left, top - 5),
        font,
        font_scale,
        (255, 255, 255),
        thickness
    )
    
    return image


def process_frame(frame: np.ndarray, face_detector: FaceDetector, 
                 classifier: FaceClassifier, age_estimator: AgeEstimator) -> np.ndarray:
    """
    Process a single frame for face recognition and age estimation
    
    Args:
        frame: Input frame (BGR format)
        face_detector: Face detector instance
        classifier: Face classifier instance
        age_estimator: Age estimator instance
        
    Returns:
        Annotated frame
    """
    # Detect faces
    face_locations = face_detector.detect_faces(frame)
    
    if not face_locations:
        return frame
    
    # Encode faces
    encodings, _ = face_detector.encode_faces(frame)
    
    # Process each face
    for i, (face_location, encoding) in enumerate(zip(face_locations, encodings)):
        # Predict identity
        name, confidence = classifier.predict(encoding)
        
        # Predict age
        age = age_estimator.predict_age(frame, face_location)
        
        # Draw information
        frame = draw_face_info(frame, face_location, name, age, confidence)
    
    return frame


def main():
    """Main application function"""
    st.title("👤 Real-time Face Recognition & Age Estimation")
    st.markdown("---")
    
    # Sidebar
    with st.sidebar:
        st.header("⚙️ Settings")
        
        # Check if classifier is trained
        classifier = FaceClassifier()
        if not classifier.is_trained:
            st.warning("⚠️ No trained classifier found!")
            st.info("Please run the training script first:")
            st.code("python train.py")
            st.stop()
        
        st.success("✅ Classifier loaded successfully")
        
        # Performance settings
        st.subheader("Performance")
        frame_skip = st.slider("Frame Skip", 1, 5, config.FRAME_SKIP, 
                              help="Process every Nth frame (higher = faster but less smooth)")
        
        detection_model = st.selectbox(
            "Face Detection Model",
            ["hog", "cnn"],
            index=0 if config.FACE_DETECTION_MODEL == "hog" else 1,
            help="HOG is faster, CNN is more accurate"
        )
        
        st.markdown("---")
        st.subheader("📊 Statistics")
        stats_placeholder = st.empty()
    
    # Main content area
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("📹 Live Video Feed")
        video_placeholder = st.empty()
        
        # Control buttons
        col_start, col_stop, col_info = st.columns([1, 1, 2])
        
        with col_start:
            start_button = st.button("▶️ Start Camera", type="primary")
        
        with col_stop:
            stop_button = st.button("⏹️ Stop Camera")
        
        with col_info:
            if start_button:
                st.session_state.camera_active = True
                st.rerun()
            if stop_button:
                st.session_state.camera_active = False
                if 'cap' in st.session_state:
                    st.session_state.cap.release()
                    del st.session_state.cap
                st.rerun()
    
    with col2:
        st.subheader("ℹ️ Information")
        info_placeholder = st.empty()
        
        st.markdown("### How to Use:")
        st.markdown("""
        1. Click **Start Camera** to begin
        2. Position your face in front of the camera
        3. The system will detect and recognize faces
        4. Age and identity will be displayed
        """)
        
        st.markdown("### Training Data:")
        st.markdown(f"Training directory: `{config.TRAIN_DIR}`")
        st.markdown("""
        To add new faces:
        1. Create a folder with the person's name
        2. Add multiple photos of that person
        3. Run `python train.py`
        """)
    
    # Initialize components (only once)
    if 'face_detector' not in st.session_state:
        st.session_state.face_detector = FaceDetector(model=detection_model)
    else:
        # Update model if changed
        if detection_model != st.session_state.face_detector.model:
            st.session_state.face_detector = FaceDetector(model=detection_model)
    
    if 'age_estimator' not in st.session_state:
        st.session_state.age_estimator = AgeEstimator()
    
    # Use Streamlit's camera input for better compatibility
    if st.session_state.camera_active:
        # Use OpenCV VideoCapture in a loop with st.rerun
        if 'cap' not in st.session_state:
            st.session_state.cap = cv2.VideoCapture(0)
            if st.session_state.cap.isOpened():
                st.session_state.cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.STREAM_WIDTH)
                st.session_state.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.STREAM_HEIGHT)
                st.session_state.processing_times = []
                st.session_state.frame_count = 0
            else:
                st.error("❌ Could not open camera. Please check your webcam connection.")
                st.session_state.camera_active = False
                st.stop()
        
        # Read frame
        ret, frame = st.session_state.cap.read()
        
        if ret:
            # Process frame (skip frames for performance)
            if st.session_state.frame_count % frame_skip == 0:
                start_time = time.time()
                processed_frame = process_frame(
                    frame, 
                    st.session_state.face_detector, 
                    classifier, 
                    st.session_state.age_estimator
                )
                processing_time = time.time() - start_time
                st.session_state.processing_times.append(processing_time)
                
                # Keep only last 10 processing times
                if len(st.session_state.processing_times) > 10:
                    st.session_state.processing_times = st.session_state.processing_times[-10:]
                
                # Convert BGR to RGB for display
                display_frame = cv2.cvtColor(processed_frame, cv2.COLOR_BGR2RGB)
                
                # Display frame
                video_placeholder.image(display_frame, channels="RGB", use_container_width=True)
                
                # Update statistics
                if len(st.session_state.processing_times) > 0:
                    avg_time = np.mean(st.session_state.processing_times)
                    fps = 1.0 / avg_time if avg_time > 0 else 0
                    
                    with stats_placeholder.container():
                        st.metric("FPS", f"{fps:.1f}")
                        st.metric("Processing Time", f"{avg_time*1000:.1f} ms")
            
            st.session_state.frame_count += 1
            
            # Rerun to get next frame
            time.sleep(0.03)  # Small delay for smoother video
            st.rerun()
        else:
            st.error("❌ Failed to read from camera")
            if 'cap' in st.session_state:
                st.session_state.cap.release()
                del st.session_state.cap
            st.session_state.camera_active = False
    
    else:
        # Show placeholder when camera is off
        placeholder_image = np.zeros((config.STREAM_HEIGHT, config.STREAM_WIDTH, 3), dtype=np.uint8)
        cv2.putText(placeholder_image, "Camera Inactive", 
                   (config.STREAM_WIDTH//2 - 150, config.STREAM_HEIGHT//2),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        video_placeholder.image(placeholder_image, channels="BGR", use_container_width=True)
        
        with info_placeholder.container():
            st.info("👆 Click 'Start Camera' to begin")


if __name__ == "__main__":
    main()

