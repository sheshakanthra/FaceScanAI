# Face Recognition & Age Estimation System

A complete real-time AI application that uses a webcam feed to detect human faces, recognize person identities, and predict their age. Built with Deep Learning models for face embeddings and age estimation, featuring a Streamlit-based web UI.

## Features

- 🎥 **Real-time Face Detection**: Detects multiple faces in live webcam feed
- 👤 **Face Recognition**: Identifies known persons using trained classifier
- 🎂 **Age Estimation**: Predicts age using DeepFace model
- 🖥️ **Modern Web UI**: Beautiful Streamlit interface with live video display
- 📊 **Performance Metrics**: Real-time FPS and processing time statistics
- 🔧 **Easy Training**: Simple script to train on custom datasets

## System Requirements

- Python 3.8 or higher
- Webcam/Camera
- Windows/Linux/macOS

## Installation

1. **Clone or download this repository**

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

   **Note**: On Windows, you may need to install `dlib` separately:
   ```bash
   pip install dlib
   ```
   
   If you encounter issues with `dlib`, you can install it using conda:
   ```bash
   conda install -c conda-forge dlib
   ```

3. **Prepare your training data**:
   - Create a `data/train/` directory
   - Create subdirectories for each person you want to recognize
   - Add multiple photos of each person in their respective folder
   
   Example structure:
   ```
   data/
     train/
       person1/
         image1.jpg
         image2.jpg
         image3.jpg
       person2/
         image1.jpg
         image2.jpg
       ...
   ```

## Usage

### 1. Train the Model

First, train the face recognition system on your dataset:

```bash
python train.py
```

This will:
- Load images from `data/train/`
- Generate face embeddings for each person
- Train a classifier to recognize faces
- Save the trained model to `models/`

**Training Tips**:
- Use 5-10+ images per person for better accuracy
- Include images with different angles, lighting, and expressions
- Ensure faces are clearly visible in images
- Use good quality images (not too blurry)

### 2. Run the Application

Start the Streamlit web application:

```bash
streamlit run app.py
```

The application will open in your default web browser.

### 3. Use the Application

1. Click **"Start Camera"** to begin the webcam feed
2. Position faces in front of the camera
3. The system will:
   - Detect faces in real-time
   - Recognize known persons (if trained)
   - Estimate age for each face
   - Display name and age on the video feed

## Project Structure

```
FacescanAI/
├── app.py                 # Main Streamlit application
├── train.py              # Training script
├── face_utils.py         # Face detection and embedding utilities
├── face_classifier.py    # Face recognition classifier
├── age_estimator.py      # Age estimation module
├── config.py             # Configuration settings
├── requirements.txt      # Python dependencies
├── README.md             # This file
├── data/
│   └── train/            # Training images (create this)
│       ├── person1/
│       ├── person2/
│       └── ...
└── models/
    ├── face_classifier.pkl      # Trained classifier (generated)
    └── embeddings/
        ├── face_embeddings.pkl  # Face embeddings (generated)
        └── face_labels.pkl      # Person labels (generated)
```

## Configuration

You can modify settings in `config.py`:

- `FACE_DETECTION_MODEL`: "hog" (faster) or "cnn" (more accurate)
- `TOLERANCE`: Face recognition tolerance (lower = more strict)
- `STREAM_WIDTH` / `STREAM_HEIGHT`: Camera resolution
- `FRAME_SKIP`: Process every Nth frame (for performance)

## How It Works

1. **Face Detection**: Uses `face_recognition` library (dlib) to detect faces
2. **Face Embeddings**: Generates 128-dimensional vectors representing each face
3. **Face Recognition**: Uses SVM classifier to match embeddings with known identities
4. **Age Estimation**: Uses DeepFace model to predict age from face images
5. **Real-time Processing**: Processes webcam frames and displays results

## Troubleshooting

### Camera not working
- Ensure your webcam is connected and not being used by another application
- Try changing the camera index in `app.py` (change `cv2.VideoCapture(0)` to `cv2.VideoCapture(1)`)

### Poor recognition accuracy
- Add more training images per person
- Use higher quality images
- Ensure good lighting in training images
- Try using "cnn" model for better accuracy (slower)

### Installation issues
- Make sure you have Python 3.8+
- For dlib issues on Windows, use conda or pre-built wheels
- Install OpenCV dependencies if needed

### Age estimation not working
- DeepFace downloads models on first use (requires internet)
- Ensure face is clearly visible and well-lit
- Age estimation may be less accurate for very young or very old faces

## Performance Tips

- Use "hog" model for faster processing (default)
- Increase "Frame Skip" in the UI for better performance
- Reduce camera resolution in `config.py` for slower systems
- Close other applications to free up resources

## License

This project is open source and available for educational and commercial use.

## Acknowledgments

- `face_recognition` library by Adam Geitgey
- `DeepFace` library for age estimation
- `Streamlit` for the web framework
- `OpenCV` for computer vision operations

