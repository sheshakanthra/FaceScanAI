# Quick Test Setup Guide

## Current Status

✅ **Basic dependencies installed:**
- Streamlit
- OpenCV
- NumPy
- scikit-learn
- Pillow
- Pandas

⚠️ **Optional dependencies (for better accuracy):**
- `face_recognition` - Requires dlib (needs C++ build tools)
- `deepface` - Requires TensorFlow (not available for Python 3.14 yet)

**Good news:** The application works with fallback modules using OpenCV!

## Testing the Application

### Option 1: Test without training data (Face detection + age estimation only)

1. **Run the Streamlit app:**
   ```bash
   streamlit run app.py
   ```

2. The app will show:
   - ✅ Face detection (will work)
   - ✅ Age estimation (simplified version)
   - ⚠️ Face recognition (will show "Unknown" until trained)

### Option 2: Test with training data (Full functionality)

1. **Prepare training images:**
   ```
   data/train/
     person1/
       image1.jpg
       image2.jpg
       ...
     person2/
       image1.jpg
       ...
   ```

2. **Train the model:**
   ```bash
   python train.py
   ```

3. **Run the app:**
   ```bash
   streamlit run app.py
   ```

## Quick Test with Sample Images

If you have photos on your computer, you can:

1. Create folders in `data/train/` with person names
2. Copy 3-5 photos of each person into their folder
3. Run `python train.py`
4. Run `streamlit run app.py`

## Notes

- The current setup uses OpenCV's Haar Cascade for face detection (works but less accurate than dlib)
- Age estimation uses simple heuristics (less accurate than DeepFace)
- Face recognition will work once you train it with your data

For production use, consider:
- Installing dlib and face_recognition for better face detection
- Using a Python version that supports TensorFlow for better age estimation

