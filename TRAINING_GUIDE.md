# Training Data Guide

## Directory Structure

Organize your training images in the following structure:

```
data/
  train/
    person1/
      image1.jpg
      image2.jpg
      image3.jpg
      ...
    person2/
      image1.jpg
      image2.jpg
      ...
    John_Doe/
      photo1.jpg
      photo2.jpg
      ...
```

## Best Practices

### 1. Image Quality
- ✅ Use clear, well-lit images
- ✅ Face should be clearly visible
- ✅ Avoid heavily filtered or edited images
- ❌ Avoid blurry or low-resolution images

### 2. Image Variety
- Include different angles (front, side, slightly turned)
- Different lighting conditions
- Different expressions (smiling, neutral, etc.)
- Different times/days (if possible)

### 3. Quantity
- **Minimum**: 3-5 images per person
- **Recommended**: 10-20 images per person
- **Optimal**: 20+ images per person

### 4. Naming
- Folder names will be used as person identifiers
- Use clear, descriptive names (e.g., "John_Doe" or "John_Doe_001")
- Avoid special characters that might cause issues

### 5. Supported Formats
- `.jpg` / `.jpeg`
- `.png`
- `.bmp`
- `.gif`

## Example Workflow

1. **Collect Images**
   ```bash
   # Create directory for a person
   mkdir -p data/train/John_Doe
   
   # Copy images to the directory
   cp photos/john_*.jpg data/train/John_Doe/
   ```

2. **Verify Structure**
   ```bash
   # Check your structure
   tree data/train/
   ```

3. **Run Training**
   ```bash
   python train.py
   ```

4. **Check Results**
   - Training will show how many images were processed
   - Check for any warnings about missing faces
   - Model will be saved automatically

## Troubleshooting

### "No face detected" warnings
- Ensure face is clearly visible
- Try cropping images to focus on face
- Check image quality and resolution

### Poor recognition accuracy
- Add more training images
- Ensure variety in training images
- Check that all images show the same person

### Training fails
- Verify directory structure is correct
- Check that images are valid (not corrupted)
- Ensure at least one person directory exists

