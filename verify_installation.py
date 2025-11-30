"""
Verification script to check if all dependencies are installed correctly
"""
import sys

def check_import(module_name, package_name=None):
    """Check if a module can be imported"""
    if package_name is None:
        package_name = module_name
    
    try:
        __import__(module_name)
        print(f"✅ {package_name}")
        return True
    except ImportError as e:
        print(f"❌ {package_name} - {str(e)}")
        return False

def main():
    """Check all required dependencies"""
    print("=" * 60)
    print("Verifying Installation")
    print("=" * 60)
    print()
    
    dependencies = [
        ("streamlit", "Streamlit"),
        ("cv2", "OpenCV"),
        ("numpy", "NumPy"),
        ("PIL", "Pillow"),
        ("sklearn", "scikit-learn"),
        ("face_recognition", "face_recognition"),
        ("deepface", "DeepFace"),
        ("dlib", "dlib"),
    ]
    
    results = []
    for module, name in dependencies:
        result = check_import(module, name)
        results.append(result)
    
    print()
    print("=" * 60)
    
    if all(results):
        print("✅ All dependencies are installed correctly!")
        print()
        print("You can now:")
        print("  1. Add training images to data/train/")
        print("  2. Run: python train.py")
        print("  3. Run: streamlit run app.py")
    else:
        print("❌ Some dependencies are missing!")
        print()
        print("Please install missing dependencies:")
        print("  pip install -r requirements.txt")
        print()
        print("Note: If dlib installation fails, try:")
        print("  conda install -c conda-forge dlib")
        print("  or")
        print("  pip install dlib-binary")
    
    print("=" * 60)
    
    return all(results)

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)

