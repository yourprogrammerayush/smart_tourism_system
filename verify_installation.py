"""Verify all dependencies are installed correctly"""

def check_imports():
    packages = {
        'pandas': 'pd',
        'numpy': 'np',
        'sklearn': 'sklearn',
        'tensorflow': 'tf',
        'torch': 'torch',
        'transformers': 'transformers',
        'nltk': 'nltk',
        'textblob': 'TextBlob',
        'spacy': 'spacy',
        'prophet': 'Prophet',
        'statsmodels': 'statsmodels',
        'PIL': 'Image',
        'cv2': 'cv2',
        'fastapi': 'FastAPI',
        'streamlit': 'st',
        'plotly': 'plotly',
        'matplotlib': 'plt',
        'seaborn': 'sns'
    }
    
    print("🔍 Checking installations...\n")
    
    success = 0
    failed = []
    
    for package, alias in packages.items():
        try:
            if package == 'sklearn':
                import sklearn
            elif package == 'tensorflow':
                import tensorflow as tf
            elif package == 'PIL':
                from PIL import Image
            elif package == 'cv2':
                import cv2
            else:
                exec(f"import {package}")
            
            print(f"✅ {package:20s} - OK")
            success += 1
        except ImportError as e:
            print(f"❌ {package:20s} - FAILED")
            failed.append(package)
    
    print(f"\n{'='*50}")
    print(f"✅ Successfully imported: {success}/{len(packages)}")
    if failed:
        print(f"❌ Failed imports: {', '.join(failed)}")
    else:
        print("🎉 All packages are ready to use!")
    print(f"{'='*50}")

if __name__ == "__main__":
    check_imports()