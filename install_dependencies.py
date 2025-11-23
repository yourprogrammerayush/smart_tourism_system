import subprocess
import sys

def install_packages():
    """Install all required packages"""
    
    packages = [
        # Core
        "pandas==2.1.3",
        "numpy==1.24.3",
        "scikit-learn==1.3.2",
        
        # Deep Learning
        "tensorflow==2.14.0",
        "torch==2.1.0",
        "torchvision==0.16.0",
        
        # NLP
        "transformers==4.35.2",
        "nltk==3.8.1",
        "textblob==0.17.1",
        "spacy==3.7.2",
        "wordcloud==1.9.3",
        
        # Time Series
        "prophet==1.1.5",
        "statsmodels==0.14.0",
        
        # Vision
        "pillow==10.1.0",
        "opencv-python==4.8.1.78",
        
        # API & Web
        "fastapi==0.104.1",
        "uvicorn==0.24.0",
        "streamlit==1.28.2",
        
        # Visualization
        "plotly==5.18.0",
        "matplotlib==3.8.2",
        "seaborn==0.13.0",
        
        # Utilities
        "requests==2.31.0",
        "python-dotenv==1.0.0",
        "psutil==5.9.6",
        "tqdm==4.66.1"
    ]
    
    print("🚀 Installing packages...")
    for package in packages:
        print(f"Installing {package}...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", package])
    
    print("\n✅ All packages installed!")
    
    # Download NLTK data
    print("\n📚 Downloading NLTK data...")
    import nltk
    nltk.download('punkt')
    nltk.download('stopwords')
    nltk.download('averaged_perceptron_tagger')
    
    # Download spaCy model
    print("\n📚 Downloading spaCy model...")
    subprocess.check_call([sys.executable, "-m", "spacy", "download", "en_core_web_sm"])
    
    print("\n✅ Setup complete!")

if __name__ == "__main__":
    install_packages()
    