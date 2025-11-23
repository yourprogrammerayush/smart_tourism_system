"""Configuration settings for Smart Tourism System"""

import os
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / 'data'
MODEL_DIR = BASE_DIR / 'models'
OUTPUT_DIR = BASE_DIR / 'outputs'

# Data settings
RAW_DATA_PATH = DATA_DIR / 'raw'
PROCESSED_DATA_PATH = DATA_DIR / 'processed'

# Model settings
RANDOM_SEED = 42
TEST_SIZE = 0.2
VALIDATION_SPLIT = 0.2

# Demand Forecasting
FORECAST_MODELS = ['random_forest', 'gradient_boosting', 'lstm']
ENSEMBLE_WEIGHTS = {'rf': 0.4, 'gb': 0.3, 'lstm': 0.3}

# Recommendation System
N_RECOMMENDATIONS = 10
MIN_RATING = 1
MAX_RATING = 5
EMBEDDING_DIM = 50

# NLP Settings
MAX_FEATURES = 10000
MAX_SEQUENCE_LENGTH = 200
N_TOPICS = 5

# Vision Settings
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 20

# API Settings
API_HOST = "0.0.0.0"
API_PORT = 8000
DEBUG = True

# Destinations
DESTINATIONS = [
    "Goa", "Manali", "Jaipur", "Varanasi", "Kerala",
    "Rishikesh", "Udaipur", "Agra", "Shimla", "Darjeeling"
]

# Feature columns
DEMAND_FEATURES = [
    'year', 'month', 'destination_code', 'month_sin', 'month_cos',
    'quarter', 'avg_temp', 'rainfall', 'has_festival'
]

# Logging
LOG_LEVEL = 'INFO'
LOG_FORMAT = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'

print("✅ Configuration loaded successfully!")