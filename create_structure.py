import os

structure = [
    "smart_tourism_system",
    "smart_tourism_system/data/raw",
    "smart_tourism_system/data/processed",
    "smart_tourism_system/models",
    "smart_tourism_system/src",
    "smart_tourism_system/tests",
    "smart_tourism_system/notebooks",
    "smart_tourism_system/dashboard",
    "smart_tourism_system/static/css",
    "smart_tourism_system/static/images",
    "smart_tourism_system/outputs/reports",
    "smart_tourism_system/outputs/visualizations",
    "smart_tourism_system/outputs/predictions",
]

files = [
    "smart_tourism_system/main.py",
    "smart_tourism_system/requirements.txt",
    "smart_tourism_system/config.py",
    "smart_tourism_system/README.md",
    "smart_tourism_system/data/sample_data.csv",
    
    "smart_tourism_system/models/demand_forecaster.pkl",
    "smart_tourism_system/models/recommender.pkl",
    "smart_tourism_system/models/vision_model.h5",

    "smart_tourism_system/src/__init__.py",
    "smart_tourism_system/src/data_generator.py",
    "smart_tourism_system/src/demand_forecasting.py",
    "smart_tourism_system/src/recommendation.py",
    "smart_tourism_system/src/nlp_processor.py",
    "smart_tourism_system/src/vision_models.py",
    "smart_tourism_system/src/optimization.py",
    "smart_tourism_system/src/api.py",

    "smart_tourism_system/tests/test_forecasting.py",
    "smart_tourism_system/tests/test_recommendation.py",

    "smart_tourism_system/notebooks/01_data_exploration.ipynb",
    "smart_tourism_system/notebooks/02_model_training.ipynb",
    "smart_tourism_system/notebooks/03_visualization.ipynb",

    "smart_tourism_system/dashboard/app.py"
]

for folder in structure:
    os.makedirs(folder, exist_ok=True)

for f in files:
    open(f, "a").close()

print("Project structure created successfully!")
