"""
AI-Powered Smart Tourism Recommender & Demand Optimizer
Complete Unified Implementation - WINDOWS COMPATIBLE

Author: Ayush Jha
Roll No: 25SCS1003001336
Supervisor: Dr. Lalita Chaudhary
Institution: IILM University, Greater Noida

Run: python main.py
"""

import warnings
warnings.filterwarnings('ignore')

import os
import sys
import json
import pickle
import requests
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Machine Learning
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import TruncatedSVD, LatentDirichletAllocation
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

# Optional libraries
try:
    from textblob import TextBlob
    TEXTBLOB_AVAILABLE = True
except Exception:
    TEXTBLOB_AVAILABLE = False

try:
    import tensorflow as tf
    TF_AVAILABLE = True
except Exception:
    TF_AVAILABLE = False

# ================================================================
# CONFIGURATION
# ================================================================
class Config:
    RANDOM_SEED = 42
    TEST_SIZE = 0.2
    BASE_DIR = Path(__file__).parent
    DATA_DIR = BASE_DIR / 'data'
    MODEL_DIR = BASE_DIR / 'models'
    OUTPUT_DIR = BASE_DIR / 'outputs'

    DESTINATIONS = [
        "Goa", "Manali", "Jaipur", "Varanasi", "Kerala",
        "Rishikesh", "Udaipur", "Agra", "Shimla", "Darjeeling"
    ]

    # Coordinates for weather API (Open-Meteo)
    WEATHER_COORDS = {
        "Goa": (15.2993, 74.1240),
        "Manali": (32.2396, 77.1887),
        "Jaipur": (26.9124, 75.7873),
        "Varanasi": (25.3176, 82.9739),
        "Kerala": (10.8505, 76.2711),
        "Rishikesh": (30.0869, 78.2676),
        "Udaipur": (24.5854, 73.7125),
        "Agra": (27.1767, 78.0081),
        "Shimla": (31.1048, 77.1734),
        "Darjeeling": (27.0360, 88.2627)
    }

    for dir_path in [DATA_DIR, MODEL_DIR, OUTPUT_DIR]:
        dir_path.mkdir(exist_ok=True)

# ================================================================
# MODULE 1: DATA GENERATION
# ================================================================
class DataGenerator:
    def __init__(self, seed=42):
        self.rng = np.random.default_rng(seed)
        np.random.seed(seed)

    def generate_demand_data(self, years=[2021, 2022, 2023, 2024, 2025]):
        data = []
        for year in years:
            for month in range(1, 13):
                for dest in Config.DESTINATIONS:
                    base = self._get_seasonal_base(dest, month)
                    weather_factor = self.rng.uniform(0.85, 1.15)
                    event_boost = 1.5 if self.rng.random() < 0.12 else 1.0
                    year_trend = 1 + (year - 2021) * 0.05

                    visitors = int(base * weather_factor * event_boost * year_trend)
                    visitors = max(visitors + int(self.rng.normal(0, 250)), 400)

                    data.append({
                        'year': year, 'month': month, 'destination': dest,
                        'visitors': visitors,
                        'avg_temp': self._get_temperature(dest, month),
                        'rainfall': self._get_rainfall(dest, month),
                        'has_festival': int(self.rng.random() < 0.15),
                        'hotel_occupancy': min(95, visitors / 50),
                        'avg_stay_days': self.rng.uniform(2, 7)
                    })

        df = pd.DataFrame(data)
        df['date'] = pd.to_datetime(df['year'].astype(str) + '-' + df['month'].astype(str) + '-01')
        return df

    def generate_user_reviews(self, n_users=500, n_reviews=2500):
        users = [f"user_{i:04d}" for i in range(n_users)]
        review_templates = {
            5: ["Absolutely amazing experience! Highly recommended.", "Perfect destination!"],
            4: ["Great place to visit, really enjoyed it.", "Very good experience overall."],
            3: ["Decent place, nothing extraordinary.", "Average experience."],
            2: ["Disappointing, expected much better.", "Not worth the money."],
            1: ["Terrible experience, complete waste.", "Very poor quality."]
        }

        data = []
        for _ in range(n_reviews):
            user = self.rng.choice(users)
            dest = self.rng.choice(Config.DESTINATIONS)
            rating = self.rng.choice([1, 2, 3, 4, 5], p=[0.05, 0.1, 0.2, 0.35, 0.3])
            review_text = self.rng.choice(review_templates[rating])

            data.append({
                'user_id': user, 'destination': dest, 'rating': rating,
                'review': review_text,
                'helpful_votes': int(self.rng.exponential(5)),
                'review_date': datetime.now() - timedelta(days=int(self.rng.integers(0, 730)))
            })

        return pd.DataFrame(data)

    def generate_attraction_metadata(self):
        dest_meta = {
            "Goa": {"type": "beach", "activities": "water sports,nightlife", "cost": 3, "season": "winter"},
            "Manali": {"type": "mountain", "activities": "trekking,skiing", "cost": 2, "season": "summer"},
            "Jaipur": {"type": "heritage", "activities": "monuments,culture", "cost": 2, "season": "winter"},
            "Varanasi": {"type": "spiritual", "activities": "temples,ghats", "cost": 1, "season": "all"},
            "Kerala": {"type": "nature", "activities": "backwaters,ayurveda", "cost": 3, "season": "winter"},
            "Rishikesh": {"type": "adventure", "activities": "rafting,yoga", "cost": 2, "season": "summer"},
            "Udaipur": {"type": "heritage", "activities": "palaces,lakes", "cost": 2, "season": "winter"},
            "Agra": {"type": "heritage", "activities": "monuments,history", "cost": 2, "season": "winter"},
            "Shimla": {"type": "mountain", "activities": "scenic,colonial", "cost": 2, "season": "summer"},
            "Darjeeling": {"type": "mountain", "activities": "tea gardens,views", "cost": 2, "season": "all"}
        }

        data = []
        for dest, meta in dest_meta.items():
            data.append({
                'destination': dest, 'type': meta['type'],
                'activities': meta['activities'],
                'cost_level': meta['cost'], 'best_season': meta['season']
            })

        return pd.DataFrame(data)

    def _get_seasonal_base(self, dest, month):
        patterns = {
            "Goa": {(11, 12, 1, 2): 5500, (6, 7, 8): 1800, "default": 3200},
            "Manali": {(5, 6, 7, 8): 4800, (12, 1, 2): 3200, "default": 2300},
            "Jaipur": {(11, 12, 1, 2): 4200, "default": 3000},
            "Kerala": {(11, 12, 1, 2): 4600, "default": 3300},
        }

        if dest not in patterns:
            return 2800

        for months, base in patterns[dest].items():
            if isinstance(months, tuple) and month in months:
                return base

        return patterns[dest].get("default", 2800)

    def _get_temperature(self, dest, month):
        base = 25
        if month in [12, 1, 2]:
            return base - 10 + self.rng.normal(0, 4)
        elif month in [4, 5, 6]:
            return base + 12 + self.rng.normal(0, 4)
        return base + self.rng.normal(0, 4)

    def _get_rainfall(self, dest, month):
        if month in [6, 7, 8, 9]:
            return self.rng.uniform(150, 350)
        return self.rng.uniform(5, 60)

# ================================================================
# MODULE 2: DEMAND FORECASTING
# ================================================================
class DemandForecaster:
    def __init__(self):
        self.models = {}
        self.dest_encoder = {}
        self.feature_names = None
        self.performance = {}

    def prepare_features(self, df):
        df = df.copy()
        df['destination_code'] = df['destination'].astype('category').cat.codes
        df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
        df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)
        df['quarter'] = (df['month'] - 1) // 3 + 1

        feature_cols = [
            'year', 'month', 'destination_code', 'month_sin', 'month_cos',
            'quarter', 'avg_temp', 'rainfall', 'has_festival'
        ]

        self.feature_names = feature_cols
        return df[feature_cols + ['visitors']], df['destination'].astype('category').cat.categories

    def train_ensemble(self, df):
        print("\n" + "="*60)
        print("TRAINING DEMAND FORECASTING ENSEMBLE")
        print("="*60)

        features_df, categories = self.prepare_features(df)
        self.dest_encoder = {i: cat for i, cat in enumerate(categories)}

        X = features_df[self.feature_names]
        y = features_df['visitors']

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=Config.TEST_SIZE, random_state=Config.RANDOM_SEED
        )

        print("\n[1/3] Training Random Forest...")
        rf_model = RandomForestRegressor(n_estimators=150, max_depth=12, random_state=Config.RANDOM_SEED, n_jobs=-1)
        rf_model.fit(X_train, y_train)
        rf_pred = rf_model.predict(X_test)
        rf_mae = mean_absolute_error(y_test, rf_pred)
        rf_r2 = r2_score(y_test, rf_pred)

        print("[2/3] Training Gradient Boosting...")
        gb_model = GradientBoostingRegressor(n_estimators=150, max_depth=6, random_state=Config.RANDOM_SEED)
        gb_model.fit(X_train, y_train)
        gb_pred = gb_model.predict(X_test)
        gb_mae = mean_absolute_error(y_test, gb_pred)
        gb_r2 = r2_score(y_test, gb_pred)

        print("[3/3] Creating Ensemble...")
        ensemble_pred = 0.55 * rf_pred + 0.45 * gb_pred
        ensemble_mae = mean_absolute_error(y_test, ensemble_pred)
        ensemble_r2 = r2_score(y_test, ensemble_pred)

        self.models['rf'] = rf_model
        self.models['gb'] = gb_model
        self.performance = {
            'rf': {'mae': rf_mae, 'r2': rf_r2},
            'gb': {'mae': gb_mae, 'r2': gb_r2},
            'ensemble': {'mae': ensemble_mae, 'r2': ensemble_r2}
        }

        print("\n" + "-"*60)
        print(f"{'Model':<20} {'MAE':>12} {'R²':>12}")
        print("-"*60)
        print(f"{'Random Forest':<20} {rf_mae:>12.2f} {rf_r2:>12.4f}")
        print(f"{'Gradient Boosting':<20} {gb_mae:>12.2f} {gb_r2:>12.4f}")
        print(f"{'Ensemble':<20} {ensemble_mae:>12.2f} {ensemble_r2:>12.4f}")
        print("-"*60)

        return ensemble_mae

    def predict(self, year, month, destination, **kwargs):
        dest_code = next((k for k, v in self.dest_encoder.items() if v == destination), 0)

        month_sin = np.sin(2 * np.pi * month / 12)
        month_cos = np.cos(2 * np.pi * month / 12)
        quarter = (month - 1) // 3 + 1

        X_new = pd.DataFrame([[
            year, month, dest_code, month_sin, month_cos, quarter,
            kwargs.get('avg_temp', 25), kwargs.get('rainfall', 50), kwargs.get('has_festival', 0)
        ]], columns=self.feature_names)

        rf_pred = self.models['rf'].predict(X_new)[0]
        gb_pred = self.models['gb'].predict(X_new)[0]
        ensemble_pred = 0.55 * rf_pred + 0.45 * gb_pred

        confidence = 'high' if abs(rf_pred - gb_pred) < 400 else 'medium'

        return int(ensemble_pred), {
            'rf_prediction': int(rf_pred),
            'gb_prediction': int(gb_pred),
            'confidence': confidence
        }

# ================================================================
# MODULE 3: RECOMMENDATION SYSTEM
# ================================================================
class HybridRecommender:
    def __init__(self):
        self.user_item_matrix = None
        self.svd_model = None
        self.content_features = None

    def build_collaborative_filter(self, reviews_df):
        print("\n[Recommender] Building Collaborative Filter...")

        pivot = reviews_df.pivot_table(
            index='user_id', columns='destination', values='rating', fill_value=0
        )
        self.user_item_matrix = pivot

        n_components = min(8, min(pivot.shape) - 1)
        self.svd_model = TruncatedSVD(n_components=n_components, random_state=Config.RANDOM_SEED)
        self.user_factors = self.svd_model.fit_transform(pivot)
        self.item_factors = self.svd_model.components_.T

        print(f"  ✓ Trained SVD with {n_components} components")

    def build_content_filter(self, attractions_df):
        print("[Recommender] Building Content Filter...")
        self.content_features = attractions_df.copy()
        print(f"  ✓ Loaded {len(attractions_df)} destinations")

    def get_collaborative_recommendations(self, user_id, top_k=5):
        if user_id not in self.user_item_matrix.index:
            return []

        user_idx = self.user_item_matrix.index.get_loc(user_id)
        predictions = self.user_factors[user_idx] @ self.item_factors.T

        dest_scores = list(zip(self.user_item_matrix.columns, predictions))
        dest_scores.sort(key=lambda x: x[1], reverse=True)
        return dest_scores[:top_k]

    def get_content_recommendations(self, preferences, top_k=5):
        pref_type = preferences.get('type', '').lower()
        pref_budget = preferences.get('budget', 3)

        scores = []
        for _, row in self.content_features.iterrows():
            score = 0
            if row['type'].lower() == pref_type:
                score += 3
            if row['cost_level'] <= pref_budget:
                score += 2
            scores.append((row['destination'], score))

        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:top_k]

    def hybrid_recommend(self, user_id=None, preferences=None, top_k=5):
        all_scores = {}

        if user_id and self.user_item_matrix is not None and user_id in self.user_item_matrix.index:
            cf_recs = self.get_collaborative_recommendations(user_id, top_k * 2)
            for dest, score in cf_recs:
                all_scores[dest] = all_scores.get(dest, 0) + score * 0.6

    def hybrid_recommend(self, user_id=None, preferences=None, top_k=5):
        all_scores = {}

        if user_id and self.user_item_matrix is not None and user_id in self.user_item_matrix.index:
            cf_recs = self.get_collaborative_recommendations(user_id, top_k * 2)
            for dest, score in cf_recs:
                all_scores[dest] = all_scores.get(dest, 0) + score * 0.6

        if preferences:
            content_recs = self.get_content_recommendations(preferences, top_k * 2)
            for dest, score in content_recs:
                all_scores[dest] = all_scores.get(dest, 0) + score * 0.4

        sorted_recs = sorted(all_scores.items(), key=lambda x: x[1], reverse=True)
        return sorted_recs[:top_k]

# ================================================================
# MODULE 4: NLP ANALYZER
# ================================================================
class NLPAnalyzer:
    def analyze_sentiment(self, reviews_df):
        print("\n[NLP] Analyzing sentiments...")

        sentiments = []
        for idx, row in reviews_df.iterrows():
            if TEXTBLOB_AVAILABLE:
                blob = TextBlob(row['review'])
                polarity = blob.sentiment.polarity
                sentiment = 'positive' if polarity > 0.1 else ('negative' if polarity < -0.1 else 'neutral')
            else:
                sentiment = 'positive' if row['rating'] >= 4 else ('negative' if row['rating'] <= 2 else 'neutral')
            sentiments.append(sentiment)

        reviews_df['sentiment'] = sentiments

        pos = sum(1 for s in sentiments if s == 'positive')
        print(f"  ✓ Positive: {pos} ({pos/len(sentiments)*100:.1f}%)")
        return reviews_df

    def get_destination_insights(self, reviews_df):
        insights = reviews_df.groupby('destination').agg({
            'rating': ['mean', 'count'],
            'sentiment': lambda x: (x == 'positive').sum() / len(x)
        }).round(2)
        insights.columns = ['avg_rating', 'num_reviews', 'positive_ratio']
        return insights.reset_index()

# ================================================================
# ADVANCED MODULES (NEW)
# ================================================================
class WeatherAPI:
    def get_weather(self, latitude, longitude):
        """
        Fetches live weather data using Open-Meteo API (no key required).
        """
        url = (
            f"https://api.open-meteo.com/v1/forecast"
            f"?latitude={latitude}&longitude={longitude}"
            f"&current_weather=true"
        )

        try:
            response = requests.get(url, timeout=10)
            data = response.json()
            if "current_weather" in data:
                w = data["current_weather"]
                return {
                    "temperature": w.get("temperature", None),
                    "windspeed": w.get("windspeed", None),
                    "weather_code": w.get("weathercode", None),
                    "time": w.get("time", None),
                }
            else:
                return {"error": "Weather data not available"}
        except Exception as e:
            return {"error": str(e)}

class TravelChatbot:
    def reply(self, text):
        text = text.lower()
        if "best time" in text or "when" in text and "visit" in text:
            return "The best time to visit most Indian tourist spots is November to February (winter)."
        if "budget" in text:
            return "For a budget trip, consider destinations with cost level 1 or 2 and travel off-season."
        if "adventure" in text:
            return "Rishikesh and Manali are top choices for adventure activities like rafting and trekking."
        if "romantic" in text or "honeymoon" in text:
            return "Udaipur and Kerala are great romantic getaways."
        if "recommend" in text:
            return "Tell me your preferred type (beach/mountain/heritage/spiritual/nature/adventure) and budget (1/2/3)."
        return "I can help with destinations, seasons, budget, and travel tips. Ask about 'best time', 'budget', or 'recommend'."

class RiskAnalyzer:
    def compute_risk(self, prediction, weather):
        visitors = prediction
        temp = weather.get("temperature", 25) if isinstance(weather, dict) else 25
        wind = weather.get("windspeed", 10) if isinstance(weather, dict) else 10

        risk = 0
        # crowd factor
        if visitors > 7000:
            risk += 40
        elif visitors > 5000:
            risk += 25
        else:
            risk += 10

        # temperature stress
        if temp is not None:
            if temp > 40:
                risk += 25
            elif temp > 35:
                risk += 15
            elif temp < 5:
                risk += 15

        # wind stress
        if wind is not None:
            if wind > 50:
                risk += 20
            elif wind > 30:
                risk += 10

        return min(100, int(risk))

class UserProfileLearner:
    def learn_profile(self, reviews_df):
        profiles = {}
        grouped = reviews_df.groupby('user_id')
        for user, user_data in grouped:
            # Most-rated destination by user (mean rating)
            top = user_data.groupby('destination').rating.mean().sort_values(ascending=False)
            favorite = top.index[0] if len(top) > 0 else None
            profiles[user] = {"favorite_destination": favorite, "num_reviews": len(user_data)}
        return profiles

# ================================================================
# MAIN SYSTEM
# ================================================================
class SmartTourismSystem:
    def __init__(self):
        self.data_gen = DataGenerator()
        self.forecaster = DemandForecaster()
        self.recommender = HybridRecommender()
        self.nlp = NLPAnalyzer()

        # Advanced modules
        self.weather = WeatherAPI()
        self.chatbot = TravelChatbot()
        self.risk = RiskAnalyzer()
        self.user_learner = UserProfileLearner()

        self.demand_data = None
        self.reviews_data = None
        self.attractions_data = None
        self.user_profiles = {}

    def initialize(self):
        print("\n" + "="*60)
        print("    SMART TOURISM SYSTEM - INITIALIZATION")
        print("="*60)

        print("\n[1/6] Generating tourism data...")
        self.demand_data = self.data_gen.generate_demand_data()
        self.reviews_data = self.data_gen.generate_user_reviews()
        self.attractions_data = self.data_gen.generate_attraction_metadata()
        print(f"  ✓ Generated {len(self.demand_data)} demand records")
        print(f"  ✓ Generated {len(self.reviews_data)} reviews")

        print("\n[2/6] Training demand forecaster...")
        self.forecaster.train_ensemble(self.demand_data)

        print("\n[3/6] Building recommender system...")
        self.recommender.build_collaborative_filter(self.reviews_data)
        self.recommender.build_content_filter(self.attractions_data)

        print("\n[4/6] Analyzing reviews...")
        self.reviews_data = self.nlp.analyze_sentiment(self.reviews_data)

        print("\n[5/6] Learning user profiles...")
        self.user_profiles = self.user_learner.learn_profile(self.reviews_data)
        print(f"  ✓ Learned profiles for {len(self.user_profiles)} users")

        print("\n[6/6] System ready!")
        print("\n" + "="*60)

    def forecast_demand(self, destination, year, month):
        return self.forecaster.predict(year, month, destination)

    def recommend(self, user_id=None, preferences=None):
        return self.recommender.hybrid_recommend(user_id, preferences)

    def analyze_destination(self, destination):
        insights = self.nlp.get_destination_insights(self.reviews_data)
        dest_insight = insights[insights['destination'] == destination]
        return dest_insight.iloc[0].to_dict() if len(dest_insight) > 0 else None

    def save_results(self):
        self.demand_data.to_csv(Config.OUTPUT_DIR / 'demand_data.csv', index=False)
        self.reviews_data.to_csv(Config.OUTPUT_DIR / 'reviews_data.csv', index=False)
        # Save learned profiles as JSON
        with open(Config.OUTPUT_DIR / 'user_profiles.json', 'w') as f:
            json.dump(self.user_profiles, f, indent=2)
        print(f"\n✓ Results saved to {Config.OUTPUT_DIR}")

# ================================================================
# INTERACTIVE CLI
# ================================================================
def run_interactive_demo():
    system = SmartTourismSystem()
    system.initialize()

    while True:
        print("\n" + "="*60)
        print("SMART TOURISM SYSTEM - MAIN MENU")
        print("="*60)
        print("1. Forecast Demand")
        print("2. Get Personalized Recommendations")
        print("3. Analyze Destination")
        print("4. View System Statistics")
        print("5. Save Results & Export")
        print("6. Exit")
        print("7. Get Live Weather for a Destination")
        print("8. Ask Travel Assistant (Chatbot)")
        print("9. Check Destination Risk Level")
        print("10. View Learned User Profile")
        print("="*60)

        choice = input("\nEnter your choice (1-10): ").strip()

        if choice == '1':
            print("\n--- DEMAND FORECASTING ---")
            dest = input("Enter destination: ").strip()
            if dest not in Config.DESTINATIONS:
                print(f"❌ Invalid destination. Choose from: {', '.join(Config.DESTINATIONS)}")
                continue

            year = int(input("Enter year (e.g., 2025): "))
            month = int(input("Enter month (1-12): "))

            pred, details = system.forecast_demand(dest, year, month)
            print(f"\n📊 PREDICTION RESULTS")
            print(f"Destination: {dest}")
            print(f"Period: {month}/{year}")
            print(f"Predicted Visitors: {pred:,}")
            print(f"Confidence: {details['confidence'].upper()}")

        elif choice == '2':
            print("\n--- PERSONALIZED RECOMMENDATIONS ---")
            has_user = input("Do you have a user ID? (y/n): ").strip().lower()
            user_id = None

            if has_user == 'y':
                user_id = input("Enter user ID (e.g., user_0001): ").strip()

            print("\nEnter your preferences:")
            pref_type = input("  Type (beach/mountain/heritage/spiritual/nature/adventure): ").strip()
            pref_budget = int(input("  Budget level (1=low, 2=medium, 3=high): "))

            preferences = {'type': pref_type, 'budget': pref_budget}
            recs = system.recommend(user_id=user_id, preferences=preferences)

            print(f"\n🎯 TOP RECOMMENDATIONS FOR YOU:")
            if len(recs) == 0:
                print("No recommendations found (user may be new). Showing content-based top picks:")
                recs = system.recommender.get_content_recommendations(preferences, top_k=5)
                for i, (dest, score) in enumerate(recs, 1):
                    print(f"{i}. {dest:<15} (Score: {score})")
            else:
                for i, (dest, score) in enumerate(recs, 1):
                    print(f"{i}. {dest:<15} (Match Score: {score:.2f})")

        elif choice == '3':
            print("\n--- DESTINATION ANALYSIS ---")
            dest = input("Enter destination: ").strip()
            analysis = system.analyze_destination(dest)

            if analysis:
                print(f"\n📈 ANALYSIS FOR {dest.upper()}")
                print(f"Average Rating: {analysis['avg_rating']:.2f}/5.0")
                print(f"Total Reviews: {int(analysis['num_reviews'])}")
                print(f"Positive Sentiment: {analysis['positive_ratio']*100:.1f}%")
            else:
                print("❌ No data available for this destination")

        elif choice == '4':
            print("\n--- SYSTEM STATISTICS ---")
            print(f"Total Destinations: {len(Config.DESTINATIONS)}")
            print(f"Historical Records: {len(system.demand_data):,}")
            print(f"User Reviews: {len(system.reviews_data):,}")
            print(f"\nModel Performance:")
            for model, metrics in system.forecaster.performance.items():
                print(f"  {model.upper():<15} MAE: {metrics['mae']:.2f}, R²: {metrics['r2']:.4f}")

        elif choice == '5':
            system.save_results()
            print("\n✅ All results exported successfully!")

        elif choice == '6':
            print("\n👋 Thank you for using Smart Tourism System!")
            print("Project by: Ayush Jha (25SCS1003001336)")
            print("Supervisor: Dr. Lalita Chaudhary")
            break

        elif choice == '7':
            print("\n--- LIVE WEATHER CHECK ---")
            dest = input("Enter destination: ").strip()
            if dest not in Config.DESTINATIONS:
                print("❌ Invalid destination.")
                continue
            lat, lon = Config.WEATHER_COORDS.get(dest, (None, None))
            if lat is None:
                print("No coordinates available for this destination.")
                continue
            w = system.weather.get_weather(lat, lon)
            print("\n🌤️  LIVE WEATHER:")
            for k, v in w.items():
                print(f"  {k}: {v}")

        elif choice == '8':
            print("\n--- TRAVEL ASSISTANT (CHATBOT) ---")
            q = input("Ask anything (e.g., 'recommend a beach', 'best time to visit Goa'): ")
            resp = system.chatbot.reply(q)
            print("\n🤖 Chatbot:", resp)

        elif choice == '9':
            print("\n--- DESTINATION RISK LEVEL ---")
            dest = input("Enter destination: ").strip()
            if dest not in Config.DESTINATIONS:
                print("❌ Invalid destination.")
                continue
            year = int(input("Enter year (e.g., 2025): "))
            month = int(input("Enter month (1-12): "))
            pred, _ = system.forecast_demand(dest, year, month)
            lat, lon = Config.WEATHER_COORDS.get(dest, (None, None))
            w = system.weather.get_weather(lat, lon) if lat is not None else {}
            risk_score = system.risk.compute_risk(pred, w)
            print("\n⚠️ DESTINATION RISK ANALYSIS")
            print(f"Predicted Visitors: {pred}")
            print(f"Risk Score: {risk_score}/100")
            if isinstance(w, dict):
                print("Weather snapshot:")
                for k, v in w.items():
                    print(f"  {k}: {v}")

        elif choice == '10':
            print("\n--- LEARNED USER PROFILE ---")
            uid = input("Enter user ID (e.g., user_0001): ").strip()
            profile = system.user_profiles.get(uid)
            if profile:
                print(f"\nUser: {uid}")
                print(f"Favorite Destination: {profile.get('favorite_destination')}")
                print(f"Number of Reviews: {profile.get('num_reviews')}")
            else:
                print("User not found in learned profiles.")

        else:
            print("❌ Invalid choice. Please try again.")

# ================================================================
# MAIN ENTRY POINT
# ================================================================
if __name__ == "__main__":
    print("\n" + "="*60)
    print(" AI-POWERED SMART TOURISM RECOMMENDER & DEMAND OPTIMIZER")
    print(" Author: Ayush Jha | Roll No: 25SCS1003001336")
    print(" IILM University, Greater Noida")
    print("="*60)

    try:
        run_interactive_demo()
    except KeyboardInterrupt:
        print("\n\n⚠️  Program interrupted by user")
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()

# Reference / uploaded report file (local path)
# Use this path if you want to attach or reference the report in tools:
uploaded_report_path = "/mnt/data/Smart_Tourism_Project_Report.pdf"
