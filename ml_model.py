"""
ZeroTrace ML Module
Carbon prediction, anomaly detection, and time series forecasting
"""

import numpy as np
import json
import os
from datetime import datetime, timedelta
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
import joblib
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Model storage path
MODEL_DIR = os.path.join(os.path.dirname(__file__), 'models')
os.makedirs(MODEL_DIR, exist_ok=True)


class CarbonPredictor:
    """Carbon emission prediction using Random Forest and Linear Regression"""
    
    def __init__(self):
        self.rf_model = None
        self.lr_model = None
        self.scaler = StandardScaler()
        self.is_fitted = False
        
    def _prepare_features(self, history):
        """Prepare features from emission history"""
        if len(history) < 3:
            return None, None
            
        emissions = [h.get('emissions_kg', h.get('emissions_g', 0) / 1000) for h in history]
        
        # Create features: [day_of_week, week_number, lag_1, lag_2, lag_3, rolling_avg_7]
        X = []
        y = []
        
        for i in range(7, len(emissions)):
            date = history[i].get('date', '')
            if date:
                try:
                    dt = datetime.fromisoformat(date.replace('Z', '+00:00'))
                    day_of_week = dt.weekday()
                    week = dt.isocalendar()[1]
                except:
                    day_of_week = i % 7
                    week = i % 52
            else:
                day_of_week = i % 7
                week = i % 52
                
            features = [
                day_of_week,
                week,
                emissions[i-1] if i-1 >= 0 else 0,
                emissions[i-2] if i-2 >= 0 else 0,
                emissions[i-3] if i-3 >= 0 else 0,
                np.mean(emissions[max(0, i-7):i]) if i >= 7 else np.mean(emissions[:i])
            ]
            X.append(features)
            y.append(emissions[i])
        
        return X, y
    
    def fit(self, history):
        """Train both RF and LR models"""
        X, y = self._prepare_features(history)
        
        if X is None or len(X) < 5:
            logger.warning("Insufficient data for training")
            return False
            
        X = np.array(X)
        y = np.array(y)
        
        # Scale features
        X_scaled = self.scaler.fit_transform(X)
        
        # Train Random Forest
        self.rf_model = RandomForestRegressor(
            n_estimators=100,
            max_depth=10,
            random_state=42
        )
        self.rf_model.fit(X_scaled, y)
        
        # Train Linear Regression
        self.lr_model = LinearRegression()
        self.lr_model.fit(X_scaled, y)
        
        self.is_fitted = True
        logger.info("ML models trained successfully")
        return True
    
    def predict(self, history, days=7):
        """Predict future emissions"""
        if not self.is_fitted:
            self.fit(history)
            
        if self.rf_model is None:
            return {"rf_predictions": [], "lr_predictions": [], "error": "Insufficient data"}
        
        # Use last 7 data points as base
        emissions = [h.get('emissions_kg', h.get('emissions_g', 0) / 1000) for h in history]
        
        predictions = []
        for day in range(days):
            last_date = history[-1].get('date', '') if history else ''
            try:
                if last_date:
                    dt = datetime.fromisoformat(last_date.replace('Z', '+00:00'))
                    dt = dt + timedelta(days=day+1)
                else:
                    dt = datetime.now() + timedelta(days=day+1)
            except:
                dt = datetime.now() + timedelta(days=day+1)
            
            day_of_week = dt.weekday()
            week = dt.isocalendar()[1]
            
            # Use recent emissions for lag features
            lag_1 = emissions[-1] if len(emissions) > 0 else 0
            lag_2 = emissions[-2] if len(emissions) > 1 else lag_1
            lag_3 = emissions[-3] if len(emissions) > 2 else lag_2
            rolling_avg = np.mean(emissions[-7:]) if len(emissions) >= 7 else np.mean(emissions)
            
            features = np.array([[day_of_week, week, lag_1, lag_2, lag_3, rolling_avg]])
            features_scaled = self.scaler.transform(features)
            
            rf_pred = self.rf_model.predict(features_scaled)[0]
            lr_pred = self.lr_model.predict(features_scaled)[0]
            
            predictions.append({
                "date": dt.isoformat(),
                "rf_prediction": round(rf_pred, 3),
                "lr_prediction": round(lr_pred, 3),
                "ensemble": round((rf_pred + lr_pred) / 2, 3)
            })
        
        return predictions
    
    def save(self, path=None):
        """Save models to disk"""
        if path is None:
            path = os.path.join(MODEL_DIR, 'carbon_predictor.joblib')
        
        joblib.dump({
            'rf_model': self.rf_model,
            'lr_model': self.lr_model,
            'scaler': self.scaler,
            'is_fitted': self.is_fitted
        }, path)
        logger.info(f"Models saved to {path}")
    
    def load(self, path=None):
        """Load models from disk"""
        if path is None:
            path = os.path.join(MODEL_DIR, 'carbon_predictor.joblib')
        
        if os.path.exists(path):
            data = joblib.load(path)
            self.rf_model = data['rf_model']
            self.lr_model = data['lr_model']
            self.scaler = data['scaler']
            self.is_fitted = data['is_fitted']
            logger.info("Models loaded from disk")
            return True
        return False


class AnomalyDetector:
    """Detect anomalous emission patterns using Isolation Forest"""
    
    def __init__(self):
        self.model = IsolationForest(
            contamination=0.1,
            random_state=42,
            n_estimators=100
        )
        self.scaler = StandardScaler()
        self.is_fitted = False
        
    def fit(self, history):
        """Train anomaly detector"""
        emissions = [h.get('emissions_kg', h.get('emissions_g', 0) / 1000) for h in history]
        
        if len(emissions) < 10:
            logger.warning("Insufficient data for anomaly detection")
            return False
        
        # Create feature matrix with statistical features
        X = []
        for i, em in enumerate(emissions):
            features = [
                em,
                np.mean(emissions[:i+1]) if i > 0 else em,
                np.std(emissions[:i+1]) if i > 0 else 0,
                em - np.mean(emissions[:i+1]) if i > 0 else 0
            ]
            X.append(features)
        
        X = np.array(X)
        X_scaled = self.scaler.fit_transform(X)
        
        self.model.fit(X_scaled)
        self.is_fitted = True
        logger.info("Anomaly detector trained")
        return True
    
    def detect(self, history):
        """Detect anomalies in emission history"""
        if not self.is_fitted:
            self.fit(history)
        
        emissions = [h.get('emissions_kg', h.get('emissions_g', 0) / 1000) for h in history]
        
        if len(emissions) < 10 or self.model is None:
            return {"anomalies": [], "message": "Insufficient data for detection"}
        
        X = []
        for i, em in enumerate(emissions):
            features = [
                em,
                np.mean(emissions[:i+1]) if i > 0 else em,
                np.std(emissions[:i+1]) if i > 0 else 0,
                em - np.mean(emissions[:i+1]) if i > 0 else 0
            ]
            X.append(features)
        
        X_scaled = self.scaler.transform(X)
        predictions = self.model.predict(X_scaled)
        scores = self.model.decision_function(X_scaled)
        
        anomalies = []
        for i, (pred, score) in enumerate(zip(predictions, scores)):
            if pred == -1:  # Anomaly detected
                anomalies.append({
                    "index": i,
                    "date": history[i].get('date', ''),
                    "emissions_kg": emissions[i],
                    "anomaly_score": round(-score, 3),
                    "severity": "high" if score < -0.1 else "medium"
                })
        
        return {
            "anomalies": anomalies,
            "total_anomalies": len(anomalies),
            "analysis": self._analyze_pattern(anomalies, emissions)
        }
    
    def _analyze_pattern(self, anomalies, emissions):
        """Provide analysis of anomaly patterns"""
        if not anomalies:
            return "No anomalies detected. Your emission patterns are consistent."
        
        avg_emission = np.mean(emissions)
        anomaly_emissions = [a['emissions_kg'] for a in anomalies]
        
        if np.mean(anomaly_emissions) > avg_emission:
            return f"Detected {len(anomalies)} unusually high emission days. Consider investigating these periods for excessive energy use."
        else:
            return f"Detected {len(anomalies)} unusually low emission days. These could indicate periods of reduced activity or successful conservation."
    
    def save(self, path=None):
        """Save model to disk"""
        if path is None:
            path = os.path.join(MODEL_DIR, 'anomaly_detector.joblib')
        
        joblib.dump({
            'model': self.model,
            'scaler': self.scaler,
            'is_fitted': self.is_fitted
        }, path)
        logger.info(f"Anomaly detector saved to {path}")
    
    def load(self, path=None):
        """Load model from disk"""
        if path is None:
            path = os.path.join(MODEL_DIR, 'anomaly_detector.joblib')
        
        if os.path.exists(path):
            data = joblib.load(path)
            self.model = data['model']
            self.scaler = data['scaler']
            self.is_fitted = data['is_fitted']
            logger.info("Anomaly detector loaded from disk")
            return True
        return False


class TimeSeriesForecaster:
    """Simple time series forecasting using moving averages and trend analysis"""
    
    def __init__(self):
        self.window_sizes = [7, 14, 30]  # Weekly, bi-weekly, monthly windows
        
    def analyze_trends(self, history):
        """Analyze emission trends over time"""
        if len(history) < 3:
            return {"error": "Insufficient data for trend analysis"}
        
        emissions = [h.get('emissions_kg', h.get('emissions_g', 0) / 1000) for h in history]
        
        # Calculate moving averages
        moving_avgs = {}
        for window in self.window_sizes:
            if len(emissions) >= window:
                moving_avgs[f"ma_{window}"] = round(np.mean(emissions[-window:]), 3)
        
        # Calculate trend (simple linear trend)
        if len(emissions) >= 7:
            x = np.arange(len(emissions))
            slope, intercept = np.polyfit(x, emissions, 1)
            trend = "increasing" if slope > 0.01 else "decreasing" if slope < -0.01 else "stable"
        else:
            slope = 0
            trend = "insufficient_data"
        
        # Volatility analysis
        volatility = round(np.std(emissions), 3) if len(emissions) > 1 else 0
        volatility_level = "high" if volatility > np.mean(emissions) * 0.5 else "medium" if volatility > np.mean(emissions) * 0.2 else "low"
        
        # Seasonality detection (day of week patterns)
        daily_patterns = {}
        for i, em in enumerate(emissions):
            if history[i].get('date'):
                try:
                    dt = datetime.fromisoformat(history[i]['date'].replace('Z', '+00:00'))
                    dow = dt.strftime('%A')
                    if dow not in daily_patterns:
                        daily_patterns[dow] = []
                    daily_patterns[dow].append(em)
                except:
                    pass
        
        weekly_pattern = {}
        for dow, ems in daily_patterns.items():
            weekly_pattern[dow] = round(np.mean(ems), 3)
        
        return {
            "current_emission": round(emissions[-1], 3) if emissions else 0,
            "average_emission": round(np.mean(emissions), 3),
            "moving_averages": moving_avgs,
            "trend": {
                "direction": trend,
                "slope": round(slope, 4),
                "interpretation": self._interpret_trend(trend, slope, np.mean(emissions))
            },
            "volatility": {
                "value": volatility,
                "level": volatility_level
            },
            "weekly_pattern": weekly_pattern,
            "forecast": self._simple_forecast(emissions, days=7)
        }
    
    def _interpret_trend(self, trend, slope, average):
        """Interpret trend direction"""
        if trend == "increasing":
            return f"Your emissions are increasing by ~{abs(round(slope, 3))} kg/day. Consider conservation measures."
        elif trend == "decreasing":
            return f"Your emissions are decreasing by ~{abs(round(slope, 3))} kg/day. Great progress on reducing your carbon footprint!"
        else:
            return "Your emissions have been stable. Keep up the good work!"
    
    def _simple_forecast(self, emissions, days=7):
        """Simple forecast using weighted moving average"""
        if len(emissions) < 3:
            return []
        
        # Use exponential weighted moving average for forecast
        weights = np.exp(np.linspace(-2, 0, min(7, len(emissions))))
        weights /= weights.sum()
        
        recent_avg = np.average(emissions[-7:], weights=weights[-min(7, len(emissions)):])
        
        # Calculate trend adjustment
        if len(emissions) >= 7:
            x = np.arange(7)
            slope, _ = np.polyfit(x, emissions[-7:], 1)
        else:
            slope = 0
        
        forecast = []
        for day in range(days):
            dt = datetime.now() + timedelta(days=day+1)
            predicted = recent_avg + (slope * day)
            # Ensure non-negative
            predicted = max(0, predicted)
            forecast.append({
                "date": dt.isoformat(),
                "predicted_emissions_kg": round(predicted, 3)
            })
        
        return forecast


# Global instances
predictor = CarbonPredictor()
anomaly_detector = AnomalyDetector()
forecaster = TimeSeriesForecaster()


def _emissions_kg(record, primary_key):
    """Read a record's emissions in kg, tolerating the per-source key names.

    Falls back to emissions_g (grams) only if a kg-denominated key is absent.
    """
    for key in (primary_key, 'emissions_kg', 'co2_emissions', 'carbon_emissions_kg'):
        value = record.get(key)
        if value is not None:
            return float(value)
    return float(record.get('emissions_g', 0)) / 1000


def get_ml_insights(electricity_history, device_history, transport_history):
    """Get comprehensive ML insights from all emission sources"""
    
    # Combine all histories
    all_history = []
    
    # Each source stores its emission value under a different key. Normalise to
    # emissions_kg here; getting this wrong silently yields all-zero analysis.
    for h in electricity_history:
        h_copy = h.copy()
        h_copy['source'] = 'electricity'
        h_copy['emissions_kg'] = _emissions_kg(h_copy, 'co2_emissions')
        all_history.append(h_copy)

    for h in device_history:
        h_copy = h.copy()
        h_copy['source'] = 'device'
        h_copy['emissions_kg'] = _emissions_kg(h_copy, 'emissions_kg')
        all_history.append(h_copy)

    for h in transport_history:
        h_copy = h.copy()
        h_copy['source'] = 'transport'
        h_copy['emissions_kg'] = _emissions_kg(h_copy, 'carbon_emissions_kg')
        all_history.append(h_copy)

    # Sort by date; transport/device records carry 'timestamp' rather than 'date'
    all_history.sort(key=lambda x: x.get('date', x.get('timestamp', '')))
    
    insights = {
        "predictions": {},
        "anomalies": {},
        "time_series": {}
    }
    
    # Carbon predictions
    if len(all_history) >= 5:
        predictor.fit(all_history)
        insights["predictions"] = predictor.predict(all_history, days=7)
    
    # Anomaly detection
    if len(all_history) >= 10:
        anomaly_detector.fit(all_history)
        insights["anomalies"] = anomaly_detector.detect(all_history)
    
    # Time series analysis
    insights["time_series"] = forecaster.analyze_trends(all_history)
    
    return insights