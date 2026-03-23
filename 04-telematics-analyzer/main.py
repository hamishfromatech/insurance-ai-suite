"""
Telematics Risk Analyzer
Edge AI system for processing vehicle telematics data locally
"""

import os
import json
import argparse
from datetime import datetime, timedelta
from typing import List, Dict, Optional
import pickle

import numpy as np
import pandas as pd
from collections import deque

try:
    from sklearn.ensemble import RandomForestClassifier, GradientBoostingRegressor
    from sklearn.preprocessing import StandardScaler
    from sklearn.model_selection import train_test_split
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False


class TelematicsAnalyzer:
    """Real-time telematics data analysis for risk scoring."""

    # Risk thresholds
    SPEED_THRESHOLDS = {
        'highway': {'low': 80, 'medium': 100, 'high': 120},  # km/h
        'urban': {'low': 40, 'medium': 50, 'high': 60},
        'residential': {'low': 25, 'medium': 35, 'high': 45}
    }

    # Acceleration thresholds (m/s²)
    ACCEL_THRESHOLDS = {
        'hard_braking': -3.0,
        'aggressive_braking': -4.5,
        'rapid_acceleration': 3.0,
        'aggressive_acceleration': 4.5
    }

    # Time of day risk multipliers
    TIME_RISK = {
        'night': 1.5,      # 00:00 - 05:00
        'morning': 1.0,    # 05:00 - 09:00
        'midday': 0.8,     # 09:00 - 16:00
        'evening': 1.2,    # 16:00 - 20:00
        'late_night': 1.8  # 20:00 - 00:00
    }

    def __init__(self, model_path: str = None):
        """
        Initialize telematics analyzer.

        Args:
            model_path: Path to saved model (optional)
        """
        self.model = None
        self.scaler = StandardScaler()
        self.feature_names = []

        # Real-time buffers
        self.accel_buffer = deque(maxlen=1000)
        self.speed_buffer = deque(maxlen=1000)
        self.location_buffer = deque(maxlen=1000)

        # Trip tracking
        self.current_trip = None
        self.trip_history = []

        if model_path:
            self.load_model(model_path)

    def process_reading(self, reading: Dict) -> Dict:
        """
        Process a single telematics reading.

        Args:
            reading: Dict with keys: timestamp, speed, acceleration, location, etc.

        Returns:
            Analysis results with risk score
        """
        # Extract data
        timestamp = reading.get('timestamp', datetime.now().isoformat())
        speed = reading.get('speed', 0)  # km/h
        acceleration = reading.get('acceleration', 0)  # m/s²
        latitude = reading.get('latitude', 0)
        longitude = reading.get('longitude', 0)
        heading = reading.get('heading', 0)  # degrees
        road_type = reading.get('road_type', 'urban')

        # Add to buffers
        self.accel_buffer.append({
            'timestamp': timestamp,
            'value': acceleration
        })
        self.speed_buffer.append({
            'timestamp': timestamp,
            'value': speed
        })

        # Analyze behavior
        events = self._detect_events(speed, acceleration, road_type)
        risk_score = self._calculate_risk_score(
            speed, acceleration, road_type, timestamp
        )

        # Check for emergency
        emergency = self._check_emergency(acceleration, speed)

        return {
            'timestamp': timestamp,
            'speed': speed,
            'acceleration': acceleration,
            'location': {'lat': latitude, 'lon': longitude},
            'events': events,
            'risk_score': risk_score,
            'emergency': emergency,
            'recommendations': self._generate_recommendations(events, risk_score)
        }

    def _detect_events(self, speed: float, acceleration: float, road_type: str) -> List[Dict]:
        """Detect driving events from current reading."""
        events = []

        # Speed events
        thresholds = self.SPEED_THRESHOLDS.get(road_type, self.SPEED_THRESHOLDS['urban'])

        if speed > thresholds['high']:
            events.append({
                'type': 'speeding',
                'severity': 'high',
                'value': speed,
                'threshold': thresholds['high']
            })
        elif speed > thresholds['medium']:
            events.append({
                'type': 'speeding',
                'severity': 'medium',
                'value': speed,
                'threshold': thresholds['medium']
            })

        # Acceleration events
        if acceleration < self.ACCEL_THRESHOLDS['aggressive_braking']:
            events.append({
                'type': 'aggressive_braking',
                'severity': 'high',
                'value': acceleration
            })
        elif acceleration < self.ACCEL_THRESHOLDS['hard_braking']:
            events.append({
                'type': 'hard_braking',
                'severity': 'medium',
                'value': acceleration
            })
        elif acceleration > self.ACCEL_THRESHOLDS['aggressive_acceleration']:
            events.append({
                'type': 'aggressive_acceleration',
                'severity': 'high',
                'value': acceleration
            })
        elif acceleration > self.ACCEL_THRESHOLDS['rapid_acceleration']:
            events.append({
                'type': 'rapid_acceleration',
                'severity': 'medium',
                'value': acceleration
            })

        return events

    def _calculate_risk_score(self, speed: float, acceleration: float,
                              road_type: str, timestamp: str) -> float:
        """Calculate real-time risk score (0-100)."""
        risk = 0.0

        # Speed risk
        thresholds = self.SPEED_THRESHOLDS.get(road_type, self.SPEED_THRESHOLDS['urban'])
        if speed > thresholds['high']:
            risk += 30
        elif speed > thresholds['medium']:
            risk += 15
        elif speed > thresholds['low']:
            risk += 5

        # Acceleration risk
        if abs(acceleration) > 4.5:
            risk += 25
        elif abs(acceleration) > 3.0:
            risk += 15
        elif abs(acceleration) > 2.0:
            risk += 5

        # Time of day risk
        try:
            hour = datetime.fromisoformat(timestamp).hour
            if 0 <= hour < 5:
                risk *= self.TIME_RISK['night']
            elif 5 <= hour < 9:
                risk *= self.TIME_RISK['morning']
            elif 9 <= hour < 16:
                risk *= self.TIME_RISK['midday']
            elif 16 <= hour < 20:
                risk *= self.TIME_RISK['evening']
            else:
                risk *= self.TIME_RISK['late_night']
        except:
            pass

        # Historical factor
        if len(self.accel_buffer) > 10:
            recent_accels = [a['value'] for a in list(self.accel_buffer)[-10:]]
            accel_variance = np.var(recent_accels)
            if accel_variance > 5:
                risk += 10

        return min(risk, 100)

    def _check_emergency(self, acceleration: float, speed: float) -> Optional[Dict]:
        """Check for emergency conditions."""
        # Crash detection: extreme deceleration
        if acceleration < -10:
            return {
                'type': 'possible_crash',
                'severity': 'critical',
                'message': 'Extreme deceleration detected - possible collision'
            }

        # Rollover detection (would need gyroscope data)
        # Emergency braking
        if acceleration < -6:
            return {
                'type': 'emergency_braking',
                'severity': 'high',
                'message': 'Emergency braking detected'
            }

        return None

    def _generate_recommendations(self, events: List[Dict], risk_score: float) -> List[str]:
        """Generate driver coaching recommendations."""
        recommendations = []

        if risk_score > 70:
            recommendations.append("Consider taking a break - high risk driving detected")

        event_types = [e['type'] for e in events]

        if 'speeding' in event_types:
            recommendations.append("Reduce speed to stay within legal limits")

        if 'hard_braking' in event_types or 'aggressive_braking' in event_types:
            recommendations.append("Maintain more following distance to avoid hard braking")

        if 'rapid_acceleration' in event_types or 'aggressive_acceleration' in event_types:
            recommendations.append("Accelerate more smoothly to improve fuel efficiency")

        if not recommendations:
            recommendations.append("Good driving behavior - keep it up!")

        return recommendations

    def start_trip(self, driver_id: str, vehicle_id: str) -> Dict:
        """Start a new trip tracking session."""
        self.current_trip = {
            'trip_id': f"{driver_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
            'driver_id': driver_id,
            'vehicle_id': vehicle_id,
            'start_time': datetime.now().isoformat(),
            'readings': [],
            'events': [],
            'total_risk': 0
        }

        # Clear buffers
        self.accel_buffer.clear()
        self.speed_buffer.clear()

        return {
            'status': 'started',
            'trip_id': self.current_trip['trip_id'],
            'driver_id': driver_id,
            'vehicle_id': vehicle_id
        }

    def end_trip(self) -> Dict:
        """End current trip and generate summary."""
        if not self.current_trip:
            return {'error': 'No active trip'}

        self.current_trip['end_time'] = datetime.now().isoformat()

        # Calculate trip statistics
        stats = self._calculate_trip_stats()

        # Save to history
        self.trip_history.append(self.current_trip)

        result = {
            'trip_id': self.current_trip['trip_id'],
            'driver_id': self.current_trip['driver_id'],
            'vehicle_id': self.current_trip['vehicle_id'],
            'start_time': self.current_trip['start_time'],
            'end_time': self.current_trip['end_time'],
            'statistics': stats,
            'risk_grade': self._calculate_risk_grade(stats['avg_risk_score'])
        }

        self.current_trip = None
        return result

    def _calculate_trip_stats(self) -> Dict:
        """Calculate trip statistics from buffered data."""
        if not self.speed_buffer:
            return {
                'total_readings': 0,
                'avg_speed': 0,
                'max_speed': 0,
                'avg_risk_score': 0,
                'event_counts': {}
            }

        speeds = [s['value'] for s in self.speed_buffer]
        accels = [a['value'] for a in self.accel_buffer]

        # Count events
        event_counts = {}
        for reading in self.current_trip.get('readings', []):
            for event in reading.get('events', []):
                event_type = event['type']
                event_counts[event_type] = event_counts.get(event_type, 0) + 1

        return {
            'total_readings': len(self.speed_buffer),
            'avg_speed': float(np.mean(speeds)),
            'max_speed': float(np.max(speeds)),
            'avg_acceleration': float(np.mean(accels)) if accels else 0,
            'avg_risk_score': float(np.mean([r.get('risk_score', 0) for r in self.current_trip.get('readings', [])])),
            'event_counts': event_counts
        }

    def _calculate_risk_grade(self, avg_risk_score: float) -> str:
        """Calculate driver risk grade."""
        if avg_risk_score < 20:
            return 'A'  # Excellent
        elif avg_risk_score < 40:
            return 'B'  # Good
        elif avg_risk_score < 60:
            return 'C'  # Average
        elif avg_risk_score < 80:
            return 'D'  # Poor
        else:
            return 'F'  # High Risk

    def train_model(self, data: pd.DataFrame, labels: pd.Series = None):
        """
        Train risk prediction model.

        Args:
            data: Training features
            labels: Optional labels (for supervised learning)
        """
        self.feature_names = list(data.columns)

        # Scale features
        X_scaled = self.scaler.fit_transform(data)

        if labels is not None:
            # Supervised: predict risk category
            self.model = RandomForestClassifier(
                n_estimators=100,
                max_depth=10,
                random_state=42
            )
            self.model.fit(X_scaled, labels)
        else:
            # Unsupervised: predict risk score
            self.model = GradientBoostingRegressor(
                n_estimators=100,
                max_depth=5,
                random_state=42
            )
            # Use calculated risk scores as targets
            risk_scores = self._calculate_historical_risk(data)
            self.model.fit(X_scaled, risk_scores)

        print(f"✓ Model trained on {len(data)} samples")

    def _calculate_historical_risk(self, data: pd.DataFrame) -> np.ndarray:
        """Calculate risk scores from historical data."""
        risk_scores = np.zeros(len(data))

        for i, row in data.iterrows():
            risk = 0

            # Speed violations
            if 'avg_speed' in row and 'speed_limit' in row:
                if row['avg_speed'] > row.get('speed_limit', 60) * 1.2:
                    risk += 20

            # Harsh events
            if 'hard_braking_count' in row:
                risk += row['hard_braking_count'] * 5
            if 'rapid_accel_count' in row:
                risk += row['rapid_accel_count'] * 3

            # Time factors
            if 'night_driving_ratio' in row:
                risk += row['night_driving_ratio'] * 10

            risk_scores[i] = min(risk, 100)

        return risk_scores

    def predict_risk(self, data: pd.DataFrame) -> np.ndarray:
        """Predict risk for new data."""
        if self.model is None:
            raise ValueError("No model loaded")

        X_scaled = self.scaler.transform(data)
        return self.model.predict(X_scaled)

    def save_model(self, path: str):
        """Save model to disk."""
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else '.', exist_ok=True)

        with open(path, 'wb') as f:
            pickle.dump({
                'model': self.model,
                'scaler': self.scaler,
                'feature_names': self.feature_names
            }, f)

        print(f"✓ Model saved to {path}")

    def load_model(self, path: str):
        """Load model from disk."""
        with open(path, 'rb') as f:
            data = pickle.load(f)
            self.model = data['model']
            self.scaler = data['scaler']
            self.feature_names = data['feature_names']

        print(f"✓ Model loaded from {path}")

    def calculate_ubi_premium(self, trip_stats: Dict, base_premium: float = 1000) -> Dict:
        """
        Calculate Usage-Based Insurance premium adjustment.

        Args:
            trip_stats: Trip statistics
            base_premium: Base premium amount

        Returns:
            Premium calculation results
        """
        risk_grade = trip_stats.get('risk_grade', 'C')
        stats = trip_stats.get('statistics', {})

        # Grade multipliers
        grade_multipliers = {
            'A': 0.80,  # 20% discount
            'B': 0.90,  # 10% discount
            'C': 1.00,  # No change
            'D': 1.15,  # 15% surcharge
            'F': 1.30   # 30% surcharge
        }

        multiplier = grade_multipliers.get(risk_grade, 1.0)

        # Additional factors
        event_counts = stats.get('event_counts', {})

        # Speeding penalty
        speeding_count = event_counts.get('speeding', 0)
        speeding_penalty = min(speeding_count * 0.01, 0.10)  # Max 10%

        # Hard braking penalty
        braking_count = event_counts.get('hard_braking', 0) + event_counts.get('aggressive_braking', 0)
        braking_penalty = min(braking_count * 0.005, 0.05)  # Max 5%

        # Calculate final premium
        adjusted_multiplier = multiplier + speeding_penalty + braking_penalty
        final_premium = base_premium * adjusted_multiplier

        return {
            'base_premium': base_premium,
            'risk_grade': risk_grade,
            'grade_multiplier': multiplier,
            'speeding_adjustment': speeding_penalty,
            'braking_adjustment': braking_penalty,
            'total_adjustment': adjusted_multiplier - 1.0,
            'final_premium': round(final_premium, 2),
            'savings': round(base_premium - final_premium, 2) if final_premium < base_premium else 0,
            'surcharge': round(final_premium - base_premium, 2) if final_premium > base_premium else 0
        }


def generate_sample_telematics(n_readings: int = 100) -> List[Dict]:
    """Generate sample telematics data for testing."""
    np.random.seed(42)

    readings = []
    base_time = datetime.now()

    for i in range(n_readings):
        # Simulate realistic driving patterns
        speed = np.random.normal(50, 15)  # km/h
        speed = max(0, min(speed, 120))  # Clamp

        # Acceleration with occasional events
        if np.random.random() < 0.05:  # 5% chance of hard braking
            acceleration = np.random.uniform(-6, -4)
        elif np.random.random() < 0.05:  # 5% chance of rapid acceleration
            acceleration = np.random.uniform(4, 6)
        else:
            acceleration = np.random.normal(0, 1)

        readings.append({
            'timestamp': (base_time + timedelta(seconds=i)).isoformat(),
            'speed': round(speed, 1),
            'acceleration': round(acceleration, 2),
            'latitude': 40.7128 + np.random.uniform(-0.01, 0.01),
            'longitude': -74.0060 + np.random.uniform(-0.01, 0.01),
            'heading': np.random.randint(0, 360),
            'road_type': np.random.choice(['urban', 'highway', 'residential'])
        })

    return readings


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Telematics Risk Analyzer"
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run demo with sample data"
    )
    parser.add_argument(
        "--process",
        help="Process telematics data from JSON file"
    )
    parser.add_argument(
        "--train",
        action="store_true",
        help="Train model on sample data"
    )
    parser.add_argument(
        "--model",
        default="./telematics_model.pkl",
        help="Path to model file"
    )
    parser.add_argument(
        "--ubi",
        action="store_true",
        help="Calculate UBI premium"
    )
    parser.add_argument(
        "--base-premium",
        type=float,
        default=1000,
        help="Base premium for UBI calculation"
    )

    args = parser.parse_args()

    analyzer = TelematicsAnalyzer()

    if args.demo:
        print("="*50)
        print("TELEMATICS RISK ANALYZER DEMO")
        print("="*50)

        # Generate sample data
        readings = generate_sample_telematics(50)
        print(f"\nGenerated {len(readings)} sample telematics readings")

        # Start trip
        trip_start = analyzer.start_trip("driver_001", "vehicle_001")
        print(f"\nStarted trip: {trip_start['trip_id']}")

        # Process readings
        print("\nProcessing readings...")
        for reading in readings:
            result = analyzer.process_reading(reading)
            analyzer.current_trip['readings'].append(result)

            if result['events']:
                for event in result['events']:
                    analyzer.current_trip['events'].append(event)
                    print(f"  Event: {event['type']} (severity: {event['severity']})")

        # End trip
        trip_summary = analyzer.end_trip()
        print("\n" + "="*50)
        print("TRIP SUMMARY")
        print("="*50)
        print(json.dumps(trip_summary, indent=2, default=str))

        # Calculate UBI premium
        if args.ubi:
            premium = analyzer.calculate_ubi_premium(trip_summary, args.base_premium)
            print("\n" + "="*50)
            print("UBI PREMIUM CALCULATION")
            print("="*50)
            print(json.dumps(premium, indent=2))

        return 0

    if args.train:
        print("Training telematics risk model...")

        # Generate training data
        n_samples = 1000
        data = pd.DataFrame({
            'avg_speed': np.random.normal(50, 20, n_samples),
            'max_speed': np.random.normal(80, 30, n_samples),
            'hard_braking_count': np.random.poisson(2, n_samples),
            'rapid_accel_count': np.random.poisson(3, n_samples),
            'night_driving_ratio': np.random.uniform(0, 0.5, n_samples),
            'trip_duration': np.random.normal(30, 15, n_samples),
            'distance': np.random.normal(25, 10, n_samples)
        })

        # Train
        analyzer.train_model(data)

        # Save
        analyzer.save_model(args.model)
        print(f"✓ Model saved to {args.model}")

        return 0

    if args.process:
        # Load data
        with open(args.process, 'r') as f:
            data = json.load(f)

        print(f"Processing {len(data)} readings...")

        # Process each reading
        results = []
        for reading in data:
            result = analyzer.process_reading(reading)
            results.append(result)

            if result.get('emergency'):
                print(f"⚠ EMERGENCY: {result['emergency']['message']}")

        # Output
        print(json.dumps(results[-5:], indent=2, default=str))
        print(f"\nProcessed {len(results)} readings")

        return 0

    parser.print_help()
    return 0


if __name__ == "__main__":
    exit(main())