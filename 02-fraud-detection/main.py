"""
Fraud Detection System (On-Premise)
Real-time fraud pattern detection on local claim and policy data
"""

import os
import json
import argparse
import pickle
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

try:
    import onnxruntime as ort
    HAS_ONNX = True
except ImportError:
    HAS_ONNX = False
    print("Warning: ONNX Runtime not installed. Install with: uv sync")

try:
    from skl2onnx import convert_sklearn
    from skl2onnx.common.data_types import FloatTensorType
    HAS_SKL2ONNX = True
except ImportError:
    HAS_SKL2ONNX = False


class FraudDetector:
    """Local fraud detection using Isolation Forest and XGBoost."""

    def __init__(self, model_path: str = None, contamination: float = 0.1):
        """
        Initialize fraud detector.

        Args:
            model_path: Path to saved model (optional)
            contamination: Expected fraud rate (default 10%)
        """
        self.contamination = contamination
        self.model = None
        self.scaler = StandardScaler()
        self.feature_names = []
        self.onnx_session = None

        if model_path:
            self.load_model(model_path)

    def train(self, data: pd.DataFrame, target: Optional[pd.Series] = None):
        """
        Train fraud detection model.

        Args:
            data: Training features DataFrame
            target: Optional labels (for supervised learning)
        """
        self.feature_names = list(data.columns)

        # Scale features
        X_scaled = self.scaler.fit_transform(data)

        # Train Isolation Forest for anomaly detection
        self.model = IsolationForest(
            contamination=self.contamination,
            random_state=42,
            n_estimators=100,
            n_jobs=-1
        )
        self.model.fit(X_scaled)

        print(f"✓ Model trained on {len(data)} samples")
        print(f"  Features: {len(self.feature_names)}")

    def predict(self, data: pd.DataFrame) -> dict:
        """
        Predict fraud risk for new claims.

        Args:
            data: Features DataFrame

        Returns:
            Dictionary with predictions and risk scores
        """
        if self.model is None and self.onnx_session is None:
            raise ValueError("No model loaded. Train or load a model first.")

        # Scale features
        X_scaled = self.scaler.transform(data)

        results = {
            "timestamp": datetime.now().isoformat(),
            "predictions": [],
            "risk_scores": [],
            "flags": []
        }

        if self.onnx_session:
            # Use ONNX model
            input_name = self.onnx_session.get_inputs()[0].name
            predictions = self.onnx_session.run(
                None,
                {input_name: X_scaled.astype(np.float32)}
            )
            # ONNX IsolationForest output
            labels = predictions[0]
            scores = predictions[1] if len(predictions) > 1 else None
        else:
            # Use sklearn model
            labels = self.model.predict(X_scaled)
            scores = self.model.decision_function(X_scaled)

        for i, (label, score) in enumerate(zip(labels, scores if scores is not None else [0]*len(labels))):
            is_fraud = label == -1 if self.onnx_session is None else label[0] == -1
            risk_score = abs(score) if scores is not None else 0

            results["predictions"].append(int(is_fraud))
            results["risk_scores"].append(float(risk_score))

            # Generate flags for suspicious patterns
            flags = self._generate_flags(data.iloc[i], risk_score)
            results["flags"].append(flags)

        return results

    def _generate_flags(self, claim: pd.Series, risk_score: float) -> list:
        """Generate fraud flags based on claim characteristics."""
        flags = []

        # High claim amount
        if 'claim_amount' in claim.index and claim['claim_amount'] > 50000:
            flags.append("HIGH_CLAIM_AMOUNT")

        # Recent policy
        if 'policy_age_days' in claim.index and claim['policy_age_days'] < 30:
            flags.append("RECENT_POLICY")

        # Multiple claims
        if 'previous_claims' in claim.index and claim['previous_claims'] > 3:
            flags.append("MULTIPLE_PREVIOUS_CLAIMS")

        # High risk score
        if risk_score > 0.7:
            flags.append("HIGH_RISK_SCORE")

        # Unusual timing
        if 'claim_hour' in claim.index and claim['claim_hour'] in [0, 1, 2, 3, 4, 5]:
            flags.append("UNUSUAL_TIMING")

        return flags

    def save_model(self, path: str, export_onnx: bool = True):
        """
        Save model to disk.

        Args:
            path: Directory path to save model
            export_onnx: Whether to also export ONNX format
        """
        os.makedirs(path, exist_ok=True)

        # Save sklearn model
        model_file = os.path.join(path, "fraud_model.pkl")
        with open(model_file, 'wb') as f:
            pickle.dump({
                'model': self.model,
                'scaler': self.scaler,
                'feature_names': self.feature_names
            }, f)
        print(f"✓ Model saved: {model_file}")

        # Export ONNX for edge deployment
        if export_onnx and HAS_SKL2ONNX and self.model:
            onnx_path = os.path.join(path, "fraud_model.onnx")
            initial_type = [
                ('float_input', FloatTensorType([None, len(self.feature_names)]))
            ]
            onnx_model = convert_sklearn(self.model, initial_types=initial_type)
            with open(onnx_path, 'wb') as f:
                f.write(onnx_model.SerializeToString())
            print(f"✓ ONNX model exported: {onnx_path}")

    def load_model(self, path: str):
        """
        Load model from disk.

        Args:
            path: Path to model file or directory
        """
        if os.path.isdir(path):
            # Try ONNX first
            onnx_path = os.path.join(path, "fraud_model.onnx")
            pkl_path = os.path.join(path, "fraud_model.pkl")

            if HAS_ONNX and os.path.exists(onnx_path):
                self.onnx_session = ort.InferenceSession(onnx_path)
                print(f"✓ ONNX model loaded: {onnx_path}")
                return

            if os.path.exists(pkl_path):
                path = pkl_path
            else:
                raise FileNotFoundError(f"No model found in {path}")

        # Load sklearn model
        with open(path, 'rb') as f:
            data = pickle.load(f)
            self.model = data['model']
            self.scaler = data['scaler']
            self.feature_names = data['feature_names']

        print(f"✓ Model loaded: {path}")

    def analyze_patterns(self, data: pd.DataFrame) -> dict:
        """
        Analyze fraud patterns in data.

        Args:
            data: Claims data

        Returns:
            Pattern analysis results
        """
        analysis = {
            "total_claims": len(data),
            "high_risk_claims": 0,
            "pattern_counts": {},
            "recommendations": []
        }

        # Count suspicious patterns
        patterns = {
            "high_amount": len(data[data.get('claim_amount', 0) > 50000]),
            "recent_policy": len(data[data.get('policy_age_days', 365) < 30]),
            "multiple_claims": len(data[data.get('previous_claims', 0) > 3]),
            "unusual_timing": len(data[data.get('claim_hour', 12).isin([0, 1, 2, 3, 4, 5])])
        }

        analysis["pattern_counts"] = patterns
        analysis["high_risk_claims"] = sum(patterns.values())

        # Generate recommendations
        if patterns["high_amount"] > 0:
            analysis["recommendations"].append(
                "Review high-value claims (> $50,000) for documentation completeness"
            )
        if patterns["recent_policy"] > 0:
            analysis["recommendations"].append(
                "Flag claims from policies less than 30 days old for additional verification"
            )
        if patterns["multiple_claims"] > 0:
            analysis["recommendations"].append(
                "Investigate claimants with multiple previous claims"
            )

        return analysis


def generate_sample_data(n_samples: int = 1000) -> pd.DataFrame:
    """Generate sample claims data for testing."""
    np.random.seed(42)

    data = pd.DataFrame({
        'claim_amount': np.random.exponential(10000, n_samples),
        'policy_age_days': np.random.randint(1, 3650, n_samples),
        'previous_claims': np.random.poisson(1, n_samples),
        'claim_hour': np.random.randint(0, 24, n_samples),
        'claim_day_of_week': np.random.randint(0, 7, n_samples),
        'claimant_age': np.random.randint(18, 90, n_samples),
        'policy_type': np.random.randint(0, 5, n_samples),
        'region_risk_score': np.random.uniform(0, 1, n_samples),
        'deductible_ratio': np.random.uniform(0.05, 0.3, n_samples),
        'coverage_limit': np.random.randint(50000, 500000, n_samples),
    })

    # Add some fraud indicators
    fraud_mask = np.random.random(n_samples) < 0.1  # 10% fraud rate
    data.loc[fraud_mask, 'claim_amount'] *= 2  # Higher amounts
    data.loc[fraud_mask, 'policy_age_days'] = np.random.randint(1, 60, fraud_mask.sum())  # Recent policies
    data.loc[fraud_mask, 'previous_claims'] += 3  # More previous claims

    return data


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Fraud Detection System for Insurance Claims"
    )
    parser.add_argument(
        "--train",
        action="store_true",
        help="Train model on sample data"
    )
    parser.add_argument(
        "--predict",
        help="Predict fraud for input CSV file"
    )
    parser.add_argument(
        "--model",
        default="./model",
        help="Path to model directory"
    )
    parser.add_argument(
        "--output",
        help="Output directory for results"
    )
    parser.add_argument(
        "--contamination",
        type=float,
        default=0.1,
        help="Expected fraud rate (default: 0.1)"
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run demo with sample data"
    )

    args = parser.parse_args()

    detector = FraudDetector(contamination=args.contamination)

    if args.demo:
        print("="*50)
        print("FRAUD DETECTION DEMO")
        print("="*50)

        # Generate sample data
        print("\nGenerating sample claims data...")
        data = generate_sample_data(1000)
        print(f"✓ Generated {len(data)} sample claims")

        # Train model
        print("\nTraining fraud detection model...")
        detector.train(data)

        # Save model
        os.makedirs(args.model, exist_ok=True)
        detector.save_model(args.model)

        # Analyze patterns
        print("\nAnalyzing fraud patterns...")
        analysis = detector.analyze_patterns(data)
        print(json.dumps(analysis, indent=2))

        # Predict on new claims
        print("\nPredicting fraud risk on sample claims...")
        sample_claims = data.sample(5)
        results = detector.predict(sample_claims)

        for i, (idx, row) in enumerate(sample_claims.iterrows()):
            print(f"\nClaim {i+1}:")
            print(f"  Amount: ${row['claim_amount']:,.2f}")
            print(f"  Policy Age: {row['policy_age_days']} days")
            print(f"  Fraud Risk Score: {results['risk_scores'][i]:.4f}")
            print(f"  Flags: {results['flags'][i]}")

        return 0

    if args.train:
        print("Training fraud detection model...")

        # Generate training data
        data = generate_sample_data(10000)
        print(f"✓ Generated {len(data)} training samples")

        # Train
        detector.train(data)

        # Save
        detector.save_model(args.model)
        print(f"✓ Model saved to {args.model}")

        return 0

    if args.predict:
        if not os.path.exists(args.model):
            print(f"Error: Model not found at {args.model}")
            print("Train a model first with --train")
            return 1

        # Load model
        detector.load_model(args.model)

        # Load data
        data = pd.read_csv(args.predict)
        print(f"✓ Loaded {len(data)} claims from {args.predict}")

        # Predict
        results = detector.predict(data)

        # Output
        output_df = data.copy()
        output_df['fraud_prediction'] = results['predictions']
        output_df['risk_score'] = results['risk_scores']
        output_df['flags'] = [str(f) for f in results['flags']]

        if args.output:
            os.makedirs(args.output, exist_ok=True)
            output_file = os.path.join(args.output, "fraud_predictions.csv")
            output_df.to_csv(output_file, index=False)
            print(f"✓ Results saved to {output_file}")
        else:
            print("\nFraud Predictions:")
            print(output_df[['fraud_prediction', 'risk_score', 'flags']].head(10))

        return 0

    # Default: show help
    parser.print_help()
    return 0


if __name__ == "__main__":
    exit(main())