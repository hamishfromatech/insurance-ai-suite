Customer Retention Analytics
Predictive models for churn prediction and customer lifetime value

import os
import json
import argparse
import pickle
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

try:
    from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import classification_report, confusion_matrix
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False

try:
    import xgboost as xgb
    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False

try:
    import onnxruntime as ort
    HAS_ONNX = True
except ImportError:
    HAS_ONNX = False


class CustomerRetentionAnalyzer:
    """Predictive analytics for customer retention."""

    # Feature columns for churn prediction
    CHURN_FEATURES = [
        'tenure_months',
        'monthly_premium',
        'total_claims',
        'claim_amount_total',
        'policy_changes',
        'customer_service_calls',
        'late_payments',
        'age',
        'num_policies',
        'referral_count',
        'digital_engagement_score',
        'nps_score',
        'region_risk_score',
        'competitor_price_ratio'
    ]

    # Churn risk levels
    RISK_LEVELS = {
        'low': (0, 0.3),
        'medium': (0.3, 0.6),
        'high': (0.6, 0.8),
        'critical': (0.8, 1.0)
    }

    # Retention actions
    RETENTION_ACTIONS = {
        'low': [
            "Continue standard service",
            "Annual satisfaction survey"
        ],
        'medium': [
            "Personalized discount offer (5-10%)",
            "Proactive customer service call",
            "Policy review appointment"
        ],
        'high': [
            "Significant discount offer (15-20%)",
            "Dedicated account manager",
            "Loyalty program enrollment",
            "Premium service upgrade"
        ],
        'critical': [
            "Executive intervention",
            "Maximum retention offer (25%+)",
            "Custom policy restructuring",
            "Immediate personal outreach"
        ]
    }

    def __init__(self, model_path: str = None):
        """
        Initialize retention analyzer.

        Args:
            model_path: Path to saved model (optional)
        """
        self.model = None
        self.scaler = StandardScaler()
        self.feature_names = self.CHURN_FEATURES.copy()
        self.onnx_session = None

        if model_path:
            self.load_model(model_path)

    def train(self, data: pd.DataFrame, target: str = 'churned') -> Dict:
        """
        Train churn prediction model.

        Args:
            data: Training data with features and target
            target: Name of target column

        Returns:
            Training results
        """
        # Prepare features
        X = data[self.feature_names].fillna(0)
        y = data[target]

        # Scale features
        X_scaled = self.scaler.fit_transform(X)

        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X_scaled, y, test_size=0.2, random_state=42
        )

        # Train model
        if HAS_XGBOOST:
            self.model = xgb.XGBClassifier(
                n_estimators=100,
                max_depth=6,
                learning_rate=0.1,
                random_state=42
            )
        else:
            self.model = GradientBoostingClassifier(
                n_estimators=100,
                max_depth=6,
                learning_rate=0.1,
                random_state=42
            )

        self.model.fit(X_train, y_train)

        # Evaluate
        y_pred = self.model.predict(X_test)
        y_prob = self.model.predict_proba(X_test)[:, 1]

        results = {
            'training_samples': len(X_train),
            'test_samples': len(X_test),
            'accuracy': float(self.model.score(X_test, y_test)),
            'feature_importance': dict(zip(
                self.feature_names,
                self.model.feature_importances_.tolist()
                if hasattr(self.model, 'feature_importances_')
                else [0] * len(self.feature_names)
            ))
        }

        print(f"✓ Model trained on {len(X_train)} samples")
        print(f"  Accuracy: {results['accuracy']:.2%}")

        return results

    def predict_churn(self, customer_data: pd.DataFrame) -> Dict:
        """
        Predict churn probability for customers.

        Args:
            customer_data: Customer features DataFrame

        Returns:
            Prediction results
        """
        if self.model is None and self.onnx_session is None:
            raise ValueError("No model loaded. Train or load a model first.")

        # Prepare features
        X = customer_data[self.feature_names].fillna(0)

        if self.onnx_session:
            # Use ONNX model
            input_name = self.onnx_session.get_inputs()[0].name
            X_scaled = self.scaler.transform(X).astype(np.float32)
            predictions = self.onnx_session.run(None, {input_name: X_scaled})
            churn_prob = predictions[1][:, 1] if len(predictions) > 1 else predictions[0]
            churn_pred = (churn_prob > 0.5).astype(int)
        else:
            # Use sklearn/xgboost model
            X_scaled = self.scaler.transform(X)
            churn_prob = self.model.predict_proba(X_scaled)[:, 1]
            churn_pred = self.model.predict(X_scaled)

        results = {
            'timestamp': datetime.now().isoformat(),
            'predictions': []
        }

        for i, (prob, pred) in enumerate(zip(churn_prob, churn_pred)):
            risk_level = self._get_risk_level(prob)
            actions = self.RETENTION_ACTIONS.get(risk_level, [])

            results['predictions'].append({
                'customer_id': customer_data.index[i] if hasattr(customer_data, 'index') else i,
                'churn_probability': float(prob),
                'churn_prediction': int(pred),
                'risk_level': risk_level,
                'recommended_actions': actions
            })

        return results

    def _get_risk_level(self, probability: float) -> str:
        """Get risk level from probability."""
        for level, (low, high) in self.RISK_LEVELS.items():
            if low <= probability < high:
                return level
        return 'critical'

    def calculate_lifetime_value(self, customer_data: Dict) -> Dict:
        """
        Calculate customer lifetime value (CLV).

        Args:
            customer_data: Customer information dictionary

        Returns:
            CLV calculation results
        """
        # Extract values
        monthly_premium = customer_data.get('monthly_premium', 100)
        tenure_months = customer_data.get('tenure_months', 12)
        claim_ratio = customer_data.get('claim_amount_total', 0) / max(tenure_months, 1)
        retention_rate = customer_data.get('retention_rate', 0.85)
        profit_margin = customer_data.get('profit_margin', 0.15)

        # Calculate average customer lifespan
        avg_lifespan = 1 / (1 - retention_rate) if retention_rate < 1 else 120

        # Calculate CLV
        monthly_profit = monthly_premium * profit_margin
        annual_profit = monthly_profit * 12

        # Adjust for claims
        claim_adjustment = max(0, 1 - (claim_ratio / monthly_premium))

        # Simple CLV formula
        clv = annual_profit * avg_lifespan * claim_adjustment * retention_rate

        # Calculate CLV segments
        clv_3_year = annual_profit * 3 * claim_adjustment
        clv_5_year = annual_profit * 5 * claim_adjustment * retention_rate
        clv_10_year = annual_profit * 10 * claim_adjustment * (retention_rate ** 2)

        return {
            'customer_id': customer_data.get('customer_id', 'unknown'),
            'clv': round(clv, 2),
            'clv_3_year': round(clv_3_year, 2),
            'clv_5_year': round(clv_5_year, 2),
            'clv_10_year': round(clv_10_year, 2),
            'avg_lifespan_years': round(avg_lifespan / 12, 1),
            'annual_profit': round(annual_profit, 2),
            'retention_rate': retention_rate
        }

    def segment_customers(self, customer_data: pd.DataFrame) -> Dict:
        """
        Segment customers into groups.

        Args:
            customer_data: Customer features DataFrame

        Returns:
            Segmentation results
        """
        segments = {
            'champions': [],
            'loyal_customers': [],
            'potential_loyalists': [],
            'at_risk': [],
            'cant_lose': [],
            'hibernating': []
        }

        # Predict churn for all customers
        predictions = self.predict_churn(customer_data)

        for i, pred in enumerate(predictions['predictions']):
            customer_id = pred['customer_id']
            churn_prob = pred['churn_probability']

            # Get customer metrics
            tenure = customer_data.iloc[i].get('tenure_months', 0)
            premium = customer_data.iloc[i].get('monthly_premium', 0)
            claims = customer_data.iloc[i].get('total_claims', 0)

            # Segment logic
            if churn_prob < 0.2 and tenure > 24 and premium > 100:
                segments['champions'].append(customer_id)
            elif churn_prob < 0.3 and tenure > 12:
                segments['loyal_customers'].append(customer_id)
            elif churn_prob < 0.4 and tenure > 6:
                segments['potential_loyalists'].append(customer_id)
            elif churn_prob > 0.6 and tenure > 24:
                segments['cant_lose'].append(customer_id)
            elif churn_prob > 0.5:
                segments['at_risk'].append(customer_id)
            else:
                segments['hibernating'].append(customer_id)

        # Calculate segment sizes
        segment_summary = {
            name: {
                'count': len(customers),
                'percentage': len(customers) / len(customer_data) * 100
            }
            for name, customers in segments.items()
        }

        return {
            'segments': segments,
            'summary': segment_summary,
            'timestamp': datetime.now().isoformat()
        }

    def get_next_best_action(self, customer_data: Dict, churn_prob: float) -> Dict:
        """
        Get next best action for customer retention.

        Args:
            customer_data: Customer information
            churn_prob: Churn probability

        Returns:
            Recommended actions
        """
        risk_level = self._get_risk_level(churn_prob)
        base_actions = self.RETENTION_ACTIONS.get(risk_level, [])

        # Customize based on customer data
        personalized_actions = []

        tenure = customer_data.get('tenure_months', 0)
        premium = customer_data.get('monthly_premium', 0)
        claims = customer_data.get('total_claims', 0)
        nps = customer_data.get('nps_score', 0)

        # Long-tenure customer at risk
        if tenure > 24 and churn_prob > 0.5:
            personalized_actions.append({
                'action': 'Loyalty bonus',
                'description': f'Offer ${premium * 2:.0f} loyalty credit for {tenure} months of membership',
                'priority': 'high'
            })

        # High-value customer
        if premium > 200 and churn_prob > 0.3:
            personalized_actions.append({
                'action': 'Premium service upgrade',
                'description': 'Offer complimentary premium service tier',
                'priority': 'high'
            })

        # Low NPS score
        if nps < 5:
            personalized_actions.append({
                'action': 'Satisfaction follow-up',
                'description': 'Schedule personal call to address concerns',
                'priority': 'medium'
            })

        # Recent claims
        if claims > 2:
            personalized_actions.append({
                'action': 'Claims support',
                'description': 'Proactive claims status update and support',
                'priority': 'medium'
            })

        return {
            'customer_id': customer_data.get('customer_id', 'unknown'),
            'risk_level': risk_level,
            'churn_probability': churn_prob,
            'base_actions': base_actions,
            'personalized_actions': personalized_actions,
            'timestamp': datetime.now().isoformat()
        }

    def save_model(self, path: str, export_onnx: bool = True):
        """Save model to disk."""
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else '.', exist_ok=True)

        # Save sklearn/xgboost model
        with open(path, 'wb') as f:
            pickle.dump({
                'model': self.model,
                'scaler': self.scaler,
                'feature_names': self.feature_names
            }, f)
        print(f"✓ Model saved to {path}")

        # Export ONNX
        if export_onnx and HAS_SKLEARN:
            try:
                from skl2onnx import convert_sklearn
                from skl2onnx.common.data_types import FloatTensorType

                initial_type = [('float_input', FloatTensorType([None, len(self.feature_names)]))]

                # Convert if sklearn model
                if hasattr(self.model, 'predict_proba'):
                    onnx_model = convert_sklearn(self.model, initial_types=initial_type)
                    onnx_path = path.replace('.pkl', '.onnx')
                    with open(onnx_path, 'wb') as f:
                        f.write(onnx_model.SerializeToString())
                    print(f"✓ ONNX model exported to {onnx_path}")
            except ImportError:
                print("Note: skl2onnx not available for ONNX export")

    def load_model(self, path: str):
        """Load model from disk."""
        # Try ONNX first
        onnx_path = path.replace('.pkl', '.onnx')
        if HAS_ONNX and os.path.exists(onnx_path):
            self.onnx_session = ort.InferenceSession(onnx_path)
            print(f"✓ ONNX model loaded from {onnx_path}")
            return

        # Load pickle model
        with open(path, 'rb') as f:
            data = pickle.load(f)
            self.model = data['model']
            self.scaler = data['scaler']
            self.feature_names = data['feature_names']
        print(f"✓ Model loaded from {path}")


def generate_sample_data(n_customers: int = 1000) -> pd.DataFrame:
    """Generate sample customer data for testing."""
    np.random.seed(42)

    data = pd.DataFrame({
        'customer_id': [f'CUST-{i:05d}' for i in range(n_customers)],
        'tenure_months': np.random.randint(1, 120, n_customers),
        'monthly_premium': np.random.uniform(50, 500, n_customers),
        'total_claims': np.random.poisson(2, n_customers),
        'claim_amount_total': np.random.exponential(2000, n_customers),
        'policy_changes': np.random.poisson(1, n_customers),
        'customer_service_calls': np.random.poisson(2, n_customers),
        'late_payments': np.random.poisson(1, n_customers),
        'age': np.random.randint(18, 80, n_customers),
        'num_policies': np.random.randint(1, 5, n_customers),
        'referral_count': np.random.poisson(1, n_customers),
        'digital_engagement_score': np.random.uniform(0, 100, n_customers),
        'nps_score': np.random.randint(0, 11, n_customers),
        'region_risk_score': np.random.uniform(0, 1, n_customers),
        'competitor_price_ratio': np.random.uniform(0.8, 1.2, n_customers)
    })

    # Generate churn target (based on features)
    churn_prob = (
        0.1 +
        0.3 * (data['customer_service_calls'] > 3).astype(float) +
        0.2 * (data['late_payments'] > 2).astype(float) +
        0.2 * (data['competitor_price_ratio'] < 0.9).astype(float) +
        0.1 * (data['nps_score'] < 5).astype(float) -
        0.2 * (data['tenure_months'] > 24).astype(float) -
        0.1 * (data['digital_engagement_score'] > 50).astype(float)
    )
    data['churned'] = (np.random.random(n_customers) < churn_prob).astype(int)

    return data


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Customer Retention Analytics"
    )
    parser.add_argument(
        "--train",
        action="store_true",
        help="Train model on sample data"
    )
    parser.add_argument(
        "--predict",
        help="Predict churn for customer data CSV"
    )
    parser.add_argument(
        "--segment",
        action="store_true",
        help="Segment customers"
    )
    parser.add_argument(
        "--clv",
        help="Calculate CLV for customer JSON file"
    )
    parser.add_argument(
        "--model",
        default="./retention_model.pkl",
        help="Path to model file"
    )
    parser.add_argument(
        "--output",
        help="Output directory for results"
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run demo with sample data"
    )

    args = parser.parse_args()

    analyzer = CustomerRetentionAnalyzer()

    if args.demo:
        print("="*50)
        print("CUSTOMER RETENTION ANALYTICS DEMO")
        print("="*50)

        # Generate sample data
        print("\nGenerating sample customer data...")
        data = generate_sample_data(500)
        print(f"✓ Generated {len(data)} customer records")

        # Train model
        print("\nTraining churn prediction model...")
        train_results = analyzer.train(data)
        print(f"  Accuracy: {train_results['accuracy']:.2%}")

        # Save model
        os.makedirs(os.path.dirname(args.model) if os.path.dirname(args.model) else '.', exist_ok=True)
        analyzer.save_model(args.model)

        # Predict churn
        print("\nPredicting churn for sample customers...")
        sample = data.head(10)
        predictions = analyzer.predict_churn(sample)

        for pred in predictions['predictions'][:5]:
            print(f"\nCustomer {pred['customer_id']}:")
            print(f"  Churn Probability: {pred['churn_probability']:.2%}")
            print(f"  Risk Level: {pred['risk_level'].upper()}")
            print(f"  Actions: {pred['recommended_actions'][0]}")

        # Segment customers
        print("\n" + "="*50)
        print("CUSTOMER SEGMENTATION")
        print("="*50)
        segmentation = analyzer.segment_customers(data)
        for segment, info in segmentation['summary'].items():
            if info['count'] > 0:
                print(f"  {segment}: {info['count']} ({info['percentage']:.1f}%)")

        # Calculate CLV
        print("\n" + "="*50)
        print("CUSTOMER LIFETIME VALUE")
        print("="*50)
        sample_customer = {
            'customer_id': 'CUST-00001',
            'monthly_premium': 150,
            'tenure_months': 24,
            'claim_amount_total': 2000,
            'retention_rate': 0.85,
            'profit_margin': 0.15
        }
        clv = analyzer.calculate_lifetime_value(sample_customer)
        print(f"  CLV: ${clv['clv']:,.2f}")
        print(f"  3-Year Value: ${clv['clv_3_year']:,.2f}")
        print(f"  5-Year Value: ${clv['clv_5_year']:,.2f}")

        return 0

    if args.train:
        print("Training customer retention model...")

        # Generate training data
        data = generate_sample_data(10000)
        print(f"✓ Generated {len(data)} training samples")

        # Train
        results = analyzer.train(data)

        # Save
        analyzer.save_model(args.model)
        print(f"✓ Model saved to {args.model}")

        return 0

    if args.predict:
        if not os.path.exists(args.model):
            print(f"Error: Model not found at {args.model}")
            print("Train a model first with --train")
            return 1

        # Load model
        analyzer.load_model(args.model)

        # Load customer data
        customer_data = pd.read_csv(args.predict)
        print(f"✓ Loaded {len(customer_data)} customers from {args.predict}")

        # Predict
        predictions = analyzer.predict_churn(customer_data)

        # Output
        if args.output:
            os.makedirs(args.output, exist_ok=True)
            output_file = os.path.join(args.output, "churn_predictions.json")
            with open(output_file, 'w') as f:
                json.dump(predictions, f, indent=2, default=str)
            print(f"✓ Results saved to {output_file}")
        else:
            print(json.dumps(predictions, indent=2, default=str))

        return 0

    if args.segment:
        if not os.path.exists(args.model):
            print(f"Error: Model not found at {args.model}")
            return 1

        analyzer.load_model(args.model)

        # Generate sample data for demo
        data = generate_sample_data(500)
        segmentation = analyzer.segment_customers(data)

        print(json.dumps(segmentation, indent=2, default=str))
        return 0

    if args.clv:
        with open(args.clv, 'r') as f:
            customer_data = json.load(f)

        clv = analyzer.calculate_lifetime_value(customer_data)
        print(json.dumps(clv, indent=2))
        return 0

    parser.print_help()
    return 0


if __name__ == "__main__":
    exit(main())