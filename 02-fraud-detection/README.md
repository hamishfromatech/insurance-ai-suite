# Fraud Detection System

Real-time fraud pattern detection on local claim and policy data.

## Features

- Anomaly detection in claim submissions
- Pattern matching against known fraud schemes
- Risk scoring per claim
- ONNX export for edge deployment
- Zero sensitive data leaves premises

## Installation

```bash
uv sync
```

## Usage

### Run demo

```bash
uv run main.py --demo
```

### Train model

```bash
uv run main.py --train --model ./model
```

### Predict fraud

```bash
uv run main.py --predict claims.csv --model ./model --output ./results/
```

## Input Format

CSV file with columns:

| Column | Description |
|--------|-------------|
| claim_amount | Claim amount in dollars |
| policy_age_days | Days since policy inception |
| previous_claims | Number of previous claims |
| claim_hour | Hour of day (0-23) |
| claim_day_of_week | Day of week (0-6) |
| claimant_age | Age of claimant |
| policy_type | Policy type code (0-4) |
| region_risk_score | Regional risk score (0-1) |
| deductible_ratio | Deductible as ratio of claim |
| coverage_limit | Policy coverage limit |

## Output

```json
{
  "timestamp": "2026-03-23T10:30:00",
  "predictions": [0, 1, 0],
  "risk_scores": [0.12, 0.85, 0.23],
  "flags": [
    [],
    ["HIGH_CLAIM_AMOUNT", "RECENT_POLICY"],
    ["MULTIPLE_PREVIOUS_CLAIMS"]
  ]
}
```

## Model Export

The system automatically exports ONNX format for edge deployment:

```python
# Load ONNX model on edge device
import onnxruntime as ort
session = ort.InferenceSession("fraud_model.onnx")
results = session.run(None, {"float_input": claim_data})
```

## Performance

- Inference time: <50ms per claim
- Model size: ~2MB (ONNX)
- Memory usage: ~100MB

## Hardware Requirements

- **Minimum**: Raspberry Pi 4 (4GB RAM)
- **Recommended**: Edge server (8GB+ RAM)