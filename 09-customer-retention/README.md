# Customer Retention Analytics

Predictive models for churn prediction and customer lifetime value.

## Features

- Churn risk scoring
- Customer lifetime value prediction
- Next best action recommendations
- Policy renewal probability
- Customer segmentation
- ONNX export for edge deployment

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
uv run main.py --train --model ./retention_model.pkl
```

### Predict churn

```bash
uv run main.py --predict customers.csv --model ./retention_model.pkl
```

### Segment customers

```bash
uv run main.py --segment --model ./retention_model.pkl
```

### Calculate CLV

```bash
uv run main.py --clv customer.json
```

## Input Format

### Customer Data CSV

| Column | Description |
|--------|-------------|
| tenure_months | Months as customer |
| monthly_premium | Monthly premium amount |
| total_claims | Number of claims filed |
| claim_amount_total | Total claim amount |
| policy_changes | Number of policy changes |
| customer_service_calls | Customer service interactions |
| late_payments | Number of late payments |
| age | Customer age |
| num_policies | Number of policies |
| referral_count | Number of referrals |
| digital_engagement_score | Digital engagement (0-100) |
| nps_score | Net Promoter Score (0-10) |
| region_risk_score | Regional risk (0-1) |
| competitor_price_ratio | Competitor price ratio |

### Customer JSON for CLV

```json
{
  "customer_id": "CUST-12345",
  "monthly_premium": 150,
  "tenure_months": 24,
  "claim_amount_total": 2000,
  "retention_rate": 0.85,
  "profit_margin": 0.15
}
```

## Output Format

### Churn Prediction

```json
{
  "predictions": [
    {
      "customer_id": "CUST-00001",
      "churn_probability": 0.35,
      "churn_prediction": 0,
      "risk_level": "medium",
      "recommended_actions": [
        "Personalized discount offer (5-10%)",
        "Proactive customer service call"
      ]
    }
  ]
}
```

### Customer Segmentation

```json
{
  "segments": {
    "champions": ["CUST-00001", "CUST-00002"],
    "loyal_customers": ["CUST-00003"],
    "at_risk": ["CUST-00004"]
  },
  "summary": {
    "champions": {"count": 50, "percentage": 10},
    "loyal_customers": {"count": 100, "percentage": 20}
  }
}
```

### CLV Calculation

```json
{
  "customer_id": "CUST-12345",
  "clv": 15420.50,
  "clv_3_year": 8100.00,
  "clv_5_year": 12150.00,
  "avg_lifespan_years": 6.7,
  "annual_profit": 270.00
}
```

## Risk Levels

| Level | Probability | Actions |
|-------|-------------|---------|
| Low | 0-30% | Standard service |
| Medium | 30-60% | Discount offers, proactive calls |
| High | 60-80% | Significant discounts, account manager |
| Critical | 80-100% | Executive intervention, max offers |

## Customer Segments

| Segment | Description |
|---------|-------------|
| Champions | Low churn, high tenure, high premium |
| Loyal Customers | Low churn, good tenure |
| Potential Loyalists | Medium churn, growing tenure |
| At Risk | High churn probability |
| Can't Lose | High value, high churn risk |
| Hibernating | Low engagement |

## Hardware Requirements

- **Minimum**: Raspberry Pi 4 (4GB RAM)
- **Recommended**: Edge server (8GB+ RAM)

## Performance

- Inference time: <50ms per customer
- Model size: ~5MB (XGBoost ONNX)
- Memory usage: ~100MB