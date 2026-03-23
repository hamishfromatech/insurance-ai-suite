# Telematics Risk Analyzer

Edge AI system for processing vehicle telematics data locally.

## Features

- Real-time driving behavior analysis
- Risk scoring based on acceleration, braking, speed
- Accident detection and emergency response
- Driver coaching feedback
- Usage-Based Insurance (UBI) calculation
- Works offline - no cloud API calls

## Installation

```bash
uv sync
```

## Usage

### Run demo

```bash
uv run main.py --demo
```

### Run demo with UBI premium calculation

```bash
uv run main.py --demo --ubi --base-premium 1200
```

### Process telematics data

```bash
uv run main.py --process telematics.json
```

### Train model

```bash
uv run main.py --train --model ./telematics_model.pkl
```

## Input Format

JSON array of telematics readings:

```json
[
  {
    "timestamp": "2026-03-23T10:30:00",
    "speed": 55.5,
    "acceleration": 0.5,
    "latitude": 40.7128,
    "longitude": -74.0060,
    "heading": 180,
    "road_type": "urban"
  }
]
```

## Output Format

### Reading Analysis

```json
{
  "timestamp": "2026-03-23T10:30:00",
  "speed": 55.5,
  "acceleration": 0.5,
  "events": [
    {"type": "speeding", "severity": "medium", "value": 55.5}
  ],
  "risk_score": 25.0,
  "emergency": null,
  "recommendations": ["Reduce speed to stay within legal limits"]
}
```

### Trip Summary

```json
{
  "trip_id": "driver_001_20260323_103000",
  "statistics": {
    "total_readings": 100,
    "avg_speed": 48.5,
    "max_speed": 72.3,
    "avg_risk_score": 22.5,
    "event_counts": {"speeding": 3, "hard_braking": 1}
  },
  "risk_grade": "B"
}
```

### UBI Premium

```json
{
  "base_premium": 1000,
  "risk_grade": "B",
  "grade_multiplier": 0.90,
  "final_premium": 900.00,
  "savings": 100.00
}
```

## Risk Grading

| Grade | Risk Score | Premium Impact |
|-------|------------|----------------|
| A | 0-20 | 20% discount |
| B | 21-40 | 10% discount |
| C | 41-60 | No change |
| D | 61-80 | 15% surcharge |
| F | 81-100 | 30% surcharge |

## Hardware Requirements

- **Minimum**: ARM Cortex-M4/M7 (embedded)
- **Recommended**: Raspberry Pi 4 or vehicle computer
- **Ideal**: NVIDIA Jetson for ML acceleration

## Performance

- Processing time: <100ms per reading
- Memory usage: ~50MB
- Suitable for real-time embedded deployment