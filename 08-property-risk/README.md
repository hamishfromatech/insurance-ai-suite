# Property Risk Assessment Tool

Computer vision tool for property risk assessment from images/videos.

## Features

- Roof condition assessment
- Structural element detection
- Risk factor identification
- Fire/flood risk analysis
- Construction material classification
- Works offline - no cloud API calls

## Installation

```bash
uv sync
```

## Usage

### Assess single property

```bash
uv run main.py property_photo.jpg
```

### Assess directory of properties

```bash
uv run main.py ./property_photos/ -o ./results/
```

### With property data

```bash
uv run main.py property_photo.jpg --property-data property_info.json
```

### Run demo

```bash
uv run main.py --demo
```

## Input Format

### Property Data JSON (optional)

```json
{
  "property_id": "PROP-12345",
  "property_age": 25,
  "flood_zone": false,
  "fire_zone": true,
  "previous_claims": 2,
  "square_footage": 2500,
  "construction_type": "wood_frame"
}
```

## Output Format

```json
{
  "source": "property_photo.jpg",
  "timestamp": "2026-03-23T10:30:00",
  "risk_score": 35.5,
  "risk_grade": "B",
  "detected_risks": {
    "roof_condition": "fair",
    "fire_risk": "moderate",
    "structural_issues": "none",
    "water_damage": "none"
  },
  "recommendations": [
    "Schedule roof inspection and consider replacement",
    "Create defensible space around property"
  ],
  "image_analysis": {
    "dimensions": {"width": 1920, "height": 1080},
    "color_analysis": {
      "brightness": 150.5,
      "contrast": 45.2
    }
  }
}
```

## Risk Factors

| Factor | Weight | Values |
|--------|--------|--------|
| Roof Condition | 25% | new, good, fair, poor, damaged |
| Structural Issues | 20% | none, minor, moderate, severe |
| Fire Risk | 15% | low, moderate, high, extreme |
| Flood Risk | 15% | low, moderate, high, extreme |
| Security Features | 10% | full, partial, minimal, none |
| Property Age | 10% | new, modern, older, historic |
| Proximity Risks | 5% | none, low, moderate, high |

## Risk Grades

| Grade | Score Range | Risk Level |
|-------|-------------|------------|
| A | 0-19 | Low |
| B | 20-39 | Moderate |
| C | 40-59 | Average |
| D | 60-79 | High |
| F | 80-100 | Very High |

## Hardware Requirements

- **Minimum**: Raspberry Pi 5 + Pi Camera
- **Recommended**: NVIDIA Jetson Nano or Coral Edge TPU
- **Optimal**: Edge server with GPU

## Performance

- Processing time: <200ms per image
- Model size: ~25MB (MobileNetV3)
- Memory usage: ~300MB

## Use Cases

- Property inspections
- Renewal risk reassessment
- Catastrophe pre-assessment
- Construction type verification