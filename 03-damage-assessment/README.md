# Damage Assessment & Estimation

Local computer vision tool to assess vehicle/property damage from images.

## Features

- Damage detection and localization
- Severity classification (none, minor, moderate, severe, total_loss)
- Repair cost estimation
- Before/after comparison
- Works offline - no cloud API calls

## Installation

```bash
uv sync
```

## Usage

### Assess single image

```bash
uv run main.py damage_photo.jpg
```

### Assess directory of images

```bash
uv run main.py ./damage_photos/ -o ./results/
```

### Property damage assessment

```bash
uv run main.py house_damage.jpg --type property
```

### Compare before/after images

```bash
uv run main.py --compare before.jpg after.jpg
```

### Run demo

```bash
uv run main.py --demo
```

## Output Format

```json
{
  "source": "damage_photo.jpg",
  "timestamp": "2026-03-23T10:30:00",
  "damage_type": "vehicle",
  "damage_regions": [
    {
      "bbox": [100, 150, 200, 100],
      "area": 15000,
      "color_variance": 45.2,
      "texture_score": 120.5
    }
  ],
  "classification": {
    "detected_types": ["scratch", "dent"],
    "primary_damage": "scratch",
    "confidence_scores": {
      "scratch": 0.85,
      "dent": 0.42
    }
  },
  "severity": "moderate",
  "repair_estimate": {
    "low": 400,
    "mid": 500,
    "high": 750,
    "currency": "USD"
  },
  "confidence": 0.75
}
```

## Supported Damage Types

### Vehicle
- scratch
- dent
- crack
- broken_glass
- collision
- rust

### Property
- crack
- water_damage
- fire_damage
- structural
- roof_damage
- mold

## Hardware Requirements

- **Minimum**: Raspberry Pi 4 (4GB RAM)
- **Recommended**: NVIDIA Jetson Nano or Raspberry Pi 5 + Coral Edge TPU

## Performance

- Processing time: <200ms per image
- Model size: ~10MB (MobileNet SSD INT8)
- Memory usage: ~300MB