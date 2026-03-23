# Document OCR & Claims Intake Processor

Local OCR system to extract data from insurance forms, medical reports, and claim documents.

## Features

- On-device text recognition using PaddleOCR
- Form field extraction and validation
- Document classification (policy docs, claims, medical records)
- Structured data export to JSON
- Works offline - no cloud API calls

## Installation

```bash
# Install dependencies with uv
uv sync

# Or install paddlepaddle separately if needed
uv pip install paddlepaddle paddleocr
```

## Usage

### Process a single image

```bash
uv run main.py document.png
```

### Process a directory of images

```bash
uv run main.py ./documents/ -o ./output/
```

### Run demo

```bash
uv run main.py --demo
```

### Use GPU acceleration

```bash
uv run main.py document.png --gpu
```

## Output Format

```json
{
  "source": "document.png",
  "timestamp": "2026-03-23T10:30:00",
  "text_blocks": [
    {
      "text": "Claim Number: CLM-2024-00123",
      "confidence": 0.98,
      "bounding_box": [[x1,y1], [x2,y2], ...]
    }
  ],
  "full_text": "All extracted text...",
  "fields": {
    "claim_number": "CLM-2024-00123",
    "policy_number": "POL-987654",
    "date": "03/23/2026",
    "amount": "$5,250.00"
  }
}
```

## Hardware Requirements

- **Minimum**: Raspberry Pi 4 (4GB RAM)
- **Recommended**: Raspberry Pi 5 (8GB RAM) or mini PC
- **Optional**: Google Coral Edge TPU for acceleration

## Performance

- Processing time: <500ms per page
- Model size: ~15MB (mobile models)
- Memory usage: ~500MB

## Privacy Benefits

- Zero document data sent to cloud
- HIPAA/SOX compliant with local processing
- Works offline for field agents