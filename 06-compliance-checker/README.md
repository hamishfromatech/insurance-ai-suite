# Compliance & Regulatory Checker

Automated compliance checking and regulatory monitoring system.

## Features

- Policy coverage compliance validation
- State regulation checking
- Document completeness verification
- Named entity extraction (spaCy)
- Document classification
- Missing disclosure detection
- Works offline - no cloud API calls

## Installation

```bash
uv sync

# Download spaCy model
python -m spacy download en_core_web_sm
```

## Usage

### Run demo

```bash
uv run main.py --demo
```

### Check policy compliance

```bash
uv run main.py --check policy.json --document policy.txt
```

### Generate full compliance report

```bash
uv run main.py --check policy.json --document policy.txt --report
```

### Extract entities from document

```bash
uv run main.py --extract --document policy.txt
```

### Classify document type

```bash
uv run main.py --classify --document policy.txt
```

## Input Format

### Policy JSON

```json
{
  "policy_id": "POL-2024-123456",
  "policy_type": "homeowner",
  "location": "coastal",
  "state": "FL",
  "liability_limit": 300000,
  "dwelling_coverage": 350000,
  "personal_property_ratio": 0.6,
  "agent_licensed": true,
  "rate_filed": true
}
```

## Output Format

### Compliance Check

```json
{
  "policy_id": "POL-2024-123456",
  "compliant": true,
  "violations": [],
  "warnings": [],
  "passed_checks": [
    {
      "category": "coverage",
      "rule": "min_liability",
      "description": "Minimum liability coverage of $100,000"
    }
  ],
  "state_specific": {
    "state": "FL",
    "compliant": true,
    "violations": []
  }
}
```

### Entity Extraction

```json
{
  "organizations": ["ABC Insurance"],
  "persons": ["John Smith"],
  "locations": ["Florida", "Miami"],
  "dates": ["January 1, 2024"],
  "monetary_values": ["$350,000", "$1,000"]
}
```

## Compliance Rules

### Coverage Rules
- Flood coverage required for flood zones
- Minimum liability coverage
- Property coverage ratio

### Disclosure Rules
- Cancellation notice terms
- Grace period specification
- Exclusion disclosure

### Regulatory Rules
- Agent licensing
- Rate filing
- Fair housing compliance

## State-Specific Requirements

| State | Special Requirements |
|-------|---------------------|
| CA | Earthquake disclosure, wildfire coverage |
| FL | Hurricane deductible, flood coverage |
| TX | Hail coverage |
| NY | Fraud warning required |

## Hardware Requirements

- **Minimum**: Raspberry Pi 4 (4GB RAM)
- **Recommended**: Raspberry Pi 5 or edge server

## Performance

- Entity extraction: <100ms per document
- Compliance check: <50ms per policy
- Model size: ~50MB (spaCy small model)