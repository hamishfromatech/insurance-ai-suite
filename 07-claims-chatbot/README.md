# Claims Chatbot (On-Device)

Local conversational AI for claim status, FAQ, and intake assistance.

## Features

- Natural language FAQ responses
- Claim status lookup and updates
- First notice of loss (FNOL) intake
- Multi-turn conversations
- Intent classification
- Works offline - no cloud API calls

## Installation

```bash
uv sync
```

## Usage

### Interactive mode

```bash
uv run main.py --interactive
```

### Ask a single question

```bash
uv run main.py --ask "What is my claim status?"
```

### Run demo

```bash
uv run main.py --demo
```

### With claims database

```bash
uv run main.py --interactive --claims-db claims.json
```

## Supported Intents

| Intent | Description |
|--------|-------------|
| `greeting` | Hello, hi, good morning |
| `check_status` | Check claim status |
| `file_claim` | File new claim |
| `faq_coverage` | What is covered |
| `faq_deductible` | Deductible questions |
| `faq_premium` | Premium questions |
| `faq_exclusion` | What is not covered |
| `update_info` | Update information |
| `agent_transfer` | Speak to agent |
| `goodbye` | End conversation |

## Example Conversation

```
User: Hello!
Bot: Hello! How can I assist you with your insurance needs today?

User: I want to check my claim status
Bot: I can help you check your claim status. Please provide your claim number.

User: CLM-20240315-1234
Bot: Your claim CLM-20240315-1234 is currently in review.

User: I want to file a new claim
Bot: I'll help you file a new claim. What type of claim is this? (auto, home, health)

User: auto
Bot: When did the incident occur? Please provide the date.
```

## Claim Intake Flow

1. Claim type (auto, home, health, life)
2. Date of loss
3. Description
4. Location
5. Estimated damage
6. Contact preference

## Output Format

```json
{
  "session_id": "session_20260323103000",
  "intent": "check_status",
  "confidence": 0.95,
  "response": "I can help you check your claim status. Please provide your claim number.",
  "timestamp": "2026-03-23T10:30:00",
  "needs_input": true,
  "suggested_actions": ["Provide claim number", "File new claim"]
}
```

## Hardware Requirements

- **Minimum**: Raspberry Pi 4 (4GB RAM)
- **Recommended**: Raspberry Pi 5 or mobile device
- **Model size**: ~50MB (DistilBERT quantized INT8)

## Performance

- Intent classification: <100ms
- Response generation: <50ms
- Memory usage: ~200MB

## Privacy Benefits

- Customer data never leaves the device
- Works offline for field agents
- Fast response times (<200ms)
- Customizable to company voice