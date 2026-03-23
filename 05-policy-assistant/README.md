# Policy & Underwriting Assistant

Local language model for policy review, underwriting guidance, and document analysis.

## Features

- Policy document Q&A
- Underwriting rule interpretation
- Risk factor extraction from applications
- Natural language policy comparison
- Compliance checking assistance
- Works offline with local LLM

## Installation

```bash
uv sync
```

### For Ollama (Recommended)

```bash
# Install Ollama
# macOS/Linux: curl -fsSL https://ollama.com/install.sh | sh
# Windows: Download from https://ollama.com

# Pull a model
ollama pull llama3.2:3b

# Start server
ollama serve
```

### For llama.cpp

```bash
# Download a GGUF model
# Example: Llama 3.2 3B (~2GB)
wget https://huggingface.co/models/llama-3.2-3b-q4_k_m.gguf

# Or use a smaller model
wget https://huggingface.co/models/phi-3-mini-q4_k_m.gguf
```

## Usage

### Interactive mode (recommended)

```bash
# Using Ollama
uv run main.py --ollama --interactive

# Using llama.cpp
uv run main.py --model ./llama-3.2-3b-q4_k_m.gguf --interactive
```

### Ask a question

```bash
uv run main.py --ollama --ask "Does this policy cover flood damage?" --context policy.txt
```

### Extract fields from document

```bash
uv run main.py --ollama --extract policy.txt
```

### Summarize policy

```bash
uv run main.py --ollama --summarize policy.txt
```

### Run demo

```bash
uv run main.py --ollama --demo
```

## Task Types

| Task | Description |
|------|-------------|
| `policy_qa` | Answer questions about policy documents |
| `underwriting` | Evaluate risk factors and provide recommendations |
| `extraction` | Extract structured information from documents |
| `comparison` | Compare insurance policies |
| `compliance` | Check regulatory compliance |

## Interactive Commands

| Command | Description |
|---------|-------------|
| `quit` | Exit the session |
| `clear` | Clear context |
| `context <text>` | Set context document |
| `task <type>` | Change task type |

## Model Options

| Model | Size | RAM Needed | Best Use |
|-------|------|------------|----------|
| Llama 3.2 3B | 1.6GB | 4GB | General Q&A |
| Phi-3 Mini | 1.8GB | 4GB | Reasoning tasks |
| Gemma 2 2B | 1.5GB | 4GB | Instruction following |

## Hardware Requirements

- **Minimum**: Raspberry Pi 5 4GB
- **Recommended**: Raspberry Pi 5 8GB or mini PC (16GB RAM)
- **Optimal**: Edge server with GPU

## Performance

- Inference: 10-30 tokens/sec on RPi 5
- Model loading: 5-10 seconds
- Memory usage: 2-4GB depending on model

## Privacy Benefits

- Zero data sent to third-party APIs
- Always available offline
- Custom fine-tuning on company policy data
- Regulatory compliance (data stays on-premise)