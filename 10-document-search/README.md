# Multi-Document Search & Knowledge Base

Local semantic search system for policy documents, claims history, and knowledge base.

## Features

- Semantic search across document corpus
- Similar claim/policy lookup
- Knowledge base Q&A
- Document summarization
- Related document recommendation
- Works offline with local embeddings

## Installation

```bash
uv sync
```

### For Ollama embeddings (optional)

```bash
# Install Ollama
# macOS/Linux: curl -fsSL https://ollama.com/install.sh | sh
# Windows: Download from https://ollama.com

# Pull embedding model
ollama pull all-minilm
```

## Usage

### Run demo

```bash
uv run main.py --demo
```

### Add document

```bash
uv run main.py --add policy.txt --type policy
```

### Add documents from directory

```bash
uv run main.py --add-dir ./documents/ --type knowledge_base
```

### Search documents

```bash
uv run main.py --search "What does homeowner's insurance cover?"
```

### Search by type

```bash
uv run main.py --search "water damage" --type claim --n-results 10
```

### Show statistics

```bash
uv run main.py --stats
```

### Use Ollama for embeddings

```bash
uv run main.py --search "coverage question" --ollama
```

## Document Types

| Type | Description |
|------|-------------|
| `policy` | Insurance policy documents |
| `claim` | Claims history |
| `knowledge_base` | FAQ and knowledge articles |
| `correspondence` | Customer communications |
| `regulation` | Regulatory documents |
| `form` | Insurance forms |

## Input Format

### Add Document JSON

```json
{
  "id": "policy_001",
  "content": "Policy document text...",
  "type": "policy",
  "metadata": {
    "category": "homeowner",
    "policy_type": "standard"
  }
}
```

## Output Format

### Search Results

```json
{
  "query": "What does homeowner's insurance cover?",
  "results": [
    {
      "id": "kb_coverage_001",
      "content": "Homeowner's insurance typically covers...",
      "metadata": {"category": "faq", "topic": "coverage"},
      "similarity": 0.89
    }
  ],
  "count": 1,
  "timestamp": "2026-03-23T10:30:00"
}
```

## Embedding Models

| Model | Size | Speed | Quality |
|-------|------|-------|---------|
| all-MiniLM-L6-v2 | ~80MB | Fast | Good |
| all-mpnet-base-v2 | ~420MB | Medium | Better |
| Ollama all-minilm | ~50MB | Fast | Good |

## Hardware Requirements

- **Minimum**: Raspberry Pi 5 4GB
- **Recommended**: Raspberry Pi 5 8GB or mini PC
- **Optimal**: Edge server with 16GB RAM

## Performance

- Embedding generation: ~50ms per document
- Search: <100ms for 10K documents
- Memory usage: ~500MB (10K documents)

## Privacy Benefits

- 100% air-gapped knowledge base possible
- Sub-second semantic search
- Works offline with full document corpus
- Enterprise data never leaves premises