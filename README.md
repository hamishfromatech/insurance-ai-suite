# Insurance AI Suite

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Made by The A-Tech Corporation](https://img.shields.io/badge/Made%20by-The%20A--Tech%20Corporation-blue)](https://theatechcorporation.com)

**10 local AI/ML tools for insurance companies that run on edge devices.**

Maintained by [The A-Tech Corporation](https://theatechcorporation.com) · GitHub: [@hamishfromatech](https://github.com/hamishfromatech)

---

## Overview

Insurance AI Suite provides 10 production-ready AI/ML tools designed to run locally on edge devices (Raspberry Pi, NVIDIA Jetson, edge servers). Process insurance data on-premise with zero cloud dependency, ensuring data privacy and reducing operational costs.

## Features

- 🔒 **Privacy First** - All processing happens locally, no data leaves your premises
- ⚡ **Real-time Processing** - Sub-second inference on edge hardware
- 💰 **Zero API Costs** - No per-request charges or cloud fees
- 🔌 **Offline Operation** - Works without internet connectivity
- 📦 **Easy Deployment** - Each app is self-contained with `uv` package manager

## Apps

| # | Tool | Description | Latency | Model Size |
|---|------|-------------|---------|------------|
| 1 | [Document OCR](./01-document-ocr/) | Extract data from insurance forms and documents | <500ms | ~15MB |
| 2 | [Fraud Detection](./02-fraud-detection/) | Real-time fraud pattern detection | <50ms | ~2MB |
| 3 | [Damage Assessment](./03-damage-assessment/) | Assess vehicle/property damage from images | <200ms | ~10MB |
| 4 | [Telematics Analyzer](./04-telematics-analyzer/) | Process vehicle telematics for risk scoring | <100ms | ~1MB |
| 5 | [Policy Assistant](./05-policy-assistant/) | Local LLM for policy Q&A and underwriting | 10-30 tok/s | ~1.6GB |
| 6 | [Compliance Checker](./06-compliance-checker/) | Automated compliance and regulatory checking | <100ms | ~50MB |
| 7 | [Claims Chatbot](./07-claims-chatbot/) | On-device conversational AI for claims | <200ms | ~50MB |
| 8 | [Property Risk](./08-property-risk/) | Property risk assessment from images | <200ms | ~25MB |
| 9 | [Customer Retention](./09-customer-retention/) | Churn prediction and customer lifetime value | <50ms | ~5MB |
| 10 | [Document Search](./10-document-search/) | Semantic search across document corpus | <100ms | ~80MB |

## Quick Start

```bash
# Clone the repository
git clone https://github.com/hamishfromatech/insurance-ai-suite.git
cd insurance-ai-suite

# Navigate to an app
cd 01-document-ocr

# Install dependencies with uv
uv sync

# Run the demo
uv run main.py --demo
```

## Hardware Requirements

| Platform | Cost | Recommended For |
|----------|------|-----------------|
| Raspberry Pi 5 8GB | ~$80 | Document OCR, Chatbot, Compliance, Search |
| NVIDIA Jetson Orin Nano | ~$500 | Damage Assessment, Property Risk, Policy Assistant |
| Google Coral Edge TPU | ~$60 | INT8 model acceleration |
| Mini PC (Intel N100) | ~$200 | All workloads |

*Also works with any older computer or laptop!*

## Technology Stack

| Component | Technologies |
|-----------|--------------|
| OCR | PaddleOCR, OpenCV |
| ML Frameworks | scikit-learn, XGBoost, TensorFlow Lite |
| LLM Inference | llama.cpp, Ollama |
| Computer Vision | OpenCV, ONNX Runtime |
| NLP | spaCy, Sentence Transformers |
| Vector Search | ChromaDB |
| Deployment | uv, ONNX, GGUF |

## Model Optimization

All models are optimized for edge deployment:

- **INT8 Quantization** - 4x smaller models, 10x faster inference
- **GGUF Format (Q4_K_M)** - Optimal compression for LLMs
- **ONNX Export** - Cross-platform deployment
- **Edge TPU Compatible** - Hardware acceleration support

## Project Structure

```
insurance-ai-suite/
├── 01-document-ocr/          # Document OCR & Claims Intake
├── 02-fraud-detection/       # Fraud Detection System
├── 03-damage-assessment/    # Damage Assessment & Estimation
├── 04-telematics-analyzer/  # Telematics Risk Analyzer
├── 05-policy-assistant/     # Policy & Underwriting Assistant
├── 06-compliance-checker/   # Compliance & Regulatory Checker
├── 07-claims-chatbot/       # Claims Chatbot
├── 08-property-risk/        # Property Risk Assessment
├── 09-customer-retention/   # Customer Retention Analytics
├── 10-document-search/      # Multi-Document Search
├── README.md
├── research-insurance-edge-ai-tools.md
└── walkthrough.md
```

## Use Cases

### Document Processing
- Claims intake automation
- Policy document extraction
- Medical record processing
- ID verification

### Risk Assessment
- Fraud detection in claims
- Property risk evaluation
- Telematics-based scoring
- Customer churn prediction

### Customer Service
- Claims chatbot
- Policy Q&A assistant
- Document search
- Compliance checking

## Privacy & Compliance

- ✅ **HIPAA Compliant** - Health data stays on-premise
- ✅ **SOX Compliant** - Financial data never leaves your network
- ✅ **GDPR Friendly** - No data transfer to third parties
- ✅ **Audit Trail** - All processing is local and traceable

## Installation

### Prerequisites

- Python 3.10 or higher
- [uv](https://docs.astral.sh/uv/) package manager

### Install uv

```bash
# macOS/Linux
curl -LsSf https://astral.sh/uv/install.sh | sh

# Windows
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

### Install an App

```bash
cd insurance-ai-suite/01-document-ocr
uv sync
```

## Running Tests

Each app includes a demo mode:

```bash
uv run main.py --demo
```

## Contributing

We welcome contributions! Please see our contributing guidelines:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

```
MIT License

Copyright (c) 2026 The A-Tech Corporation

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Support

- 📧 Email: [hamish@atech.industries](mailto:hamish@atech.industries)
- 🌐 Website: [https://theatechcorporation.com](https://theatechcorporation.com)
- 🐛 Issues: [GitHub Issues](https://github.com/hamishfromatech/insurance-ai-suite/issues)

## Acknowledgments

Built with contributions from the open-source community. Special thanks to:

- [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR)
- [llama.cpp](https://github.com/ggml-org/llama.cpp)
- [Ollama](https://github.com/ollama/ollama)
- [ChromaDB](https://github.com/chroma-core/chroma)
- [Sentence Transformers](https://github.com/UKPLab/sentence-transformers)

---

**Made with ❤️ by [The A-Tech Corporation](https://theatechcorporation.com)**