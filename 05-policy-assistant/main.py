'''
Policy & Underwriting Assistant
Local language model for policy review, underwriting guidance, and document analysis
'''

import os
import json
import argparse
from datetime import datetime
from typing import List, Dict, Optional
from pathlib import Path

# Try to import llama.cpp
try:
    from llama_cpp import Llama
    HAS_LLAMA = True
except ImportError:
    HAS_LLAMA = False
    print("Note: llama-cpp-python not installed. Install with: uv sync")
    print("Or use Ollama mode: --ollama")

# Try to import ollama
try:
    import ollama
    HAS_OLLAMA = True
except ImportError:
    HAS_OLLAMA = False


class PolicyAssistant:
    """Local LLM-powered policy and underwriting assistant."""

    # Default model configurations
    DEFAULT_MODEL = "llama3.2:3b"
    DEFAULT_CTX = 4096

    # System prompts for different tasks
    SYSTEM_PROMPTS = {
        'policy_qa': """You are an expert insurance policy analyst. Answer questions based on policy documents provided.
Be precise and cite specific sections when possible. If information is not in the documents, say so.
Focus on coverage, exclusions, limits, and conditions.""",

        'underwriting': """You are an experienced insurance underwriter assistant. Help evaluate risk factors and provide
underwriting recommendations. Consider applicant history, property details, and coverage requirements.
Provide clear risk assessments and pricing suggestions.""",

        'extraction': """You are a document analysis specialist. Extract structured information from insurance documents.
Return results in JSON format with clear field names. Be accurate and complete.""",

        'comparison': """You are a policy comparison expert. Compare insurance policies and highlight key differences
in coverage, exclusions, limits, and pricing. Present findings in a clear, structured format.""",

        'compliance': """You are a regulatory compliance specialist. Review insurance documents for compliance with
regulations. Identify potential issues and suggest corrections. Reference specific regulatory requirements."""
    }

    def __init__(self, model_path: str = None, use_ollama: bool = False,
                 ollama_host: str = "http://localhost:11434"):
        """
        Initialize policy assistant.

        Args:
            model_path: Path to GGUF model file (for llama.cpp)
            use_ollama: Whether to use Ollama instead of llama.cpp
            ollama_host: Ollama server host
        """
        self.use_ollama = use_ollama
        self.ollama_host = ollama_host
        self.llm = None
        self.model_name = None

        if use_ollama:
            self._init_ollama()
        elif model_path:
            self._init_llama(model_path)
        else:
            print("No model specified. Use --model or --ollama")

    def _init_ollama(self):
        """Initialize Ollama client."""
        if not HAS_OLLAMA:
            raise ImportError("Ollama not installed. Install with: uv pip install ollama")

        self.client = ollama.Client(host=self.ollama_host)

        # Check if model is available
        try:
            models = self.client.list()
            model_names = [m['name'] for m in models.get('models', [])]

            if not model_names:
                print("No models available. Pull a model with: ollama pull llama3.2:3b")
            else:
                print(f"Available models: {', '.join(model_names)}")
                # Use first available model or default
                for name in model_names:
                    if 'llama' in name.lower() or 'phi' in name.lower():
                        self.model_name = name
                        break
                if not self.model_name:
                    self.model_name = model_names[0]
                print(f"Using model: {self.model_name}")

        except Exception as e:
            print(f"Warning: Could not connect to Ollama: {e}")
            print("Make sure Ollama is running: ollama serve")

    def _init_llama(self, model_path: str):
        """Initialize llama.cpp model."""
        if not HAS_LLAMA:
            raise ImportError("llama-cpp-python not installed. Install with: uv sync")

        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model not found: {model_path}")

        self.llm = Llama(
            model_path=model_path,
            n_ctx=self.DEFAULT_CTX,
            n_threads=8,
            verbose=False
        )
        print(f"✓ Model loaded: {model_path}")

    def ask(self, question: str, context: str = None, task: str = 'policy_qa') -> Dict:
        """
        Ask a question about policy documents.

        Args:
            question: The question to ask
            context: Optional context/document text
            task: Task type (policy_qa, underwriting, extraction, comparison, compliance)

        Returns:
            Response dictionary
        """
        system_prompt = self.SYSTEM_PROMPTS.get(task, self.SYSTEM_PROMPTS['policy_qa'])

        # Build messages
        messages = [{"role": "system", "content": system_prompt}]

        if context:
            messages.append({
                "role": "user",
                "content": f"Context:\n{context}\n\nQuestion: {question}"
            })
        else:
            messages.append({"role": "user", "content": question})

        # Get response
        if self.use_ollama:
            response = self._ollama_chat(messages)
        else:
            response = self._llama_chat(messages)

        return {
            "question": question,
            "answer": response,
            "task": task,
            "timestamp": datetime.now().isoformat(),
            "model": self.model_name if self.use_ollama else "llama.cpp"
        }

    def _ollama_chat(self, messages: List[Dict]) -> str:
        """Chat with Ollama."""
        try:
            response = self.client.chat(
                model=self.model_name or self.DEFAULT_MODEL,
                messages=messages
            )
            return response['message']['content']
        except Exception as e:
            return f"Error: {str(e)}"

    def _llama_chat(self, messages: List[Dict]) -> str:
        """Chat with llama.cpp."""
        if not self.llm:
            return "Error: No model loaded"

        try:
            response = self.llm.create_chat_completion(messages=messages)
            return response['choices'][0]['message']['content']
        except Exception as e:
            return f"Error: {str(e)}"

    def extract_fields(self, document: str) -> Dict:
        """
        Extract structured fields from a document.

        Args:
            document: Document text

        Returns:
            Extracted fields dictionary
        """
        prompt = f"""Extract the following fields from this insurance document. Return as JSON.

Fields to extract:
- policy_number
- insured_name
- policy_type
- coverage_amount
- premium
- deductible
- effective_date
- expiration_date
- exclusions (list)
- conditions (list)

Document:
{document}

Return only valid JSON:"""

        response = self.ask(prompt, task='extraction')

        # Parse JSON from response
        try:
            # Find JSON in response
            answer = response['answer']
            json_start = answer.find('{')
            json_end = answer.rfind('}') + 1
            if json_start >= 0 and json_end > json_start:
                return json.loads(answer[json_start:json_end])
        except:
            pass

        return {"raw_extraction": response['answer']}

    def compare_policies(self, policy1: str, policy2: str) -> Dict:
        """
        Compare two insurance policies.

        Args:
            policy1: First policy text
            policy2: Second policy text

        Returns:
            Comparison results
        """
        prompt = f"""Compare these two insurance policies and highlight key differences.

Policy 1:
{policy1[:2000]}

Policy 2:
{policy2[:2000]}

Compare:
1. Coverage differences
2. Exclusion differences
3. Premium differences
4. Deductible differences
5. Limit differences

Provide a structured comparison:"""

        response = self.ask(prompt, task='comparison')

        return {
            "comparison": response['answer'],
            "timestamp": datetime.now().isoformat()
        }

    def assess_risk(self, application: Dict) -> Dict:
        """
        Assess risk for an insurance application.

        Args:
            application: Application details dictionary

        Returns:
            Risk assessment
        """
        app_text = json.dumps(application, indent=2)

        prompt = f"""Analyze this insurance application and provide a risk assessment.

Application:
{app_text}

Provide:
1. Risk score (1-10)
2. Key risk factors
3. Recommended coverage modifications
4. Pricing suggestions
5. Additional information needed

Format your response clearly:"""

        response = self.ask(prompt, task='underwriting')

        return {
            "application_id": application.get('application_id', 'unknown'),
            "assessment": response['answer'],
            "timestamp": datetime.now().isoformat()
        }

    def check_compliance(self, document: str, regulations: List[str] = None) -> Dict:
        """
        Check document for regulatory compliance.

        Args:
            document: Document text
            regulations: List of regulations to check against

        Returns:
            Compliance check results
        """
        reg_text = "\n".join(regulations) if regulations else "Standard insurance regulations"

        prompt = f"""Review this insurance document for regulatory compliance.

Document:
{document[:3000]}

Regulations to check:
{reg_text}

Identify:
1. Compliance issues
2. Missing required disclosures
3. Regulatory violations
4. Recommended corrections

Provide a detailed compliance report:"""

        response = self.ask(prompt, task='compliance')

        return {
            "compliance_report": response['answer'],
            "timestamp": datetime.now().isoformat()
        }

    def summarize_policy(self, policy: str) -> Dict:
        """
        Generate a policy summary.

        Args:
            policy: Policy document text

        Returns:
            Summary dictionary
        """
        prompt = f"""Summarize this insurance policy in clear, simple terms.

Policy:
{policy[:4000]}

Include:
1. What is covered
2. What is excluded
3. Key limits and deductibles
4. Important conditions
5. Premium amount

Write for a non-technical audience:"""

        response = self.ask(prompt, task='policy_qa')

        return {
            "summary": response['answer'],
            "timestamp": datetime.now().isoformat()
        }

    def interactive_chat(self):
        """Start an interactive chat session."""
        print("\n" + "="*50)
        print("POLICY ASSISTANT - Interactive Mode")
        print("="*50)
        print("Commands: 'quit', 'clear', 'context <text>', 'task <type>'")
        print("Task types: policy_qa, underwriting, extraction, comparison, compliance")
        print("="*50 + "\n")

        context = None
        task = 'policy_qa'

        while True:
            try:
                user_input = input("You: ").strip()

                if not user_input:
                    continue

                if user_input.lower() == 'quit':
                    print("Goodbye!")
                    break

                if user_input.lower() == 'clear':
                    context = None
                    print("Context cleared.")
                    continue

                if user_input.lower().startswith('context '):
                    context = user_input[8:]
                    print(f"Context set ({len(context)} chars).")
                    continue

                if user_input.lower().startswith('task '):
                    new_task = user_input[5:].strip()
                    if new_task in self.SYSTEM_PROMPTS:
                        task = new_task
                        print(f"Task set to: {task}")
                    else:
                        print(f"Unknown task. Available: {', '.join(self.SYSTEM_PROMPTS.keys())}")
                    continue

                # Get response
                response = self.ask(user_input, context=context, task=task)
                print(f"\nAssistant: {response['answer']}\n")

            except KeyboardInterrupt:
                print("\nGoodbye!")
                break
            except Exception as e:
                print(f"Error: {e}")


def load_sample_policy() -> str:
    """Load a sample policy for demonstration."""
    return """
INSURANCE POLICY DOCUMENT

Policy Number: POL-2024-123456
Policy Type: Homeowner's Insurance

INSURED: John Smith
PROPERTY: 123 Main Street, Anytown, USA 12345

COVERAGE:
- Dwelling Coverage: $350,000
- Personal Property: $175,000
- Liability: $300,000
- Medical Payments: $5,000

DEDUCTIBLE: $1,000

PREMIUM: $1,200 annually

EXCLUSIONS:
1. Flood damage (separate policy required)
2. Earthquake damage
3. Normal wear and tear
4. Intentional damage
5. Business activities
6. Mold (limited coverage)

CONDITIONS:
- Premium must be paid within 30 days
- Claims must be reported within 60 days
- Property must be maintained
- Security requirements for claims

EFFECTIVE DATE: January 1, 2024
EXPIRATION DATE: December 31, 2024
"""


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Policy & Underwriting Assistant"
    )
    parser.add_argument(
        "--model",
        help="Path to GGUF model file (for llama.cpp)"
    )
    parser.add_argument(
        "--ollama",
        action="store_true",
        help="Use Ollama instead of llama.cpp"
    )
    parser.add_argument(
        "--ollama-host",
        default="http://localhost:11434",
        help="Ollama server host"
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Start interactive chat mode"
    )
    parser.add_argument(
        "--ask",
        help="Ask a single question"
    )
    parser.add_argument(
        "--context",
        help="Context document for question"
    )
    parser.add_argument(
        "--task",
        choices=['policy_qa', 'underwriting', 'extraction', 'comparison', 'compliance'],
        default='policy_qa',
        help="Task type"
    )
    parser.add_argument(
        "--extract",
        help="Extract fields from document file"
    )
    parser.add_argument(
        "--summarize",
        help="Summarize policy document file"
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run demo with sample policy"
    )

    args = parser.parse_args()

    # Initialize assistant
    assistant = PolicyAssistant(
        model_path=args.model,
        use_ollama=args.ollama,
        ollama_host=args.ollama_host
    )

    if args.interactive:
        assistant.interactive_chat()
        return 0

    if args.demo:
        print("="*50)
        print("POLICY ASSISTANT DEMO")
        print("="*50)

        # Load sample policy
        policy = load_sample_policy()
        print("\nSample Policy loaded.")
        print(policy[:500] + "...\n")

        # Ask questions
        questions = [
            "What is the dwelling coverage amount?",
            "Is flood damage covered?",
            "What is the deductible?",
            "When does the policy expire?"
        ]

        for question in questions:
            print(f"\nQ: {question}")
            response = assistant.ask(question, context=policy, task='policy_qa')
            print(f"A: {response['answer']}")

        return 0

    if args.ask:
        context = None
        if args.context:
            with open(args.context, 'r') as f:
                context = f.read()

        response = assistant.ask(args.ask, context=context, task=args.task)
        print(response['answer'])
        return 0

    if args.extract:
        with open(args.extract, 'r') as f:
            document = f.read()

        fields = assistant.extract_fields(document)
        print(json.dumps(fields, indent=2))
        return 0

    if args.summarize:
        with open(args.summarize, 'r') as f:
            policy = f.read()

        summary = assistant.summarize_policy(policy)
        print(summary['summary'])
        return 0

    parser.print_help()
    return 0


if __name__ == "__main__":
    exit(main())
