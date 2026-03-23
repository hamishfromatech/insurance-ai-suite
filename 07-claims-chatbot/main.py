"""
Claims Chatbot (On-Device)
Local conversational AI for claim status, FAQ, and intake assistance
"""

import os
import json
import argparse
import re
from datetime import datetime
from typing import Dict, List, Optional, Tuple
import pickle

import numpy as np

try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.naive_bayes import MultinomialNB
    from sklearn.pipeline import Pipeline
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False


class ClaimsChatbot:
    """On-device claims chatbot with intent classification and response generation."""

    # Intent definitions
    INTENTS = {
        'greeting': {
            'patterns': ['hello', 'hi', 'hey', 'good morning', 'good afternoon', 'good evening'],
            'responses': [
                "Hello! How can I assist you with your insurance needs today?",
                "Hi there! I'm here to help with your claims and policy questions.",
                "Welcome! What can I help you with today?"
            ]
        },
        'check_status': {
            'patterns': ['check status', 'claim status', 'my claim', 'status of claim', 'where is my claim'],
            'responses': [
                "I can help you check your claim status. Please provide your claim number.",
                "To check your claim status, I'll need your claim number. What is it?",
                "Let me look up your claim. What's your claim number?"
            ]
        },
        'file_claim': {
            'patterns': ['file claim', 'new claim', 'submit claim', 'report damage', 'make a claim', 'start claim'],
            'responses': [
                "I'll help you file a new claim. Let's start with some basic information. What type of claim is this? (auto, home, health)",
                "To file a claim, I'll need some information. What type of insurance claim are you filing?",
                "I can help you start a new claim. First, what type of claim would you like to file?"
            ]
        },
        'faq_coverage': {
            'patterns': ['what is covered', 'coverage', 'what does my policy cover', 'is covered', 'policy cover'],
            'responses': [
                "Your policy coverage depends on your specific plan. Could you tell me your policy number so I can check the details?",
                "I can help you understand your coverage. What's your policy number?",
                "Let me look up your coverage details. Please provide your policy number."
            ]
        },
        'faq_deductible': {
            'patterns': ['deductible', 'my deductible', 'how much deductible', 'what is my deductible'],
            'responses': [
                "Your deductible is the amount you pay before insurance covers the rest. Let me check your specific deductible. What's your policy number?",
                "I can tell you about your deductible. Please provide your policy number.",
                "Deductibles vary by policy. What's your policy number so I can look up yours?"
            ]
        },
        'faq_premium': {
            'patterns': ['premium', 'my premium', 'how much is my premium', 'payment', 'pay my bill'],
            'responses': [
                "I can help with premium questions. Your premium is the amount you pay for coverage. What's your policy number?",
                "For premium information, I'll need your policy number.",
                "Let me check your premium details. What's your policy number?"
            ]
        },
        'faq_exclusion': {
            'patterns': ['exclusion', 'not covered', 'what is not covered', 'excluded'],
            'responses': [
                "Common exclusions include flood damage, earthquake damage, and normal wear and tear. For your specific exclusions, please provide your policy number.",
                "Most policies exclude certain events. What's your policy number so I can check your specific exclusions?",
                "I can tell you about your policy exclusions. What's your policy number?"
            ]
        },
        'update_info': {
            'patterns': ['update', 'change address', 'change phone', 'update information', 'change my'],
            'responses': [
                "I can help you update your information. What would you like to change? (address, phone, email)",
                "For information updates, please tell me what you'd like to change.",
                "I'll help you update your details. What information needs to be changed?"
            ]
        },
        'agent_transfer': {
            'patterns': ['speak to agent', 'human agent', 'representative', 'talk to someone', 'agent'],
            'responses': [
                "I'll connect you with a human agent. Please hold while I transfer you.",
                "Let me transfer you to a representative. One moment please.",
                "I understand you'd like to speak with someone. I'm connecting you to an agent now."
            ]
        },
        'goodbye': {
            'patterns': ['bye', 'goodbye', 'thank you', 'thanks', 'that\'s all', 'that is all'],
            'responses': [
                "Thank you for contacting us! Have a great day!",
                "Goodbye! If you have more questions, feel free to ask anytime.",
                "Take care! Don't hesitate to reach out if you need anything else."
            ]
        },
        'help': {
            'patterns': ['help', 'what can you do', 'how can you help', 'options'],
            'responses': [
                "I can help you with: checking claim status, filing new claims, answering coverage questions, premium information, and policy updates. What would you like to do?",
                "Here's what I can do: check claim status, file claims, answer FAQ about coverage/deductibles/premiums, and help with account updates. How can I assist?",
                "I'm here to help with claims and policy questions. I can check status, start new claims, answer FAQs, and more. What do you need?"
            ]
        }
    }

    # Response templates for claim intake
    CLAIM_INTAKE_FLOW = [
        {'field': 'claim_type', 'question': 'What type of claim are you filing? (auto, home, health, life)'},
        {'field': 'date_of_loss', 'question': 'When did the incident occur? Please provide the date.'},
        {'field': 'description', 'question': 'Please describe what happened in detail.'},
        {'field': 'location', 'question': 'Where did the incident occur?'},
        {'field': 'estimated_damage', 'question': 'What is your estimated damage amount? (approximate is fine)'},
        {'field': 'contact_preference', 'question': 'How would you prefer to be contacted? (phone, email)'}
    ]

    def __init__(self, model_path: str = None, claims_db: str = None):
        """
        Initialize claims chatbot.

        Args:
            model_path: Path to saved intent classifier (optional)
            claims_db: Path to claims database JSON (optional)
        """
        self.intent_classifier = None
        self.vectorizer = None
        self.claims_db = {}
        self.conversation_state = {}

        # Initialize intent classifier
        self._init_classifier()

        if model_path:
            self.load_model(model_path)

        if claims_db:
            self.load_claims_db(claims_db)

    def _init_classifier(self):
        """Initialize intent classifier."""
        if not HAS_SKLEARN:
            print("Warning: scikit-learn not installed. Intent classification will be rule-based.")
            return

        # Create training data from intents
        texts = []
        labels = []

        for intent, data in self.INTENTS.items():
            for pattern in data['patterns']:
                texts.append(pattern)
                labels.append(intent)

        # Train classifier
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=1000)
        X = self.vectorizer.fit_transform(texts)

        self.intent_classifier = MultinomialNB()
        self.intent_classifier.fit(X, labels)

        print("✓ Intent classifier initialized")

    def classify_intent(self, text: str) -> Tuple[str, float]:
        """
        Classify user intent from text.

        Args:
            text: User message

        Returns:
            Tuple of (intent, confidence)
        """
        text_lower = text.lower().strip()

        # Try ML classifier first
        if self.intent_classifier and self.vectorizer:
            X = self.vectorizer.transform([text_lower])
            intent = self.intent_classifier.predict(X)[0]
            proba = self.intent_classifier.predict_proba(X)[0]
            confidence = max(proba)
            return intent, confidence

        # Fallback to rule-based
        best_intent = 'unknown'
        best_score = 0

        for intent, data in self.INTENTS.items():
            for pattern in data['patterns']:
                if pattern in text_lower:
                    score = len(pattern) / len(text_lower)
                    if score > best_score:
                        best_score = score
                        best_intent = intent

        return best_intent, best_score

    def get_response(self, text: str, session_id: str = None) -> Dict:
        """
        Get chatbot response for user message.

        Args:
            text: User message
            session_id: Session identifier (optional)

        Returns:
            Response dictionary
        """
        if not session_id:
            session_id = f"session_{datetime.now().strftime('%Y%m%d%H%M%S')}"

        # Initialize or get conversation state
        if session_id not in self.conversation_state:
            self.conversation_state[session_id] = {
                'step': 0,
                'data': {},
                'context': None,
                'intent_history': []
            }

        state = self.conversation_state[session_id]

        # Check if in claim intake flow
        if state['context'] == 'claim_intake':
            return self._handle_claim_intake(text, session_id)

        # Classify intent
        intent, confidence = self.classify_intent(text)
        state['intent_history'].append(intent)

        # Get response
        response = self._generate_response(intent, text, session_id, confidence)

        # Update state
        if intent == 'file_claim':
            state['context'] = 'claim_intake'
            state['step'] = 0

        return response

    def _generate_response(self, intent: str, text: str, session_id: str, confidence: float) -> Dict:
        """Generate response based on intent."""
        state = self.conversation_state[session_id]

        # Get intent data
        intent_data = self.INTENTS.get(intent, {})
        responses = intent_data.get('responses', ["I'm not sure I understand. Could you rephrase that?"])

        # Select response
        import random
        response_text = random.choice(responses)

        # Handle specific intents
        if intent == 'check_status':
            # Check for claim number in text
            claim_number = self._extract_claim_number(text)
            if claim_number:
                status = self._get_claim_status(claim_number)
                response_text = f"Your claim {claim_number} is currently {status}."
            else:
                state['context'] = 'awaiting_claim_number'

        elif intent == 'faq_coverage':
            # Check for policy number
            policy_number = self._extract_policy_number(text)
            if policy_number:
                coverage = self._get_policy_coverage(policy_number)
                response_text = f"Your policy {policy_number} covers: {coverage}"

        # Build response
        return {
            'session_id': session_id,
            'intent': intent,
            'confidence': round(confidence, 2),
            'response': response_text,
            'timestamp': datetime.now().isoformat(),
            'needs_input': intent in ['check_status', 'file_claim', 'update_info'],
            'suggested_actions': self._get_suggested_actions(intent)
        }

    def _handle_claim_intake(self, text: str, session_id: str) -> Dict:
        """Handle claim intake flow."""
        state = self.conversation_state[session_id]
        step = state['step']

        # Store answer
        if step > 0:
            field = self.CLAIM_INTAKE_FLOW[step - 1]['field']
            state['data'][field] = text

        # Check if done
        if step >= len(self.CLAIM_INTAKE_FLOW):
            # Generate claim number
            claim_number = f"CLM-{datetime.now().strftime('%Y%m%d%H%M%S')}"
            state['data']['claim_number'] = claim_number
            state['data']['status'] = 'submitted'
            state['data']['timestamp'] = datetime.now().isoformat()

            # Reset state
            state['context'] = None
            state['step'] = 0

            return {
                'session_id': session_id,
                'intent': 'claim_submitted',
                'confidence': 1.0,
                'response': f"Your claim has been submitted successfully! Your claim number is {claim_number}. You will receive a confirmation email shortly.",
                'timestamp': datetime.now().isoformat(),
                'claim_data': state['data'],
                'needs_input': False
            }

        # Ask next question
        question = self.CLAIM_INTAKE_FLOW[step]['question']
        state['step'] += 1

        return {
            'session_id': session_id,
            'intent': 'claim_intake',
            'confidence': 1.0,
            'response': question,
            'timestamp': datetime.now().isoformat(),
            'step': step + 1,
            'total_steps': len(self.CLAIM_INTAKE_FLOW),
            'needs_input': True
        }

    def _extract_claim_number(self, text: str) -> Optional[str]:
        """Extract claim number from text."""
        # Pattern: CLM-YYYYMMDD-NNNN or similar
        pattern = r'CLM[-\d]+'
        match = re.search(pattern, text.upper())
        if match:
            return match.group(0)
        return None

    def _extract_policy_number(self, text: str) -> Optional[str]:
        """Extract policy number from text."""
        # Pattern: POL-NNNNNN or similar
        pattern = r'POL[-\d]+'
        match = re.search(pattern, text.upper())
        if match:
            return match.group(0)
        return None

    def _get_claim_status(self, claim_number: str) -> str:
        """Get claim status from database."""
        if claim_number in self.claims_db:
            return self.claims_db[claim_number].get('status', 'unknown')

        # Simulated status
        import random
        statuses = ['in review', 'processing', 'approved', 'pending documentation', 'closed']
        return random.choice(statuses)

    def _get_policy_coverage(self, policy_number: str) -> str:
        """Get policy coverage summary."""
        return "dwelling ($350,000), personal property ($175,000), liability ($300,000), and medical payments ($5,000)"

    def _get_suggested_actions(self, intent: str) -> List[str]:
        """Get suggested actions for intent."""
        suggestions = {
            'check_status': ['Provide claim number', 'File new claim', 'Speak to agent'],
            'file_claim': ['Auto claim', 'Home claim', 'Health claim'],
            'faq_coverage': ['Check deductible', 'View exclusions', 'Update policy'],
            'faq_premium': ['Make payment', 'View payment history', 'Set up autopay'],
            'agent_transfer': ['Wait for agent', 'Leave message', 'Schedule callback']
        }
        return suggestions.get(intent, [])

    def load_claims_db(self, path: str):
        """Load claims database."""
        with open(path, 'r') as f:
            self.claims_db = json.load(f)
        print(f"✓ Loaded {len(self.claims_db)} claims")

    def save_model(self, path: str):
        """Save intent classifier model."""
        if self.vectorizer and self.intent_classifier:
            with open(path, 'wb') as f:
                pickle.dump({
                    'vectorizer': self.vectorizer,
                    'classifier': self.intent_classifier
                }, f)
            print(f"✓ Model saved to {path}")

    def load_model(self, path: str):
        """Load intent classifier model."""
        with open(path, 'rb') as f:
            data = pickle.load(f)
            self.vectorizer = data['vectorizer']
            self.intent_classifier = data['classifier']
        print(f"✓ Model loaded from {path}")

    def interactive_chat(self):
        """Start interactive chat session."""
        print("\n" + "="*50)
        print("CLAIMS CHATBOT - Interactive Mode")
        print("="*50)
        print("Type 'quit' to exit, 'reset' to start over")
        print("="*50 + "\n")

        session_id = f"session_{datetime.now().strftime('%Y%m%d%H%M%S')}"

        while True:
            try:
                user_input = input("You: ").strip()

                if not user_input:
                    continue

                if user_input.lower() == 'quit':
                    print("\nGoodbye! Thank you for using our service.")
                    break

                if user_input.lower() == 'reset':
                    if session_id in self.conversation_state:
                        del self.conversation_state[session_id]
                    session_id = f"session_{datetime.now().strftime('%Y%m%d%H%M%S')}"
                    print("\nSession reset. How can I help you?")
                    continue

                # Get response
                response = self.get_response(user_input, session_id)

                # Display response
                print(f"\nBot: {response['response']}")

                if response.get('suggested_actions'):
                    print(f"Suggested: {', '.join(response['suggested_actions'])}")

                print()

            except KeyboardInterrupt:
                print("\n\nGoodbye!")
                break


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Claims Chatbot (On-Device)"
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
        "--demo",
        action="store_true",
        help="Run demo with sample conversation"
    )
    parser.add_argument(
        "--model",
        help="Path to saved model"
    )
    parser.add_argument(
        "--claims-db",
        help="Path to claims database JSON"
    )

    args = parser.parse_args()

    chatbot = ClaimsChatbot(
        model_path=args.model,
        claims_db=args.claims_db
    )

    if args.interactive:
        chatbot.interactive_chat()
        return 0

    if args.demo:
        print("="*50)
        print("CLAIMS CHATBOT DEMO")
        print("="*50)

        test_messages = [
            "Hello!",
            "I want to check my claim status",
            "My claim number is CLM-20240315-1234",
            "What does my policy cover?",
            "I want to file a new claim",
            "auto",
            "March 20, 2024",
            "Someone hit my car in the parking lot",
            "123 Main Street parking lot",
            "About $2000",
            "email",
            "Thank you, goodbye!"
        ]

        session_id = "demo_session"

        for msg in test_messages:
            print(f"\nUser: {msg}")
            response = chatbot.get_response(msg, session_id)
            print(f"Bot: {response['response']}")

            if response.get('suggested_actions'):
                print(f"Suggested: {', '.join(response['suggested_actions'])}")

        return 0

    if args.ask:
        response = chatbot.get_response(args.ask)
        print(f"Intent: {response['intent']} (confidence: {response['confidence']})")
        print(f"Response: {response['response']}")
        return 0

    parser.print_help()
    return 0


if __name__ == "__main__":
    exit(main())
