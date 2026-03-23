"""
Compliance & Regulatory Checker
Automated compliance checking and regulatory monitoring system
"""

import os
import json
import argparse
import re
from datetime import datetime
from typing import List, Dict, Optional, Tuple
from pathlib import Path

import numpy as np

try:
    import spacy
    HAS_SPACY = True
except ImportError:
    HAS_SPACY = False
    print("Note: spaCy not installed. Install with: uv sync")
    print("Then download model: python -m spacy download en_core_web_sm")

try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.naive_bayes import MultinomialNB
    from sklearn.pipeline import Pipeline
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False


class ComplianceChecker:
    """Automated compliance checking system."""

    # Common compliance rules
    COMPLIANCE_RULES = {
        'coverage': {
            'flood_coverage_required': {
                'description': 'Flood coverage required for properties in flood zones',
                'check': lambda p: p.get('location') in ['flood_zone_a', 'flood_zone_v', 'coastal'],
                'severity': 'high'
            },
            'min_liability': {
                'description': 'Minimum liability coverage of $100,000',
                'check': lambda p: p.get('liability_limit', 0) >= 100000,
                'severity': 'medium'
            },
            'property_coverage_ratio': {
                'description': 'Personal property coverage should be 50-70% of dwelling',
                'check': lambda p: 0.5 <= p.get('personal_property_ratio', 0) <= 0.7,
                'severity': 'low'
            }
        },
        'disclosures': {
            'cancelation_notice': {
                'description': 'Policy must include cancellation notice terms',
                'check': lambda d: 'cancel' in d.lower() and 'notice' in d.lower(),
                'severity': 'high'
            },
            'grace_period': {
                'description': 'Policy must specify grace period for premium payment',
                'check': lambda d: 'grace period' in d.lower() or 'grace_period' in d.lower(),
                'severity': 'medium'
            },
            'exclusion_disclosure': {
                'description': 'All exclusions must be clearly disclosed',
                'check': lambda d: 'exclusion' in d.lower() or 'not covered' in d.lower(),
                'severity': 'high'
            }
        },
        'regulatory': {
            'state_license': {
                'description': 'Agent must be licensed in the state',
                'check': lambda p: p.get('agent_licensed', False),
                'severity': 'critical'
            },
            'rate_filing': {
                'description': 'Rates must be filed with state insurance department',
                'check': lambda p: p.get('rate_filed', False),
                'severity': 'high'
            },
            'fair_housing': {
                'description': 'Policy must comply with fair housing laws',
                'check': lambda p: not any(term in str(p).lower() for term in ['discriminat', 'exclude based on']),
                'severity': 'critical'
            }
        }
    }

    # State-specific requirements (example)
    STATE_REQUIREMENTS = {
        'CA': {
            'earthquake_disclosure': True,
            'wildfire_coverage': True,
            'min_liability': 15000
        },
        'FL': {
            'hurricane_deductible_disclosure': True,
            'flood_coverage_required': True,
            'windstorm_coverage': True
        },
        'TX': {
            'hail_coverage': True,
            'min_liability': 30000
        },
        'NY': {
            'min_liability': 25000,
            'fraud_warning_required': True
        }
    }

    def __init__(self, model_path: str = None):
        """
        Initialize compliance checker.

        Args:
            model_path: Path to saved model (optional)
        """
        self.nlp = None
        self.classifier = None

        self._init_nlp()

        if model_path:
            self.load_model(model_path)

    def _init_nlp(self):
        """Initialize NLP components."""
        if HAS_SPACY:
            try:
                self.nlp = spacy.load("en_core_web_sm")
                print("✓ spaCy model loaded")
            except OSError:
                print("Note: spaCy model not found. Download with:")
                print("  python -m spacy download en_core_web_sm")

    def check_policy(self, policy: Dict, document: str = None) -> Dict:
        """
        Check policy for compliance issues.

        Args:
            policy: Policy data dictionary
            document: Policy document text (optional)

        Returns:
            Compliance check results
        """
        results = {
            'policy_id': policy.get('policy_id', 'unknown'),
            'timestamp': datetime.now().isoformat(),
            'compliant': True,
            'violations': [],
            'warnings': [],
            'passed_checks': [],
            'state_specific': {}
        }

        # Check coverage rules
        for rule_name, rule in self.COMPLIANCE_RULES['coverage'].items():
            try:
                if rule['check'](policy):
                    results['passed_checks'].append({
                        'category': 'coverage',
                        'rule': rule_name,
                        'description': rule['description']
                    })
                else:
                    results['violations'].append({
                        'category': 'coverage',
                        'rule': rule_name,
                        'description': rule['description'],
                        'severity': rule['severity']
                    })
                    if rule['severity'] in ['critical', 'high']:
                        results['compliant'] = False
            except Exception as e:
                results['warnings'].append({
                    'category': 'coverage',
                    'rule': rule_name,
                    'message': f"Could not check rule: {str(e)}"
                })

        # Check disclosure rules (if document provided)
        if document:
            for rule_name, rule in self.COMPLIANCE_RULES['disclosures'].items():
                try:
                    if rule['check'](document):
                        results['passed_checks'].append({
                            'category': 'disclosures',
                            'rule': rule_name,
                            'description': rule['description']
                        })
                    else:
                        results['violations'].append({
                            'category': 'disclosures',
                            'rule': rule_name,
                            'description': rule['description'],
                            'severity': rule['severity']
                        })
                        if rule['severity'] in ['critical', 'high']:
                            results['compliant'] = False
                except Exception as e:
                    results['warnings'].append({
                        'category': 'disclosures',
                        'rule': rule_name,
                        'message': f"Could not check rule: {str(e)}"
                    })

        # Check regulatory rules
        for rule_name, rule in self.COMPLIANCE_RULES['regulatory'].items():
            try:
                if rule['check'](policy):
                    results['passed_checks'].append({
                        'category': 'regulatory',
                        'rule': rule_name,
                        'description': rule['description']
                    })
                else:
                    results['violations'].append({
                        'category': 'regulatory',
                        'rule': rule_name,
                        'description': rule['description'],
                        'severity': rule['severity']
                    })
                    if rule['severity'] in ['critical', 'high']:
                        results['compliant'] = False
            except Exception as e:
                results['warnings'].append({
                    'category': 'regulatory',
                    'rule': rule_name,
                    'message': f"Could not check rule: {str(e)}"
                })

        # Check state-specific requirements
        state = policy.get('state', '').upper()
        if state in self.STATE_REQUIREMENTS:
            results['state_specific'] = self._check_state_requirements(policy, state)

        return results

    def _check_state_requirements(self, policy: Dict, state: str) -> Dict:
        """Check state-specific requirements."""
        requirements = self.STATE_REQUIREMENTS[state]
        state_results = {
            'state': state,
            'compliant': True,
            'violations': [],
            'passed': []
        }

        for req_name, req_value in requirements.items():
            if req_name == 'min_liability':
                if policy.get('liability_limit', 0) >= req_value:
                    state_results['passed'].append(req_name)
                else:
                    state_results['violations'].append({
                        'requirement': req_name,
                        'expected': f">= ${req_value:,}",
                        'actual': f"${policy.get('liability_limit', 0):,}"
                    })
                    state_results['compliant'] = False

            elif req_name.endswith('_required') or req_name.endswith('_disclosure'):
                if policy.get(req_name, False) or policy.get(req_name.replace('_required', ''), False):
                    state_results['passed'].append(req_name)
                else:
                    state_results['violations'].append({
                        'requirement': req_name,
                        'expected': 'Required',
                        'actual': 'Not provided'
                    })
                    state_results['compliant'] = False

            elif req_value is True:
                if policy.get(req_name, False):
                    state_results['passed'].append(req_name)
                else:
                    state_results['violations'].append({
                        'requirement': req_name,
                        'expected': 'True',
                        'actual': 'False'
                    })
                    state_results['compliant'] = False

        return state_results

    def extract_entities(self, document: str) -> Dict:
        """
        Extract named entities from document.

        Args:
            document: Document text

        Returns:
            Extracted entities
        """
        if not self.nlp:
            return {'error': 'spaCy not initialized'}

        doc = self.nlp(document)

        entities = {
            'organizations': [],
            'persons': [],
            'locations': [],
            'dates': [],
            'monetary_values': [],
            'laws': [],
            'products': []
        }

        for ent in doc.ents:
            if ent.label_ == 'ORG':
                entities['organizations'].append(ent.text)
            elif ent.label_ == 'PERSON':
                entities['persons'].append(ent.text)
            elif ent.label_ in ['GPE', 'LOC']:
                entities['locations'].append(ent.text)
            elif ent.label_ == 'DATE':
                entities['dates'].append(ent.text)
            elif ent.label_ == 'MONEY':
                entities['monetary_values'].append(ent.text)
            elif ent.label_ == 'LAW':
                entities['laws'].append(ent.text)
            elif ent.label_ == 'PRODUCT':
                entities['products'].append(ent.text)

        # Remove duplicates
        for key in entities:
            entities[key] = list(set(entities[key]))

        return entities

    def classify_document(self, document: str) -> Dict:
        """
        Classify document type.

        Args:
            document: Document text

        Returns:
            Classification results
        """
        # Rule-based classification
        doc_lower = document.lower()

        classifications = {
            'policy_document': 0.0,
            'claim_form': 0.0,
            'medical_record': 0.0,
            'invoice': 0.0,
            'correspondence': 0.0,
            'regulatory_filing': 0.0
        }

        # Policy document indicators
        policy_keywords = ['policy', 'coverage', 'premium', 'deductible', 'insured', 'exclusion']
        classifications['policy_document'] = sum(1 for kw in policy_keywords if kw in doc_lower) / len(policy_keywords)

        # Claim form indicators
        claim_keywords = ['claim', 'loss', 'damage', 'accident', 'date of loss', 'claimant']
        classifications['claim_form'] = sum(1 for kw in claim_keywords if kw in doc_lower) / len(claim_keywords)

        # Medical record indicators
        medical_keywords = ['patient', 'diagnosis', 'treatment', 'medical', 'physician', 'hospital']
        classifications['medical_record'] = sum(1 for kw in medical_keywords if kw in doc_lower) / len(medical_keywords)

        # Invoice indicators
        invoice_keywords = ['invoice', 'amount due', 'total', 'payment', 'bill']
        classifications['invoice'] = sum(1 for kw in invoice_keywords if kw in doc_lower) / len(invoice_keywords)

        # Correspondence indicators
        corr_keywords = ['dear', 'sincerely', 'regards', 'letter', 'notice']
        classifications['correspondence'] = sum(1 for kw in corr_keywords if kw in doc_lower) / len(corr_keywords)

        # Regulatory filing indicators
        reg_keywords = ['filing', 'department of insurance', 'regulatory', 'compliance', 'state']
        classifications['regulatory_filing'] = sum(1 for kw in reg_keywords if kw in doc_lower) / len(reg_keywords)

        # Get best classification
        best_type = max(classifications, key=classifications.get)

        return {
            'document_type': best_type,
            'confidence': classifications[best_type],
            'all_scores': classifications
        }

    def find_missing_disclosures(self, document: str) -> List[Dict]:
        """
        Find potentially missing disclosures.

        Args:
            document: Document text

        Returns:
            List of missing disclosures
        """
        required_disclosures = [
            ('cancellation_rights', ['cancel', 'cancellation', 'right to cancel']),
            ('grace_period', ['grace period', 'grace_period', 'payment period']),
            ('exclusions', ['exclusion', 'not covered', 'does not cover']),
            ('limitations', ['limit', 'limitation', 'maximum']),
            ('deductible', ['deductible', 'deductibles']),
            ('premium', ['premium', 'premiums', 'payment']),
            ('claims_process', ['claim', 'claims process', 'how to file']),
            ('appeals_process', ['appeal', 'dispute', 'grievance']),
            ('privacy_policy', ['privacy', 'personal information', 'data collection']),
            ('contact_information', ['contact', 'phone', 'email', 'address'])
        ]

        missing = []
        doc_lower = document.lower()

        for disclosure_name, keywords in required_disclosures:
            found = any(kw in doc_lower for kw in keywords)
            if not found:
                missing.append({
                    'disclosure': disclosure_name,
                    'keywords_to_check': keywords,
                    'recommendation': f"Consider adding {disclosure_name.replace('_', ' ')} disclosure"
                })

        return missing

    def generate_compliance_report(self, policy: Dict, document: str = None) -> Dict:
        """
        Generate comprehensive compliance report.

        Args:
            policy: Policy data
            document: Document text (optional)

        Returns:
            Comprehensive compliance report
        """
        report = {
            'report_id': f"COMP-{datetime.now().strftime('%Y%m%d%H%M%S')}",
            'timestamp': datetime.now().isoformat(),
            'policy_id': policy.get('policy_id', 'unknown'),
            'summary': {},
            'details': {}
        }

        # Check policy compliance
        compliance_result = self.check_policy(policy, document)
        report['details']['compliance_check'] = compliance_result

        # Extract entities if document provided
        if document and self.nlp:
            entities = self.extract_entities(document)
            report['details']['entities'] = entities

            # Classify document
            classification = self.classify_document(document)
            report['details']['classification'] = classification

            # Find missing disclosures
            missing = self.find_missing_disclosures(document)
            report['details']['missing_disclosures'] = missing

        # Generate summary
        report['summary'] = {
            'compliant': compliance_result['compliant'],
            'total_violations': len(compliance_result['violations']),
            'critical_violations': sum(1 for v in compliance_result['violations'] if v['severity'] == 'critical'),
            'high_violations': sum(1 for v in compliance_result['violations'] if v['severity'] == 'high'),
            'total_warnings': len(compliance_result['warnings']),
            'passed_checks': len(compliance_result['passed_checks'])
        }

        return report

    def train_classifier(self, documents: List[str], labels: List[str]):
        """
        Train document classifier.

        Args:
            documents: Training documents
            labels: Document type labels
        """
        if not HAS_SKLEARN:
            raise ImportError("scikit-learn not installed")

        self.classifier = Pipeline([
            ('tfidf', TfidfVectorizer(max_features=5000)),
            ('clf', MultinomialNB())
        ])

        self.classifier.fit(documents, labels)
        print(f"✓ Classifier trained on {len(documents)} documents")

    def save_model(self, path: str):
        """Save model to disk."""
        import pickle

        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else '.', exist_ok=True)

        with open(path, 'wb') as f:
            pickle.dump({
                'classifier': self.classifier,
                'rules': self.COMPLIANCE_RULES,
                'state_requirements': self.STATE_REQUIREMENTS
            }, f)

        print(f"✓ Model saved to {path}")

    def load_model(self, path: str):
        """Load model from disk."""
        import pickle

        with open(path, 'rb') as f:
            data = pickle.load(f)
            self.classifier = data.get('classifier')
            self.COMPLIANCE_RULES = data.get('rules', self.COMPLIANCE_RULES)
            self.STATE_REQUIREMENTS = data.get('state_requirements', self.STATE_REQUIREMENTS)

        print(f"✓ Model loaded from {path}")


def create_sample_policy() -> Dict:
    """Create a sample policy for testing."""
    return {
        'policy_id': 'POL-2024-123456',
        'policy_type': 'homeowner',
        'insured_name': 'John Smith',
        'location': 'coastal',
        'state': 'FL',
        'liability_limit': 300000,
        'dwelling_coverage': 350000,
        'personal_property_ratio': 0.6,
        'agent_licensed': True,
        'rate_filed': True,
        'flood_coverage_required': True,
        'hurricane_deductible_disclosure': True,
        'windstorm_coverage': True
    }


def create_sample_document() -> str:
    """Create a sample policy document for testing."""
    return """
HOMEOWNER'S INSURANCE POLICY

Policy Number: POL-2024-123456

INSURING AGREEMENT
We will provide the insurance described in this policy in return for the premium and compliance with all applicable conditions.

COVERAGE
Dwelling Coverage: $350,000
Personal Property: $175,000
Liability: $300,000

DEDUCTIBLE
This policy has a deductible of $1,000 for each claim.

EXCLUSIONS
This policy does not cover:
1. Flood damage
2. Earthquake damage
3. Normal wear and tear
4. Intentional damage

CANCELLATION NOTICE
This policy may be cancelled by either party with 30 days written notice.

GRACE PERIOD
A grace period of 10 days is provided for premium payment.

CLAIMS PROCESS
To file a claim, contact our claims department within 60 days of the loss.

PRIVACY POLICY
We collect and use personal information only for policy administration and claims processing.

CONTACT INFORMATION
Phone: 1-800-555-1234
Email: support@insurance.com
Address: 123 Insurance Way, Anytown, USA

Effective Date: January 1, 2024
Expiration Date: December 31, 2024
"""


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Compliance & Regulatory Checker"
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run demo with sample policy"
    )
    parser.add_argument(
        "--check",
        help="Check policy from JSON file"
    )
    parser.add_argument(
        "--document",
        help="Policy document text file"
    )
    parser.add_argument(
        "--extract",
        action="store_true",
        help="Extract entities from document"
    )
    parser.add_argument(
        "--classify",
        action="store_true",
        help="Classify document type"
    )
    parser.add_argument(
        "--report",
        action="store_true",
        help="Generate full compliance report"
    )

    args = parser.parse_args()

    checker = ComplianceChecker()

    if args.demo:
        print("="*50)
        print("COMPLIANCE CHECKER DEMO")
        print("="*50)

        # Create sample data
        policy = create_sample_policy()
        document = create_sample_document()

        print("\nSample Policy:")
        print(json.dumps(policy, indent=2))

        # Check compliance
        print("\n" + "="*50)
        print("COMPLIANCE CHECK")
        print("="*50)
        result = checker.check_policy(policy, document)
        print(json.dumps(result, indent=2))

        # Extract entities
        if checker.nlp:
            print("\n" + "="*50)
            print("ENTITY EXTRACTION")
            print("="*50)
            entities = checker.extract_entities(document)
            print(json.dumps(entities, indent=2))

        # Classify document
        print("\n" + "="*50)
        print("DOCUMENT CLASSIFICATION")
        print("="*50)
        classification = checker.classify_document(document)
        print(json.dumps(classification, indent=2))

        # Find missing disclosures
        print("\n" + "="*50)
        print("MISSING DISCLOSURES")
        print("="*50)
        missing = checker.find_missing_disclosures(document)
        print(json.dumps(missing, indent=2))

        # Generate full report
        print("\n" + "="*50)
        print("COMPLIANCE REPORT")
        print("="*50)
        report = checker.generate_compliance_report(policy, document)
        print(json.dumps(report, indent=2))

        return 0

    if args.check:
        with open(args.check, 'r') as f:
            policy = json.load(f)

        document = None
        if args.document:
            with open(args.document, 'r') as f:
                document = f.read()

        if args.report:
            report = checker.generate_compliance_report(policy, document)
            print(json.dumps(report, indent=2))
        else:
            result = checker.check_policy(policy, document)
            print(json.dumps(result, indent=2))

        return 0

    if args.extract and args.document:
        with open(args.document, 'r') as f:
            document = f.read()

        entities = checker.extract_entities(document)
        print(json.dumps(entities, indent=2))
        return 0

    if args.classify and args.document:
        with open(args.document, 'r') as f:
            document = f.read()

        classification = checker.classify_document(document)
        print(json.dumps(classification, indent=2))
        return 0

    parser.print_help()
    return 0


if __name__ == "__main__":
    exit(main())
