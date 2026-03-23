"""
Multi-Document Search & Knowledge Base
Local semantic search system for policy documents, claims history, and knowledge base
"""

import os
import json
import argparse
import pickle
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Optional, Tuple

import numpy as np

try:
    from sentence_transformers import SentenceTransformer
    HAS_SENTENCE_TRANSFORMERS = True
except ImportError:
    HAS_SENTENCE_TRANSFORMERS = False
    print("Note: sentence-transformers not installed. Install with: uv sync")

try:
    import chromadb
    from chromadb.config import Settings
    HAS_CHROMA = True
except ImportError:
    HAS_CHROMA = False
    print("Note: chromadb not installed. Install with: uv sync")

try:
    import ollama
    HAS_OLLAMA = True
except ImportError:
    HAS_OLLAMA = False


class DocumentSearchEngine:
    """Local semantic search for insurance documents."""

    # Default embedding model
    DEFAULT_MODEL = 'all-MiniLM-L6-v2'

    # Document types
    DOCUMENT_TYPES = [
        'policy',
        'claim',
        'correspondence',
        'regulation',
        'form',
        'knowledge_base'
    ]

    def __init__(self, model_name: str = None, persist_dir: str = None,
                 use_ollama: bool = False, ollama_host: str = "http://localhost:11434"):
        """
        Initialize document search engine.

        Args:
            model_name: Name of sentence transformer model
            persist_dir: Directory to persist embeddings
            use_ollama: Use Ollama for embeddings
            ollama_host: Ollama server host
        """
        self.model_name = model_name or self.DEFAULT_MODEL
        self.persist_dir = persist_dir or "./chroma_db"
        self.use_ollama = use_ollama
        self.ollama_host = ollama_host

        self.model = None
        self.chroma_client = None
        self.collection = None

        self._init_model()
        self._init_chroma()

    def _init_model(self):
        """Initialize embedding model."""
        if self.use_ollama:
            if not HAS_OLLAMA:
                print("Warning: Ollama not installed. Falling back to sentence-transformers.")
                self.use_ollama = False
                self._init_sentence_transformer()
            else:
                self.ollama_client = ollama.Client(host=self.ollama_host)
                print(f"✓ Using Ollama for embeddings")
        else:
            self._init_sentence_transformer()

    def _init_sentence_transformer(self):
        """Initialize sentence transformer model."""
        if not HAS_SENTENCE_TRANSFORMERS:
            print("Warning: sentence-transformers not installed. Search will not work.")
            return

        try:
            self.model = SentenceTransformer(self.model_name)
            print(f"✓ Loaded embedding model: {self.model_name}")
        except Exception as e:
            print(f"Error loading model: {e}")
            print("Try: pip install sentence-transformers")

    def _init_chroma(self):
        """Initialize ChromaDB."""
        if not HAS_CHROMA:
            print("Warning: ChromaDB not installed. Using in-memory storage.")
            self.documents = []
            self.embeddings = []
            return

        try:
            self.chroma_client = chromadb.PersistentClient(
                path=self.persist_dir,
                settings=Settings(anonymized_telemetry=False)
            )
            self.collection = self.chroma_client.get_or_create_collection(
                name="insurance_documents",
                metadata={"hnsw:space": "cosine"}
            )
            print(f"✓ ChromaDB initialized: {self.persist_dir}")
        except Exception as e:
            print(f"Error initializing ChromaDB: {e}")
            self.documents = []
            self.embeddings = []

    def embed_text(self, text: str) -> np.ndarray:
        """
        Generate embedding for text.

        Args:
            text: Text to embed

        Returns:
            Embedding vector
        """
        if self.use_ollama and HAS_OLLAMA:
            try:
                response = self.ollama_client.embed(
                    model='all-minilm',  # Ollama embedding model
                    input=text
                )
                return np.array(response['embeddings'][0])
            except Exception as e:
                print(f"Ollama embedding error: {e}")

        if self.model:
            return self.model.encode(text, convert_to_numpy=True)

        raise ValueError("No embedding model available")

    def embed_batch(self, texts: List[str]) -> np.ndarray:
        """
        Generate embeddings for multiple texts.

        Args:
            texts: List of texts to embed

        Returns:
            Array of embedding vectors
        """
        if self.use_ollama and HAS_OLLAMA:
            embeddings = []
            for text in texts:
                embeddings.append(self.embed_text(text))
            return np.array(embeddings)

        if self.model:
            return self.model.encode(texts, convert_to_numpy=True)

        raise ValueError("No embedding model available")

    def add_document(self, document: Dict) -> Dict:
        """
        Add a document to the search index.

        Args:
            document: Document dictionary with 'id', 'content', 'metadata'

        Returns:
            Result dictionary
        """
        doc_id = document.get('id', f"doc_{datetime.now().strftime('%Y%m%d%H%M%S')}")
        content = document.get('content', '')
        metadata = document.get('metadata', {})
        doc_type = document.get('type', 'knowledge_base')

        # Generate embedding
        embedding = self.embed_text(content)

        # Store in ChromaDB
        if self.collection:
            self.collection.add(
                ids=[doc_id],
                embeddings=[embedding.tolist()],
                documents=[content],
                metadatas=[{**metadata, 'type': doc_type}]
            )
        else:
            # Fallback to in-memory
            self.documents.append({
                'id': doc_id,
                'content': content,
                'metadata': metadata,
                'type': doc_type
            })
            self.embeddings.append(embedding)

        return {
            'status': 'added',
            'id': doc_id,
            'embedding_dim': len(embedding)
        }

    def add_documents_batch(self, documents: List[Dict]) -> Dict:
        """
        Add multiple documents to the search index.

        Args:
            documents: List of document dictionaries

        Returns:
            Result dictionary
        """
        ids = []
        contents = []
        metadatas = []

        for doc in documents:
            doc_id = doc.get('id', f"doc_{datetime.now().strftime('%Y%m%d%H%M%S')}_{len(ids)}")
            ids.append(doc_id)
            contents.append(doc.get('content', ''))
            metadatas.append({
                **doc.get('metadata', {}),
                'type': doc.get('type', 'knowledge_base')
            })

        # Generate embeddings
        embeddings = self.embed_batch(contents)

        # Store in ChromaDB
        if self.collection:
            self.collection.add(
                ids=ids,
                embeddings=embeddings.tolist(),
                documents=contents,
                metadatas=metadatas
            )
        else:
            for i, doc_id in enumerate(ids):
                self.documents.append({
                    'id': doc_id,
                    'content': contents[i],
                    'metadata': metadatas[i],
                    'type': metadatas[i].get('type')
                })
                self.embeddings.append(embeddings[i])

        return {
            'status': 'added',
            'count': len(ids),
            'ids': ids
        }

    def search(self, query: str, n_results: int = 5, doc_type: str = None) -> Dict:
        """
        Search for similar documents.

        Args:
            query: Search query
            n_results: Number of results to return
            doc_type: Filter by document type (optional)

        Returns:
            Search results
        """
        # Generate query embedding
        query_embedding = self.embed_text(query)

        # Search in ChromaDB
        if self.collection:
            where_filter = {'type': doc_type} if doc_type else None

            results = self.collection.query(
                query_embeddings=[query_embedding.tolist()],
                n_results=n_results,
                where=where_filter,
                include=['documents', 'metadatas', 'distances']
            )

            # Format results
            formatted_results = []
            for i in range(len(results['ids'][0])):
                formatted_results.append({
                    'id': results['ids'][0][i],
                    'content': results['documents'][0][i],
                    'metadata': results['metadatas'][0][i],
                    'distance': results['distances'][0][i],
                    'similarity': 1 - results['distances'][0][i]  # Convert distance to similarity
                })

            return {
                'query': query,
                'results': formatted_results,
                'count': len(formatted_results),
                'timestamp': datetime.now().isoformat()
            }

        # Fallback to in-memory search
        if not self.documents or not self.embeddings:
            return {
                'query': query,
                'results': [],
                'count': 0,
                'timestamp': datetime.now().isoformat()
            }

        # Calculate similarities
        query_norm = query_embedding / (np.linalg.norm(query_embedding) + 1e-8)
        embeddings_array = np.array(self.embeddings)
        norms = np.linalg.norm(embeddings_array, axis=1, keepdims=True) + 1e-8
        normalized = embeddings_array / norms
        similarities = np.dot(normalized, query_norm)

        # Get top results
        top_indices = np.argsort(similarities)[::-1][:n_results]

        results = []
        for idx in top_indices:
            if doc_type and self.documents[idx].get('type') != doc_type:
                continue
            results.append({
                'id': self.documents[idx]['id'],
                'content': self.documents[idx]['content'],
                'metadata': self.documents[idx]['metadata'],
                'similarity': float(similarities[idx])
            })

        return {
            'query': query,
            'results': results[:n_results],
            'count': len(results[:n_results]),
            'timestamp': datetime.now().isoformat()
        }

    def find_similar_claims(self, claim_description: str, n_results: int = 5) -> Dict:
        """
        Find similar claims.

        Args:
            claim_description: Description of the claim
            n_results: Number of results

        Returns:
            Similar claims
        """
        return self.search(
            query=claim_description,
            n_results=n_results,
            doc_type='claim'
        )

    def find_policy_coverage(self, question: str, n_results: int = 3) -> Dict:
        """
        Find policy coverage information.

        Args:
            question: Coverage question
            n_results: Number of results

        Returns:
            Relevant policy sections
        """
        return self.search(
            query=question,
            n_results=n_results,
            doc_type='policy'
        )

    def get_document(self, doc_id: str) -> Optional[Dict]:
        """
        Get a specific document by ID.

        Args:
            doc_id: Document ID

        Returns:
            Document dictionary or None
        """
        if self.collection:
            results = self.collection.get(
                ids=[doc_id],
                include=['documents', 'metadatas']
            )

            if results['ids']:
                return {
                    'id': results['ids'][0],
                    'content': results['documents'][0],
                    'metadata': results['metadatas'][0]
                }

        # Fallback to in-memory
        for doc in self.documents:
            if doc['id'] == doc_id:
                return doc

        return None

    def delete_document(self, doc_id: str) -> Dict:
        """
        Delete a document from the index.

        Args:
            doc_id: Document ID

        Returns:
            Result dictionary
        """
        if self.collection:
            self.collection.delete(ids=[doc_id])
            return {'status': 'deleted', 'id': doc_id}

        # Fallback to in-memory
        for i, doc in enumerate(self.documents):
            if doc['id'] == doc_id:
                del self.documents[i]
                del self.embeddings[i]
                return {'status': 'deleted', 'id': doc_id}

        return {'status': 'not_found', 'id': doc_id}

    def get_stats(self) -> Dict:
        """
        Get index statistics.

        Returns:
            Statistics dictionary
        """
        if self.collection:
            count = self.collection.count()
            return {
                'total_documents': count,
                'persist_directory': self.persist_dir,
                'model': self.model_name,
                'embedding_dim': 384 if 'MiniLM' in self.model_name else 768
            }

        return {
            'total_documents': len(self.documents),
            'persist_directory': None,
            'model': self.model_name,
            'embedding_dim': len(self.embeddings[0]) if self.embeddings else 0
        }

    def load_documents_from_directory(self, directory: str, doc_type: str = 'knowledge_base') -> Dict:
        """
        Load documents from a directory.

        Args:
            directory: Directory path
            doc_type: Document type

        Returns:
            Result dictionary
        """
        documents = []
        doc_extensions = {'.txt', '.md', '.json'}

        for file_path in Path(directory).iterdir():
            if file_path.suffix.lower() in doc_extensions:
                with open(file_path, 'r', encoding='utf-8') as f:
                    content = f.read()

                # For JSON files, extract text content
                if file_path.suffix == '.json':
                    try:
                        data = json.loads(content)
                        if isinstance(data, dict):
                            content = data.get('content', content)
                    except:
                        pass

                documents.append({
                    'id': file_path.stem,
                    'content': content,
                    'type': doc_type,
                    'metadata': {
                        'filename': file_path.name,
                        'path': str(file_path)
                    }
                })

        if documents:
            return self.add_documents_batch(documents)

        return {'status': 'no_documents', 'count': 0}


def create_sample_knowledge_base() -> List[Dict]:
    """Create sample knowledge base documents."""
    return [
        {
            'id': 'policy_homeowner_001',
            'content': """Homeowner's Insurance Policy Coverage

This policy covers:
- Dwelling coverage: Protection for your home's structure
- Personal property: Coverage for belongings (50-70% of dwelling)
- Liability: Protection against lawsuits
- Medical payments: Coverage for injuries to others

Exclusions:
- Flood damage (separate policy required)
- Earthquake damage
- Normal wear and tear
- Intentional damage
- Business activities

Deductible: $1,000 standard

Premium factors:
- Home age and construction
- Location and proximity to fire stations
- Claims history
- Credit score""",
            'type': 'policy',
            'metadata': {'category': 'homeowner', 'policy_type': 'standard'}
        },
        {
            'id': 'claim_auto_001',
            'content': """Auto Insurance Claim - Collision

Claim Number: CLM-2024-001234
Date of Loss: March 15, 2024
Claimant: John Smith
Vehicle: 2022 Toyota Camry

Description:
Rear-end collision at intersection. Other driver at fault.
Damage to rear bumper and trunk. Estimated repair: $3,500.

Resolution:
Claim paid in full. Repair completed at authorized shop.
Total payout: $3,500 minus $500 deductible = $3,000

Status: Closed""",
            'type': 'claim',
            'metadata': {'category': 'auto', 'claim_type': 'collision'}
        },
        {
            'id': 'kb_coverage_001',
            'content': """What does homeowner's insurance cover?

Homeowner's insurance typically covers:

1. Dwelling Coverage
   - Fire and smoke damage
   - Wind and hail damage
   - Lightning strikes
   - Explosion
   - Vandalism and theft
   - Vehicle damage to home
   - Falling objects

2. Personal Property
   - Furniture and appliances
   - Clothing and personal items
   - Electronics
   - Jewelry (with limits)

3. Liability Protection
   - Bodily injury to others
   - Property damage to others
   - Legal defense costs

4. Additional Living Expenses
   - Hotel costs if home uninhabitable
   - Restaurant meals
   - Storage costs

Not covered:
- Floods (need separate flood insurance)
- Earthquakes
- Maintenance issues
- Pest damage""",
            'type': 'knowledge_base',
            'metadata': {'category': 'faq', 'topic': 'coverage'}
        },
        {
            'id': 'kb_deductible_001',
            'content': """Understanding Insurance Deductibles

A deductible is the amount you pay before insurance covers the rest.

Types of deductibles:
1. Flat deductible: Fixed amount (e.g., $500, $1,000)
2. Percentage deductible: Based on home value (e.g., 1% of $300,000 = $3,000)

How deductibles work:
- You file a claim for $5,000 damage
- Your deductible is $1,000
- Insurance pays $4,000
- You pay $1,000

Choosing a deductible:
- Higher deductible = Lower premium
- Lower deductible = Higher premium
- Consider your emergency fund

Special deductibles:
- Hurricane deductible (often percentage-based)
- Earthquake deductible (often 10-15% of coverage)
- Wind/hail deductible (may be separate)""",
            'type': 'knowledge_base',
            'metadata': {'category': 'faq', 'topic': 'deductible'}
        },
        {
            'id': 'claim_home_001',
            'content': """Homeowner's Insurance Claim - Water Damage

Claim Number: CLM-2024-002345
Date of Loss: February 28, 2024
Claimant: Jane Doe
Property: 456 Oak Street, Springfield

Description:
Water damage from burst pipe in basement. Affected area: 500 sq ft.
Damage to flooring, drywall, and personal property.

Assessment:
- Flooring replacement: $4,000
- Drywall repair: $2,500
- Personal property: $1,500
- Mitigation: $1,000

Total estimate: $9,000
Deductible: $1,000
Net claim: $8,000

Status: Approved, payment processed""",
            'type': 'claim',
            'metadata': {'category': 'homeowner', 'claim_type': 'water_damage'}
        }
    ]


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Multi-Document Search & Knowledge Base"
    )
    parser.add_argument(
        "--add",
        help="Add document from file"
    )
    parser.add_argument(
        "--add-dir",
        help="Add all documents from directory"
    )
    parser.add_argument(
        "--search",
        help="Search query"
    )
    parser.add_argument(
        "--type",
        choices=['policy', 'claim', 'knowledge_base', 'correspondence', 'regulation', 'form'],
        help="Filter by document type"
    )
    parser.add_argument(
        "--n-results",
        type=int,
        default=5,
        help="Number of results"
    )
    parser.add_argument(
        "--model",
        default="all-MiniLM-L6-v2",
        help="Embedding model name"
    )
    parser.add_argument(
        "--persist-dir",
        default="./chroma_db",
        help="Directory to persist embeddings"
    )
    parser.add_argument(
        "--ollama",
        action="store_true",
        help="Use Ollama for embeddings"
    )
    parser.add_argument(
        "--stats",
        action="store_true",
        help="Show index statistics"
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run demo with sample knowledge base"
    )

    args = parser.parse_args()

    # Initialize search engine
    engine = DocumentSearchEngine(
        model_name=args.model,
        persist_dir=args.persist_dir,
        use_ollama=args.ollama
    )

    if args.demo:
        print("="*50)
        print("DOCUMENT SEARCH DEMO")
        print("="*50)

        # Load sample knowledge base
        print("\nLoading sample knowledge base...")
        documents = create_sample_knowledge_base()
        result = engine.add_documents_batch(documents)
        print(f"✓ Added {result['count']} documents")

        # Show stats
        print("\n" + "="*50)
        print("INDEX STATISTICS")
        print("="*50)
        stats = engine.get_stats()
        for key, value in stats.items():
            print(f"  {key}: {value}")

        # Search examples
        queries = [
            "What does homeowner's insurance cover?",
            "How do deductibles work?",
            "Water damage claim",
            "Auto collision coverage"
        ]

        for query in queries:
            print(f"\n" + "="*50)
            print(f"QUERY: {query}")
            print("="*50)
            results = engine.search(query, n_results=2)
            for i, result in enumerate(results['results'], 1):
                print(f"\n{i}. [{result['id']}] (similarity: {result['similarity']:.2%})")
                print(f"   {result['content'][:200]}...")

        return 0

    if args.stats:
        stats = engine.get_stats()
        print(json.dumps(stats, indent=2))
        return 0

    if args.add:
        with open(args.add, 'r') as f:
            content = f.read()

        result = engine.add_document({
            'id': Path(args.add).stem,
            'content': content,
            'type': args.type or 'knowledge_base'
        })
        print(json.dumps(result, indent=2))
        return 0

    if args.add_dir:
        result = engine.load_documents_from_directory(
            args.add_dir,
            doc_type=args.type or 'knowledge_base'
        )
        print(json.dumps(result, indent=2))
        return 0

    if args.search:
        results = engine.search(
            query=args.search,
            n_results=args.n_results,
            doc_type=args.type
        )
        print(json.dumps(results, indent=2, default=str))
        return 0

    parser.print_help()
    return 0


if __name__ == "__main__":
    exit(main())
