#!/usr/bin/env python3
"""
Rebuild FAISS index with proper alignment between vectors and document IDs.

This script:
1. Selects documents (e.g., all US 2024 claims)
2. Embeds each text → 384-D vector
3. Trains FAISS (IVF-PQ learns the "aisles")
4. Adds vectors to FAISS with IDs 0..N-1
5. Writes vector_mappings so each ID points to correct document_id
6. Saves the index file (.faiss) and shard JSON
"""

import argparse
import json
import logging
import numpy as np
import sys
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple

# Add the project root to the path so we can import our modules
sys.path.insert(0, str(Path(__file__).parent.parent))

from app.services.embeddings import get_embedder
from app.services.faiss_index import get_faiss_manager
from app.services.docstore import DocStore
from app.services.utils import Timer

logger = logging.getLogger(__name__)


class IndexRebuilder:
    """Rebuild FAISS index with proper vector-document alignment."""
    
    def __init__(self, api_key: str):
        """Initialize the rebuilder."""
        self.api_key = api_key
        self.embedder = get_embedder()
        self.faiss_manager = get_faiss_manager()
        self.docstore = DocStore()
        
        # Set dimensions for FAISS manager
        self.faiss_manager.set_dimensions(self.embedder.dimensions)
        
        logger.info(f"Initialized with embedding dimensions: {self.embedder.dimensions}")
    
    def get_documents_for_indexing(self, shard_id: str, text_types: List[str]) -> List[Tuple[str, str]]:
        """
        Get documents for indexing with their IDs and text.
        
        Returns:
            List of (document_id, text) tuples
        """
        logger.info(f"Fetching documents for shard {shard_id} with types: {text_types}")
        
        # Get documents that need embedding
        documents = self.docstore.get_documents_for_embedding_batched(
            text_types=text_types,
            shard_id=shard_id,
            batch_size=10000
        )
        
        doc_data = []
        for batch in documents:
            for doc in batch:
                doc_data.append((doc.id, doc.text))
        
        logger.info(f"Found {len(doc_data)} documents for indexing")
        return doc_data
    
    def embed_documents(self, doc_data: List[Tuple[str, str]], batch_size: int = 1000) -> Tuple[np.ndarray, List[str]]:
        """
        Embed documents in batches.
        
        Returns:
            Tuple of (embeddings_array, document_ids_list)
        """
        logger.info(f"Embedding {len(doc_data)} documents in batches of {batch_size}")
        
        all_embeddings = []
        all_doc_ids = []
        
        for i in range(0, len(doc_data), batch_size):
            batch = doc_data[i:i + batch_size]
            doc_ids, texts = zip(*batch)
            
            logger.info(f"Embedding batch {i//batch_size + 1}/{(len(doc_data) + batch_size - 1)//batch_size}")
            
            with Timer(f"Embedding batch of {len(texts)} documents"):
                embeddings = self.embedder.encode(list(texts))
            
            all_embeddings.append(embeddings)
            all_doc_ids.extend(doc_ids)
        
        # Concatenate all embeddings
        final_embeddings = np.vstack(all_embeddings)
        
        logger.info(f"Embedding complete: {final_embeddings.shape}")
        return final_embeddings, all_doc_ids
    
    def rebuild_shard(self, shard_id: str, text_types: List[str], 
                     force: bool = False, sample_size: Optional[int] = None) -> Dict[str, Any]:
        """Rebuild a specific shard with proper alignment."""
        logger.info(f"Rebuilding shard: {shard_id}")
        
        try:
            # Get shard
            shard = self.faiss_manager.get_or_create_shard(shard_id)
            
            # Check if shard exists and force is not set
            if (shard.is_trained or shard.is_loaded) and not force:
                return {
                    'error': f"Shard {shard_id} already exists. Use --force to rebuild."
                }
            
            # Get documents for indexing
            doc_data = self.get_documents_for_indexing(shard_id, text_types)
            
            if not doc_data:
                return {
                    'error': f"No documents found for shard {shard_id}"
                }
            
            logger.info(f"Found {len(doc_data)} documents for shard {shard_id}")
            
            # Embed documents
            with Timer("Embedding all documents"):
                embeddings, doc_ids = self.embed_documents(doc_data)
            
            # Sample vectors for training if specified
            if sample_size and sample_size < len(embeddings):
                logger.info(f"Sampling {sample_size} vectors for training from {len(embeddings)} total")
                rng = np.random.RandomState(123)
                train_indices = rng.choice(len(embeddings), sample_size, replace=False)
                train_vectors = embeddings[train_indices]
            else:
                train_vectors = embeddings
            
            # Delete existing shard if it exists
            if shard.index_path.exists():
                shard.delete()
            
            # Train the index
            with Timer("Training FAISS index"):
                train_result = shard.train(train_vectors)
                
                if not train_result.get('success', False):
                    return {
                        'error': f"Training failed: {train_result.get('error', 'Unknown error')}"
                    }
            
            # Add all vectors to the trained index
            with Timer("Adding vectors to index"):
                # Add vectors with sequential IDs 0, 1, 2, ...
                vector_ids = np.arange(len(embeddings), dtype=np.int64)
                shard.add_with_ids(embeddings, vector_ids)
            
            # Save the index
            with Timer("Saving index to disk"):
                shard.save()
            
            # Create vector mappings in docstore
            with Timer("Creating vector mappings"):
                self._create_vector_mappings(shard_id, doc_ids, vector_ids)
            
            # Get final stats
            stats = shard.get_stats()
            
            logger.info(f"Shard {shard_id} rebuilt successfully")
            logger.info(f"Index stats: {stats}")
            
            return {
                'success': True,
                'shard_id': shard_id,
                'total_vectors': len(embeddings),
                'training_vectors': len(train_vectors),
                'index_stats': stats
            }
            
        except Exception as e:
            logger.error(f"Error rebuilding shard {shard_id}: {e}")
            return {
                'error': str(e)
            }
    
    def _create_vector_mappings(self, shard_id: str, doc_ids: List[str], vector_ids: np.ndarray) -> None:
        """Create vector mappings in the docstore."""
        logger.info(f"Creating vector mappings for {len(doc_ids)} documents")
        
        # Clear existing mappings for this shard
        self.docstore.clear_vector_mappings_for_shard(shard_id)
        
        # Create new mappings
        for doc_id, vector_id in zip(doc_ids, vector_ids):
            self.docstore.add_vector_mapping(
                document_id=doc_id,
                vector_id=int(vector_id),
                shard_id=shard_id
            )
        
        logger.info(f"Created {len(doc_ids)} vector mappings")
    
    def get_rebuild_candidates(self) -> List[str]:
        """Get list of shards that could be rebuilt."""
        # Get all documents
        embed_types = ['title', 'abstract', 'independent_claim']
        all_docs = self.docstore.get_documents_for_embedding(embed_types)
        
        # Group by shard
        shard_candidates = set()
        for doc in all_docs:
            # Extract shard from document metadata or use default
            if doc.jurisdiction and doc.patent_date:
                year = doc.patent_date[:4] if doc.patent_date else "2024"
                shard_id = f"{doc.jurisdiction}_{year}_ALL"
                shard_candidates.add(shard_id)
        
        return sorted(list(shard_candidates))


def main():
    """Main function."""
    parser = argparse.ArgumentParser(description='Rebuild FAISS index with proper alignment')
    parser.add_argument('--shard', required=True, help='Shard ID to rebuild (e.g., US_2024_ALL)')
    parser.add_argument('--text-types', nargs='+', 
                       default=['title', 'abstract', 'independent_claim'],
                       help='Text types to index')
    parser.add_argument('--force', action='store_true', help='Force rebuild existing shard')
    parser.add_argument('--sample-size', type=int, help='Number of vectors to use for training')
    parser.add_argument('--api-key', default='change-me', help='API key')
    parser.add_argument('--log-level', default='INFO', choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'])
    
    args = parser.parse_args()
    
    # Setup logging
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # Create rebuilder
    rebuilder = IndexRebuilder(api_key=args.api_key)
    
    # Rebuild the shard
    try:
        result = rebuilder.rebuild_shard(
            shard_id=args.shard,
            text_types=args.text_types,
            force=args.force,
            sample_size=args.sample_size
        )
        
        if result.get('success'):
            print(f"\n✅ Shard {args.shard} rebuilt successfully!")
            print(f"Total vectors: {result['total_vectors']}")
            print(f"Training vectors: {result['training_vectors']}")
            print(f"Index stats: {result['index_stats']}")
        else:
            print(f"\n❌ Failed to rebuild shard {args.shard}")
            print(f"Error: {result.get('error', 'Unknown error')}")
            sys.exit(1)
        
    except KeyboardInterrupt:
        logger.info("Rebuild interrupted by user")
        sys.exit(1)
    except Exception as e:
        logger.error(f"Unexpected error: {e}")
        sys.exit(1)


if __name__ == '__main__':
    main()
