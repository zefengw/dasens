#!/usr/bin/env python3
"""
Rebuild FAISS indexes from docstore.

Useful for rebuilding indexes after docstore changes or corruption.
"""

import argparse
import logging
import sys
from pathlib import Path
from typing import List, Dict, Any

# Add the project root to the path
sys.path.insert(0, str(Path(__file__).parent.parent))

from app.services.embeddings import get_embedder
from app.services.faiss_index import get_faiss_manager
from app.services.shard_router import get_shard_router
from app.services.docstore import DocStore
from app.config import Config
from app.services.utils import Timer


logger = logging.getLogger(__name__)


class IndexRebuilder:
    """Rebuild FAISS indexes from docstore data."""
    
    def __init__(self):
        """Initialize the rebuilder."""
        # Initialize services
        self.embedder = get_embedder()
        self.faiss_manager = get_faiss_manager()
        self.shard_router = get_shard_router()
        self.docstore = DocStore()
        
        # Set dimensions
        self.faiss_manager.set_dimensions(self.embedder.dimensions)
    
    def rebuild_shard(self, shard_id: str, force: bool = False) -> Dict[str, Any]:
        """Rebuild a specific shard."""
        logger.info(f"Rebuilding shard: {shard_id}")
        
        try:
            # Get shard
            shard = self.faiss_manager.get_or_create_shard(shard_id)
            
            # Check if shard exists and force is not set
            if (shard.is_trained or shard.is_loaded) and not force:
                return {
                    'error': f"Shard {shard_id} already exists. Use --force to rebuild."
                }
            
            # Get all documents that should be in this shard
            embed_types = ['title', 'abstract', 'independent_claim']
            all_docs = self.docstore.get_documents_for_embedding(embed_types)
            
            # Filter documents for this shard
            shard_docs = []
            for doc in all_docs:
                doc_shard = self.shard_router.determine_shard_for_document(doc)
                if doc_shard == shard_id:
                    shard_docs.append(doc)
            
            if not shard_docs:
                return {
                    'error': f"No documents found for shard {shard_id}"
                }
            
            logger.info(f"Found {len(shard_docs)} documents for shard {shard_id}")
            
            # Extract texts and embed them
            texts = [doc.text for doc in shard_docs]
            
            with Timer("Embedding documents"):
                embeddings = self.embedder.encode(texts)
            
            # Sample vectors for training (if needed)
            sample_size = min(200000, len(embeddings))
            train_vectors = embeddings[:sample_size] if sample_size < len(embeddings) else embeddings
            
            # Delete existing shard if it exists
            if shard.index_path.exists():
                shard.delete()
            
            # Train the index
            with Timer(f"Training index for {shard_id}"):
                train_result = shard.train(train_vectors)
            
            # Add all vectors to the trained index
            with Timer("Adding vectors to index"):
                vector_ids = range(len(shard_docs))
                shard.add_with_ids(embeddings, vector_ids)
            
            # Update vector mappings in docstore
            with Timer("Updating vector mappings"):
                for i, doc in enumerate(shard_docs):
                    self.docstore.add_vector_mapping(doc.id, i, shard_id)
            
            # Register shard with router
            self.shard_router.register_shard(shard_id)
            
            result = {
                'shard_id': shard_id,
                'documents_processed': len(shard_docs),
                'vectors_indexed': len(embeddings),
                'training_vectors': len(train_vectors),
                'index_size_mb': train_result.get('index_size_mb', 0),
                'nlist': train_result.get('nlist', 0)
            }
            
            logger.info(f"Rebuild complete for {shard_id}: {result}")
            return result
        
        except Exception as e:
            error_msg = f"Failed to rebuild shard {shard_id}: {e}"
            logger.error(error_msg, exc_info=True)
            return {'error': error_msg}
    
    def rebuild_all_shards(self, force: bool = False) -> Dict[str, Any]:
        """Rebuild all shards based on docstore contents."""
        logger.info("Rebuilding all shards from docstore")
        
        # Get all documents that should be embedded
        embed_types = ['title', 'abstract', 'independent_claim']
        
        with Timer("Fetching documents from docstore"):
            all_docs = self.docstore.get_documents_for_embedding(embed_types)
        
        if not all_docs:
            return {'error': "No documents found in docstore"}
        
        logger.info(f"Found {len(all_docs)} documents to process")
        
        # Group documents by shard
        shard_groups = {}
        for doc in all_docs:
            shard_id = self.shard_router.determine_shard_for_document(doc)
            if shard_id not in shard_groups:
                shard_groups[shard_id] = []
            shard_groups[shard_id].append(doc)
        
        logger.info(f"Documents grouped into {len(shard_groups)} shards: {list(shard_groups.keys())}")
        
        # Rebuild each shard
        results = {}
        success_count = 0
        
        for shard_id in shard_groups:
            logger.info(f"Processing shard {shard_id} ({len(shard_groups[shard_id])} documents)")
            
            result = self.rebuild_shard(shard_id, force)
            results[shard_id] = result
            
            if 'error' not in result:
                success_count += 1
        
        # Summary
        summary = {
            'total_documents': len(all_docs),
            'shards_processed': len(shard_groups),
            'shards_successful': success_count,
            'shards_failed': len(shard_groups) - success_count,
            'shard_results': results
        }
        
        return summary
    
    def get_rebuild_candidates(self) -> List[str]:
        """Get list of shards that could be rebuilt."""
        # Get all documents
        embed_types = ['title', 'abstract', 'independent_claim']
        all_docs = self.docstore.get_documents_for_embedding(embed_types)
        
        # Group by shard
        shard_candidates = set()
        for doc in all_docs:
            shard_id = self.shard_router.determine_shard_for_document(doc)
            shard_candidates.add(shard_id)
        
        return sorted(list(shard_candidates))


def main():
    """Main function."""
    parser = argparse.ArgumentParser(description='Rebuild FAISS indexes from docstore')
    parser.add_argument('--shard', help='Specific shard ID to rebuild')
    parser.add_argument('--all', action='store_true', help='Rebuild all shards')
    parser.add_argument('--list', action='store_true', help='List rebuild candidates')
    parser.add_argument('--force', action='store_true', help='Force rebuild even if shard exists')
    parser.add_argument('--log-level', default='INFO', choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'])
    
    args = parser.parse_args()
    
    # Setup logging
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # Create rebuilder
    rebuilder = IndexRebuilder()
    
    try:
        if args.list:
            # List rebuild candidates
            candidates = rebuilder.get_rebuild_candidates()
            print(f"Rebuild candidates ({len(candidates)} shards):")
            for shard_id in candidates:
                print(f"  {shard_id}")
        
        elif args.shard:
            # Rebuild specific shard
            result = rebuilder.rebuild_shard(args.shard, args.force)
            
            if 'error' in result:
                print(f"ERROR: {result['error']}")
                sys.exit(1)
            else:
                print(f"Rebuild successful:")
                print(f"  Shard: {result['shard_id']}")
                print(f"  Documents: {result['documents_processed']}")
                print(f"  Vectors: {result['vectors_indexed']}")
                print(f"  Index size: {result['index_size_mb']:.1f}MB")
                print(f"  Centroids: {result['nlist']}")
        
        elif args.all:
            # Rebuild all shards
            results = rebuilder.rebuild_all_shards(args.force)
            
            if 'error' in results:
                print(f"ERROR: {results['error']}")
                sys.exit(1)
            
            print(f"Rebuild Summary:")
            print(f"  Total documents: {results['total_documents']}")
            print(f"  Shards processed: {results['shards_processed']}")
            print(f"  Successful: {results['shards_successful']}")
            print(f"  Failed: {results['shards_failed']}")
            
            print(f"\nShard Details:")
            for shard_id, result in results['shard_results'].items():
                if 'error' not in result:
                    print(f"  ✓ {shard_id}: {result['documents_processed']} docs, "
                          f"{result['index_size_mb']:.1f}MB")
                else:
                    print(f"  ✗ {shard_id}: {result['error']}")
            
            if results['shards_failed'] > 0:
                sys.exit(1)
        
        else:
            parser.print_help()
            sys.exit(1)
    
    except KeyboardInterrupt:
        logger.info("Rebuild interrupted by user")
        sys.exit(1)
    except Exception as e:
        logger.error(f"Rebuild failed: {e}", exc_info=True)
        sys.exit(1)


if __name__ == '__main__':
    main()
