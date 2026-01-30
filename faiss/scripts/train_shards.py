#!/usr/bin/env python3
"""
Train FAISS shards script.

Calls the training API endpoint for one or more shards.
"""

import argparse
import logging
import requests
import sys
import json
from pathlib import Path
from typing import Dict, Any, Optional
from urllib.parse import urljoin


logger = logging.getLogger(__name__)


class ShardTrainer:
    """Train FAISS shards via API."""
    
    def __init__(self, api_base_url: str, api_key: str):
        """Initialize the trainer."""
        self.api_base_url = api_base_url.rstrip('/')
        self.api_key = api_key
        
        # Setup session
        self.session = requests.Session()
        self.session.headers.update({
            'X-API-Key': api_key,
            'Content-Type': 'application/json'
        })
    
    def train_shard(self, shard_id: str, sample_size: int = 200000, 
                   params: Optional[Dict[str, Any]] = None, 
                   force_retrain: bool = False) -> Dict[str, Any]:
        """Train a single shard."""
        
        request_data = {
            'shard_id': shard_id,
            'sample_size': sample_size,
            'force_retrain': force_retrain
        }
        
        if params:
            request_data['params'] = params
        
        logger.info(f"Training shard {shard_id} with {sample_size} sample vectors")
        
        try:
            url = urljoin(self.api_base_url, '/train')
            response = self.session.post(url, json=request_data, timeout=3600)  # 1 hour timeout
            
            if response.status_code == 200:
                result = response.json()
                logger.info(f"Training successful: {result}")
                return result
            else:
                error_msg = f"Training failed with status {response.status_code}: {response.text}"
                logger.error(error_msg)
                return {'error': error_msg}
        
        except Exception as e:
            error_msg = f"Training request failed: {e}"
            logger.error(error_msg)
            return {'error': error_msg}
    
    def get_shard_list(self) -> Dict[str, Any]:
        """Get list of available shards."""
        try:
            url = urljoin(self.api_base_url, '/shards')
            response = self.session.get(url, timeout=30)
            
            if response.status_code == 200:
                return response.json()
            else:
                logger.error(f"Failed to get shard list: {response.status_code} {response.text}")
                return {'shards': []}
        
        except Exception as e:
            logger.error(f"Failed to get shard list: {e}")
            return {'shards': []}


def main():
    """Main function."""
    parser = argparse.ArgumentParser(description='Train FAISS shards')
    parser.add_argument('--url', default='http://localhost:8080', help='API base URL')
    parser.add_argument('--api-key', default='change-me', help='API key')
    parser.add_argument('--shard', help='Specific shard ID to train')
    parser.add_argument('--all', action='store_true', help='Train all available shards')
    parser.add_argument('--sample', type=int, default=200000, help='Sample size for training')
    parser.add_argument('--m', type=int, default=16, help='PQ subvectors (m parameter)')
    parser.add_argument('--bits', type=int, default=8, help='PQ bits per subvector')
    parser.add_argument('--use-opq', type=int, default=1, help='Use OPQ preprocessing (1 or 0)')
    parser.add_argument('--force', action='store_true', help='Force retrain even if already trained')
    parser.add_argument('--log-level', default='INFO', choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'])
    
    args = parser.parse_args()
    
    # Setup logging
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # Validate arguments
    if not args.shard and not args.all:
        logger.error("Must specify either --shard or --all")
        sys.exit(1)
    
    # Create trainer
    trainer = ShardTrainer(args.url, args.api_key)
    
    # Prepare training parameters
    params = {
        'm': args.m,
        'bits': args.bits,
        'use_opq': bool(args.use_opq)
    }
    
    # Determine shards to train
    shards_to_train = []
    
    if args.shard:
        shards_to_train = [args.shard]
    elif args.all:
        # Get available shards
        shard_data = trainer.get_shard_list()
        shards = shard_data.get('shards', [])
        
        if not shards:
            logger.error("No shards available for training")
            sys.exit(1)
        
        shards_to_train = [shard['shard_id'] for shard in shards if shard.get('is_available', False)]
        logger.info(f"Found {len(shards_to_train)} shards to train: {shards_to_train}")
    
    # Train each shard
    results = {}
    success_count = 0
    
    for shard_id in shards_to_train:
        logger.info(f"Training shard: {shard_id}")
        
        result = trainer.train_shard(
            shard_id=shard_id,
            sample_size=args.sample,
            params=params,
            force_retrain=args.force
        )
        
        results[shard_id] = result
        
        if 'error' not in result:
            success_count += 1
            logger.info(f"✓ {shard_id}: {result.get('vectors_sampled', 0)} vectors, "
                       f"{result.get('index_size_mb', 0):.1f}MB")
        else:
            logger.error(f"✗ {shard_id}: {result['error']}")
    
    # Summary
    print(f"\nTraining Summary:")
    print(f"Shards processed: {len(shards_to_train)}")
    print(f"Successful: {success_count}")
    print(f"Failed: {len(shards_to_train) - success_count}")
    
    # Print detailed results
    print(f"\nDetailed Results:")
    for shard_id, result in results.items():
        if 'error' not in result:
            print(f"  {shard_id}: {result.get('vectors_sampled', 0)} vectors, "
                  f"{result.get('nlist', 0)} centroids, {result.get('index_size_mb', 0):.1f}MB")
        else:
            print(f"  {shard_id}: ERROR - {result['error']}")
    
    if success_count < len(shards_to_train):
        sys.exit(1)


if __name__ == '__main__':
    main()
