#!/usr/bin/env python3
"""
Demo script for claim-to-claim matching.

Shows end-to-end workflow: query -> claim match -> results.
"""

import argparse
import json
import logging
import requests
import sys
import time
from urllib.parse import urljoin


logger = logging.getLogger(__name__)


class ClaimMatchDemo:
    """Demonstrate claim-to-claim matching functionality."""
    
    def __init__(self, api_base_url: str, api_key: str):
        """Initialize the demo."""
        self.api_base_url = api_base_url.rstrip('/')
        self.api_key = api_key
        
        # Setup session
        self.session = requests.Session()
        self.session.headers.update({
            'X-API-Key': api_key,
            'Content-Type': 'application/json'
        })
    
    def check_health(self) -> bool:
        """Check if the API is healthy."""
        try:
            url = urljoin(self.api_base_url, '/health')
            # Health endpoint doesn't require API key
            response = requests.get(url, timeout=10)
            
            if response.status_code == 200:
                health_data = response.json()
                logger.info(f"API is healthy: {health_data['status']}")
                logger.info(f"Model: {health_data['model_name']}")
                logger.info(f"Loaded shards: {health_data['loaded_shards']}")
                logger.info(f"Total vectors: {health_data['total_vectors']}")
                return True
            else:
                logger.error(f"Health check failed: {response.status_code}")
                return False
        
        except Exception as e:
            logger.error(f"Health check failed: {e}")
            return False
    
    def semantic_query(self, query_text: str, k: int = 20) -> list:
        """Perform semantic query to get candidate patents."""
        logger.info(f"Performing semantic query: '{query_text[:100]}...'")
        
        try:
            query_data = {
                'query_text': query_text,
                'k': k,
                'return_metadata': True,
                'return_text': False
            }
            
            url = urljoin(self.api_base_url, '/query')
            response = self.session.post(url, json=query_data, timeout=60)
            
            if response.status_code == 200:
                result = response.json()
                candidates = result['results']
                
                logger.info(f"Found {len(candidates)} candidates in {result['processing_time']:.3f}s")
                
                # Extract unique patent IDs
                patent_ids = list(set(doc['patent_id'] for doc in candidates))
                return patent_ids[:10]  # Limit for demo
            
            else:
                logger.error(f"Query failed: {response.status_code} {response.text}")
                return []
        
        except Exception as e:
            logger.error(f"Query failed: {e}")
            return []
    
    def claim_match(self, user_claim: str, candidate_ids: list, rerank: bool = True) -> dict:
        """Perform claim-to-claim matching."""
        logger.info(f"Performing claim matching against {len(candidate_ids)} patents")
        
        try:
            match_data = {
                'user_claim': user_claim,
                'candidate_ids': candidate_ids,
                'limit_per_patent': 5,
                'include_texts': True,
                'rerank': rerank,
                'top_n': 20,
                'min_similarity': 0.3
            }
            
            url = urljoin(self.api_base_url, '/claim_match')
            response = self.session.post(url, json=match_data, timeout=120)
            
            if response.status_code == 200:
                result = response.json()
                
                logger.info(f"Claim matching completed in {result['processing_time']:.3f}s")
                logger.info(f"Found {len(result['matches'])} matches")
                logger.info(f"Compared {result['total_claims_compared']} claims")
                logger.info(f"Re-ranking applied: {result['rerank_applied']}")
                
                return result
            
            else:
                logger.error(f"Claim matching failed: {response.status_code} {response.text}")
                return {}
        
        except Exception as e:
            logger.error(f"Claim matching failed: {e}")
            return {}
    
    def run_demo(self, user_claim: str, rerank: bool = True) -> None:
        """Run the complete demo workflow."""
        print("="*80)
        print("CLAIM-TO-CLAIM MATCHING DEMO")
        print("="*80)
        
        print(f"\nUser Claim:")
        print(f"'{user_claim}'\n")
        
        # Step 1: Health check
        print("Step 1: Checking API health...")
        if not self.check_health():
            print("❌ API is not healthy. Please check the service.")
            return
        print("✅ API is healthy\n")
        
        # Step 2: Semantic query for candidates
        print("Step 2: Finding candidate patents via semantic search...")
        start_time = time.time()
        candidate_ids = self.semantic_query(user_claim, k=30)
        
        if not candidate_ids:
            print("❌ No candidate patents found")
            return
        
        print(f"✅ Found {len(candidate_ids)} candidate patents:")
        for i, patent_id in enumerate(candidate_ids[:5], 1):
            print(f"   {i}. {patent_id}")
        if len(candidate_ids) > 5:
            print(f"   ... and {len(candidate_ids) - 5} more")
        print()
        
        # Step 3: Claim-to-claim matching
        print("Step 3: Performing claim-to-claim similarity analysis...")
        match_results = self.claim_match(user_claim, candidate_ids, rerank)
        
        if not match_results:
            print("❌ Claim matching failed")
            return
        
        matches = match_results.get('matches', [])
        if not matches:
            print("❌ No similar claims found above threshold")
            return
        
        # Step 4: Display results
        print(f"✅ Found {len(matches)} similar claims\n")
        
        print("TOP SIMILAR CLAIMS:")
        print("-" * 80)
        
        for i, match in enumerate(matches[:10], 1):
            score = match['similarity_score']
            rerank_score = match.get('rerank_score')
            claim_type = match['claim_type']
            
            print(f"\n{i}. Patent: {match['patent_id']}")
            print(f"   Claim ID: {match['claim_id']}")
            print(f"   Type: {claim_type}")
            print(f"   Similarity: {score:.3f}", end="")
            
            if rerank_score is not None:
                print(f" | Re-rank: {rerank_score:.3f}")
            else:
                print()
            
            # Show claim text (truncated)
            claim_text = match.get('claim_text', '')
            if claim_text:
                truncated = claim_text[:200] + "..." if len(claim_text) > 200 else claim_text
                print(f"   Text: {truncated}")
        
        # Summary statistics
        total_time = time.time() - start_time
        print(f"\n" + "="*80)
        print(f"DEMO SUMMARY:")
        print(f"  Total processing time: {total_time:.3f}s")
        print(f"  Claims compared: {match_results['total_claims_compared']}")
        print(f"  Similar claims found: {len(matches)}")
        print(f"  Re-ranking applied: {match_results['rerank_applied']}")
        print(f"  User claim embedding norm: {match_results['user_claim_embedding_norm']:.3f}")
        print("="*80)


def main():
    """Main function."""
    parser = argparse.ArgumentParser(description='Demo claim-to-claim matching')
    parser.add_argument('--url', default='http://localhost:8080', help='API base URL')
    parser.add_argument('--api-key', default='change-me', help='API key')
    parser.add_argument('--claim', required=True, help='User claim text to search for')
    parser.add_argument('--no-rerank', action='store_true', help='Disable cross-encoder re-ranking')
    parser.add_argument('--log-level', default='INFO', choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'])
    
    args = parser.parse_args()
    
    # Setup logging
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # Create demo
    demo = ClaimMatchDemo(args.url, args.api_key)
    
    try:
        demo.run_demo(args.claim, rerank=not args.no_rerank)
    
    except KeyboardInterrupt:
        print("\n\nDemo interrupted by user")
        sys.exit(1)
    except Exception as e:
        logger.error(f"Demo failed: {e}")
        print(f"\n❌ Demo failed: {e}")
        sys.exit(1)


if __name__ == '__main__':
    # Example claims for testing
    example_claims = [
        "A method for detecting memory leaks in computer programs comprising the steps of monitoring memory allocation and deallocation patterns.",
        "A system for processing natural language queries comprising a neural network trained on patent documents.",
        "A device for wireless communication including an antenna array and signal processing unit for beamforming.",
        "A pharmaceutical composition comprising a therapeutic compound and a delivery vehicle for targeted drug delivery."
    ]
    
    if len(sys.argv) == 1:
        print("Claim-to-Claim Matching Demo")
        print("\nExample usage:")
        print(f"  python {sys.argv[0]} --claim \"A method for detecting memory leaks...\"")
        print("\nExample claims to try:")
        for i, claim in enumerate(example_claims, 1):
            print(f"  {i}. {claim}")
        sys.exit(0)
    
    main()
