#!/usr/bin/env python3
"""
Export FAISS indexes as compressed archives.
"""

import argparse
import logging
import requests
import sys
from pathlib import Path
from urllib.parse import urljoin


logger = logging.getLogger(__name__)


class IndexExporter:
    """Export FAISS indexes via API."""
    
    def __init__(self, api_base_url: str, api_key: str):
        """Initialize the exporter."""
        self.api_base_url = api_base_url.rstrip('/')
        self.api_key = api_key
        
        # Setup session
        self.session = requests.Session()
        self.session.headers.update({
            'X-API-Key': api_key
        })
    
    def get_available_shards(self) -> list:
        """Get list of available shards."""
        try:
            url = urljoin(self.api_base_url, '/shards')
            response = self.session.get(url, timeout=30)
            
            if response.status_code == 200:
                data = response.json()
                return [shard['shard_id'] for shard in data.get('shards', []) 
                       if shard.get('is_available', False)]
            else:
                logger.error(f"Failed to get shard list: {response.status_code} {response.text}")
                return []
        
        except Exception as e:
            logger.error(f"Failed to get shard list: {e}")
            return []
    
    def export_shard(self, shard_id: str, output_dir: Path) -> bool:
        """Export a single shard."""
        logger.info(f"Exporting shard: {shard_id}")
        
        try:
            url = urljoin(self.api_base_url, f'/export_index?shard={shard_id}')
            response = self.session.get(url, timeout=600, stream=True)
            
            if response.status_code == 200:
                # Get filename from content-disposition header or create one
                filename = f"{shard_id}_export.tar.gz"
                content_disposition = response.headers.get('content-disposition', '')
                if 'filename=' in content_disposition:
                    filename = content_disposition.split('filename=')[1].strip('"')
                
                output_path = output_dir / filename
                
                # Download file
                with open(output_path, 'wb') as f:
                    for chunk in response.iter_content(chunk_size=8192):
                        f.write(chunk)
                
                file_size = output_path.stat().st_size / (1024 * 1024)  # MB
                logger.info(f"Exported {shard_id} to {output_path} ({file_size:.1f}MB)")
                return True
            
            else:
                logger.error(f"Export failed for {shard_id}: {response.status_code} {response.text}")
                return False
        
        except Exception as e:
            logger.error(f"Export failed for {shard_id}: {e}")
            return False
    
    def export_all_shards(self, output_dir: Path) -> dict:
        """Export all available shards."""
        shards = self.get_available_shards()
        
        if not shards:
            logger.warning("No shards available for export")
            return {'total': 0, 'successful': 0, 'failed': 0, 'results': {}}
        
        logger.info(f"Exporting {len(shards)} shards: {shards}")
        
        results = {}
        successful = 0
        
        for shard_id in shards:
            success = self.export_shard(shard_id, output_dir)
            results[shard_id] = success
            if success:
                successful += 1
        
        return {
            'total': len(shards),
            'successful': successful,
            'failed': len(shards) - successful,
            'results': results
        }


def main():
    """Main function."""
    parser = argparse.ArgumentParser(description='Export FAISS indexes')
    parser.add_argument('--url', default='http://localhost:8080', help='API base URL')
    parser.add_argument('--api-key', default='change-me', help='API key')
    parser.add_argument('--shard', help='Specific shard ID to export')
    parser.add_argument('--all', action='store_true', help='Export all available shards')
    parser.add_argument('--output-dir', type=Path, default=Path('./exports'), 
                       help='Output directory for exported files')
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
    
    # Create output directory
    args.output_dir.mkdir(parents=True, exist_ok=True)
    
    # Create exporter
    exporter = IndexExporter(args.url, args.api_key)
    
    try:
        if args.shard:
            # Export specific shard
            success = exporter.export_shard(args.shard, args.output_dir)
            
            if success:
                print(f"✓ Successfully exported shard: {args.shard}")
            else:
                print(f"✗ Failed to export shard: {args.shard}")
                sys.exit(1)
        
        elif args.all:
            # Export all shards
            results = exporter.export_all_shards(args.output_dir)
            
            print(f"Export Summary:")
            print(f"  Total shards: {results['total']}")
            print(f"  Successful: {results['successful']}")
            print(f"  Failed: {results['failed']}")
            
            print(f"\nDetailed Results:")
            for shard_id, success in results['results'].items():
                status = "✓" if success else "✗"
                print(f"  {status} {shard_id}")
            
            if results['failed'] > 0:
                sys.exit(1)
    
    except KeyboardInterrupt:
        logger.info("Export interrupted by user")
        sys.exit(1)
    except Exception as e:
        logger.error(f"Export failed: {e}")
        sys.exit(1)


if __name__ == '__main__':
    main()
