#!/usr/bin/env python3
"""
Import FAISS indexes from compressed archives.
"""

import argparse
import hashlib
import logging
import requests
import sys
from pathlib import Path
from urllib.parse import urljoin


logger = logging.getLogger(__name__)


class IndexImporter:
    """Import FAISS indexes via API."""
    
    def __init__(self, api_base_url: str, api_key: str):
        """Initialize the importer."""
        self.api_base_url = api_base_url.rstrip('/')
        self.api_key = api_key
        
        # Setup session
        self.session = requests.Session()
        self.session.headers.update({
            'X-API-Key': api_key
        })
    
    def compute_checksum(self, file_path: Path) -> str:
        """Compute SHA-256 checksum of a file."""
        hash_sha256 = hashlib.sha256()
        with open(file_path, "rb") as f:
            for chunk in iter(lambda: f.read(4096), b""):
                hash_sha256.update(chunk)
        return hash_sha256.hexdigest()
    
    def import_shard(self, shard_id: str, file_path: Path, 
                    force_overwrite: bool = False, verify_checksum: bool = True) -> bool:
        """Import a single shard."""
        logger.info(f"Importing shard {shard_id} from {file_path}")
        
        if not file_path.exists():
            logger.error(f"File not found: {file_path}")
            return False
        
        try:
            # Compute checksum if verification is enabled
            checksum = None
            if verify_checksum:
                logger.info("Computing file checksum...")
                checksum = self.compute_checksum(file_path)
                logger.info(f"File checksum: {checksum}")
            
            # Prepare form data
            form_data = {
                'shard_id': shard_id,
                'force_overwrite': str(force_overwrite).lower()
            }
            
            if checksum:
                form_data['checksum'] = checksum
            
            # Prepare file for upload
            with open(file_path, 'rb') as f:
                files = {'file': (file_path.name, f, 'application/gzip')}
                
                url = urljoin(self.api_base_url, '/import_index')
                response = self.session.post(
                    url, 
                    data=form_data, 
                    files=files, 
                    timeout=600
                )
            
            if response.status_code == 200:
                result = response.json()
                logger.info(f"Import successful: {result}")
                return True
            else:
                logger.error(f"Import failed: {response.status_code} {response.text}")
                return False
        
        except Exception as e:
            logger.error(f"Import failed for {shard_id}: {e}")
            return False
    
    def import_multiple_shards(self, import_specs: list, force_overwrite: bool = False) -> dict:
        """Import multiple shards."""
        results = {}
        successful = 0
        
        for spec in import_specs:
            shard_id = spec['shard_id']
            file_path = spec['file_path']
            
            success = self.import_shard(shard_id, file_path, force_overwrite)
            results[shard_id] = success
            
            if success:
                successful += 1
        
        return {
            'total': len(import_specs),
            'successful': successful,
            'failed': len(import_specs) - successful,
            'results': results
        }
    
    def auto_discover_imports(self, directory: Path) -> list:
        """Auto-discover shard files in a directory."""
        import_specs = []
        
        # Look for .tar.gz files
        for file_path in directory.glob("*.tar.gz"):
            # Try to extract shard ID from filename
            filename = file_path.stem.replace('.tar', '')  # Remove .tar from .tar.gz
            
            # Common patterns: shard_export.tar.gz, US_2024_ALL_export.tar.gz, etc.
            if filename.endswith('_export'):
                shard_id = filename[:-7]  # Remove '_export'
            else:
                shard_id = filename
            
            import_specs.append({
                'shard_id': shard_id,
                'file_path': file_path
            })
        
        return import_specs


def main():
    """Main function."""
    parser = argparse.ArgumentParser(description='Import FAISS indexes')
    parser.add_argument('--url', default='http://localhost:8080', help='API base URL')
    parser.add_argument('--api-key', default='change-me', help='API key')
    parser.add_argument('--shard', help='Shard ID to import')
    parser.add_argument('--file', type=Path, help='Archive file to import')
    parser.add_argument('--directory', type=Path, help='Directory containing export files to import')
    parser.add_argument('--force', action='store_true', help='Force overwrite existing shards')
    parser.add_argument('--no-checksum', action='store_true', help='Skip checksum verification')
    parser.add_argument('--log-level', default='INFO', choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'])
    
    args = parser.parse_args()
    
    # Setup logging
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # Validate arguments
    if args.shard and args.file:
        mode = 'single'
    elif args.directory:
        mode = 'directory'
    else:
        logger.error("Must specify either (--shard and --file) or --directory")
        sys.exit(1)
    
    # Create importer
    importer = IndexImporter(args.url, args.api_key)
    
    try:
        if mode == 'single':
            # Import single shard
            success = importer.import_shard(
                shard_id=args.shard,
                file_path=args.file,
                force_overwrite=args.force,
                verify_checksum=not args.no_checksum
            )
            
            if success:
                print(f"✓ Successfully imported shard: {args.shard}")
            else:
                print(f"✗ Failed to import shard: {args.shard}")
                sys.exit(1)
        
        elif mode == 'directory':
            # Auto-discover and import multiple shards
            import_specs = importer.auto_discover_imports(args.directory)
            
            if not import_specs:
                logger.error(f"No import files found in {args.directory}")
                sys.exit(1)
            
            logger.info(f"Found {len(import_specs)} files to import:")
            for spec in import_specs:
                logger.info(f"  {spec['shard_id']} <- {spec['file_path']}")
            
            results = importer.import_multiple_shards(import_specs, args.force)
            
            print(f"Import Summary:")
            print(f"  Total files: {results['total']}")
            print(f"  Successful: {results['successful']}")
            print(f"  Failed: {results['failed']}")
            
            print(f"\nDetailed Results:")
            for shard_id, success in results['results'].items():
                status = "✓" if success else "✗"
                print(f"  {status} {shard_id}")
            
            if results['failed'] > 0:
                sys.exit(1)
    
    except KeyboardInterrupt:
        logger.info("Import interrupted by user")
        sys.exit(1)
    except Exception as e:
        logger.error(f"Import failed: {e}")
        sys.exit(1)


if __name__ == '__main__':
    main()
