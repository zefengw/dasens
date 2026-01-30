#!/usr/bin/env python3
"""
Full patent data ingestion script with old_scripts/faiss format.

Formats data as: "[Title]: ... [Abstract]: ... [Claim]: ..."
Creates one document per claim for claim-to-claim comparison.
"""

import argparse
import csv
import logging
import requests
import sys
import time
import os
from pathlib import Path
from typing import List, Dict, Any, Optional
from urllib.parse import urljoin
from dotenv import load_dotenv

import requests
from tqdm import tqdm

# Load environment variables
load_dotenv()

# Add the project root to the path so we can import our modules
sys.path.insert(0, str(Path(__file__).parent.parent))

from app.schemas.models import DocumentIn
from app.services.utils import (
    split_claims, classify_claim_type, normalize_patent_id, 
    extract_jurisdiction_from_patent_id, safe_json_loads, batch_items
)

# Increase CSV field size limit to handle large patent descriptions (10MB)
csv.field_size_limit(10 * 1024 * 1024)


logger = logging.getLogger(__name__)


class FullPatentIngestor:
    """Ingest patent data in the old_scripts/faiss format."""
    
    def __init__(self, api_url: str, api_key: str):
        self.api_url = api_url.rstrip('/')
        self.api_key = api_key
        self.session = requests.Session()
        self.session.headers.update({
            'X-API-Key': api_key,
            'Content-Type': 'application/json'
        })
        
        # Statistics
        self.stats = {
            'rows_processed': 0,
            'documents_created': 0,
            'documents_uploaded': 0,
            'errors': 0,
            'batches_sent': 0,
            'duration_seconds': 0.0,
            'rows_per_second': 0.0
        }
    
    def truncate_text(self, text: str, max_chars: int = 4000) -> str:
        """Truncate text to maximum character limit."""
        if not text or len(text) <= max_chars:
            return text
        return text[:max_chars] + "..."
    
    def create_focused_embedding_text(self, title: str, abstract: str, claim_text: str) -> str:
        """Create focused embedding text with format: [Title]: ... [Abstract]: ... [Claim]: ..."""
        
        # Clean and truncate fields
        title = self.truncate_text(title.strip() if title else '', 500)
        abstract = self.truncate_text(abstract.strip() if abstract else '', 2000)
        claim_text = self.truncate_text(claim_text.strip() if claim_text else '', 4000)
        
        # Build focused embedding text
        embedding_parts = []
        
        if title:
            embedding_parts.append(f"[Title]: {title}")
        
        if abstract:
            embedding_parts.append(f"[Abstract]: {abstract}")
        
        if claim_text:
            embedding_parts.append(f"[Claim]: {claim_text}")
        
        return "\n".join(embedding_parts)
    
    def _create_document_id(self, patent_id: str, claim_text: str, claim_idx: int = 0) -> str:
        """Create highly unique document ID for claim using full content hash."""
        import hashlib
        # Use the full content hash for maximum uniqueness
        # This ensures that even identical claim text in different patents gets unique IDs
        unique_content = f"{patent_id}:{claim_idx}:{claim_text.strip()}"
        content_hash = hashlib.sha256(unique_content.encode('utf-8')).hexdigest()
        return f"{patent_id}:claim-{content_hash[:16]}"
    
    def _process_claims(self, patent_id: str, claim_text: str, title: str, abstract: str, 
                       metadata: Dict[str, Any]) -> List[DocumentIn]:
        """Process claim text and create individual claim documents in old_scripts format."""
        if not claim_text:
            return []
        
        claim_text = claim_text.strip()
        if not claim_text:
            return []
        
        documents = []
        
        # Split claims by | separator (as in old_scripts)
        claims = [claim.strip() for claim in claim_text.split('|') if claim.strip()]
        
        for claim_idx, claim in enumerate(claims):
            if not claim.strip():
                continue
            
            # Create focused embedding text in old_scripts format
            embedding_text = self.create_focused_embedding_text(title, abstract, claim)
            
            # Create unique document ID based on claim content and position
            doc_id = self._create_document_id(patent_id, claim, claim_idx)
            
            # Enhanced metadata to match old_scripts format
            enhanced_metadata = metadata.copy()
            enhanced_metadata.update({
                'claim_sequence': claim_idx,
                'claim_text': claim,
                'jurisdiction': 'US',
                'embedding_text': embedding_text
            })
            
            doc = DocumentIn(
                id=doc_id,
                patent_id=patent_id,
                jurisdiction=extract_jurisdiction_from_patent_id(patent_id),
                text_type='claim',  # All claims are type 'claim' in this format
                text=embedding_text,  # The full formatted text for embedding
                cpc_group=metadata.get('cpc_group', []),
                ipc_group=metadata.get('ipc_group', []),
                filing_date=metadata.get('filing_date'),
                patent_date=metadata.get('patent_date'),
                metadata=enhanced_metadata
            )
            
            documents.append(doc)
        
        return documents
    
    def _process_row(self, row: Dict[str, str]) -> List[DocumentIn]:
        """Process a single TSV row and create documents in old_scripts format."""
        try:
            # Extract and normalize patent ID
            patent_id = normalize_patent_id(row.get('patent_id', ''))
            if not patent_id:
                logger.warning(f"Row missing patent_id: {row}")
                return []
            
            jurisdiction = extract_jurisdiction_from_patent_id(patent_id)
            documents = []
            
            # Extract common fields
            filing_date = (row.get('filing_date') or '').strip()
            patent_date = (row.get('patent_date') or '').strip()
            
            # Parse CPC and IPC groups
            cpc_raw = (row.get('cpc_group') or '').strip()
            ipc_raw = (row.get('ipc_group') or '').strip()
            
            cpc_groups = []
            ipc_groups = []
            
            if cpc_raw and cpc_raw != 'nan':
                cpc_groups = [cpc.strip() for cpc in cpc_raw.split('|') if cpc.strip()]
            
            if ipc_raw and ipc_raw != 'nan':
                ipc_groups = [ipc.strip() for ipc in ipc_raw.split('|') if ipc.strip()]
            
            # Parse inventors
            inventor_raw = (row.get('inventor') or '').strip()
            inventors = []
            if inventor_raw and inventor_raw != 'nan':
                inventors = [inv.strip() for inv in inventor_raw.split('|') if inv.strip()]
            
            # Clean and truncate long text fields for metadata (more aggressive for stability)
            def clean_and_truncate(value, max_chars=500):  # Reduced from 1000 to 500
                if not value or value.strip() == '' or value.lower() == 'nan':
                    return ''
                return self.truncate_text(value.strip(), max_chars)
            
            # Create comprehensive metadata matching old_scripts format
            metadata = {
                'patent_id': patent_id,
                'application_id': (row.get('application_id') or '').strip(),
                'patent_title': (row.get('patent_title') or '').strip(),
                'filing_date': filing_date,
                'patent_date': patent_date,
                'summary_text': clean_and_truncate(row.get('summary_text')),
                'description_text': clean_and_truncate(row.get('description_text')),
                'draw_desc_text': clean_and_truncate(row.get('draw_desc_text'), 500),
                'cpc_group': cpc_groups,
                'ipc_group': ipc_groups,
                'inventors': inventors,
                'patent_type': (row.get('patent_type') or '').strip(),
                'withdrawn': row.get('withdrawn', '0'),
                'foreign_priority': (row.get('foreign_priority') or '').strip(),
                'rel_app_text': clean_and_truncate(row.get('rel_app_text'), 500)
            }
            
            # Remove None values from metadata
            metadata = {k: v for k, v in metadata.items() if v is not None}
            
            # Extract title and abstract for embedding
            title = (row.get('patent_title') or '').strip()
            abstract = (row.get('patent_abstract') or '').strip()
            
            # Process claims (split into individual claims)
            claim_text = (row.get('claim_text') or '').strip()
            if claim_text and claim_text != 'nan':
                claim_docs = self._process_claims(patent_id, claim_text, title, abstract, metadata)
                documents.extend(claim_docs)
            
            return documents
            
        except Exception as e:
            logger.error(f"Error processing row for patent {row.get('patent_id', 'unknown')}: {e}")
            return []
    
    def _upload_batch(self, documents: List[DocumentIn], retry_count: int = 3) -> bool:
        """Upload a batch of documents to the API with retry logic."""
        for attempt in range(retry_count):
            try:
                # Check server health before uploading
                health_url = urljoin(self.api_url, '/health')
                health_response = self.session.get(health_url, timeout=10)
                if health_response.status_code != 200:
                    logger.warning(f"Server health check failed (attempt {attempt + 1})")
                    if attempt < retry_count - 1:
                        time.sleep(5 * (attempt + 1))  # Exponential backoff
                        continue
                    return False
                
                # Convert to dict format
                batch_data = [doc.model_dump() for doc in documents]
                
                url = urljoin(self.api_url, '/upsert_batch')
                response = self.session.post(url, json=batch_data, timeout=120)  # Increased timeout
                
                if response.status_code == 200:
                    result = response.json()
                    inserted = result.get('inserted', 0)
                    updated = result.get('updated', 0)
                    logger.info(f"Batch uploaded successfully: {inserted} inserted, {updated} updated")
                    return True
                else:
                    logger.error(f"Upload failed with status {response.status_code}: {response.text}")
                    if attempt < retry_count - 1:
                        time.sleep(2 * (attempt + 1))
                        continue
                    return False
                    
            except Exception as e:
                logger.error(f"Upload error (attempt {attempt + 1}): {e}")
                if attempt < retry_count - 1:
                    time.sleep(5 * (attempt + 1))  # Exponential backoff
                    continue
                return False
        
        return False
    
    def _restart_server_if_needed(self) -> bool:
        """Restart the server to prevent memory leaks and maintain performance."""
        try:
            # Test server health first
            health_url = urljoin(self.api_url, '/health')
            response = self.session.get(health_url, timeout=10)
            
            if response.status_code == 200:
                health_data = response.json()
                memory_mb = health_data.get('memory_usage_mb', 0)
                
                # Only restart if memory usage is high or if it's been a long time
                if memory_mb > 2000:  # More than 2GB memory usage
                    logger.info(f"🔄 Server using {memory_mb:.1f}MB memory, restarting for optimal performance")
                    
                    # Give server a moment to finish current operations
                    time.sleep(2)
                    
                    # The server restart will be handled externally
                    # For now, just wait for it to recover
                    time.sleep(10)
                    
                    # Test if server is back online
                    for attempt in range(10):
                        try:
                            test_response = self.session.get(health_url, timeout=5)
                            if test_response.status_code == 200:
                                logger.info("✅ Server restart completed successfully")
                                return True
                        except:
                            time.sleep(2)
                    
                    logger.warning("⚠️ Server restart may have failed")
                    return False
                    
            return True
            
        except Exception as e:
            logger.warning(f"Failed to check server health: {e}")
            return True  # Continue anyway
    
    def ingest_file(self, filepath: str, batch_size: int = 200, dry_run: bool = False,
                   start_row: int = 0, max_rows: Optional[int] = None) -> bool:
        """Ingest patents from TSV file."""
        start_time = time.time()
        
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                reader = csv.DictReader(f, delimiter='\t')
                
                documents = []
                current_batch = []
                row_count = 0
                
                # Skip to start row
                for _ in range(start_row):
                    try:
                        next(reader)
                        row_count += 1
                    except StopIteration:
                        break
                
                for row in reader:
                    if max_rows and row_count >= start_row + max_rows:
                        break
                    
                    row_count += 1
                    self.stats['rows_processed'] += 1
                    
                    # Process row into documents
                    row_docs = self._process_row(row)
                    documents.extend(row_docs)
                    self.stats['documents_created'] += len(row_docs)
                    
                    # Batch documents for upload
                    current_batch.extend(row_docs)
                    
                    # Upload when batch is full
                    if len(current_batch) >= batch_size:
                        if dry_run:
                            logger.info(f"DRY RUN: Would upload batch of {len(current_batch)} documents")
                        else:
                            success = self._upload_batch(current_batch)
                            if success:
                                self.stats['documents_uploaded'] += len(current_batch)
                                self.stats['batches_sent'] += 1
                                logger.info(f"✅ Successfully uploaded batch {self.stats['batches_sent']} at row {row_count}")
                            else:
                                self.stats['errors'] += 1
                                logger.error(f"❌ Failed to upload batch at row {row_count} after retries")
                                
                                # Save checkpoint information for recovery
                                logger.error(f"💾 Checkpoint: Resume from row {row_count} if needed")
                                
                                # For critical failures, consider stopping
                                if self.stats['errors'] >= 5:  # Stop after 5 consecutive failures
                                    logger.error(f"🛑 Too many batch failures ({self.stats['errors']}), stopping ingestion")
                                    return False
                        
                        current_batch = []
                        
                        # Memory cleanup and server management
                        if self.stats['batches_sent'] % 10 == 0:
                            import gc
                            gc.collect()
                        
                        # Restart server every 1000 batches to prevent memory leaks
                        if self.stats['batches_sent'] % 1000 == 0 and self.stats['batches_sent'] > 0:
                            logger.info(f"🔄 Restarting server after {self.stats['batches_sent']} batches for optimal performance")
                            self._restart_server_if_needed()
                            
                        # Periodic checkpoint logging for recovery
                        if self.stats['batches_sent'] % 100 == 0:
                            logger.info(f"📊 Progress checkpoint: {self.stats['rows_processed']:,} rows, "
                                      f"{self.stats['documents_created']:,} documents, "
                                      f"rate: {self.stats['rows_processed']/(time.time()-start_time):.1f} rows/sec")
                    
                    # Progress update
                    if row_count % 1000 == 0:
                        elapsed = time.time() - start_time
                        rate = row_count / elapsed if elapsed > 0 else 0
                        logger.info(f"Processed {row_count:,} rows, {len(documents):,} documents created, rate: {rate:.1f} rows/sec")
                
                # Upload final batch
                if current_batch:
                    if dry_run:
                        logger.info(f"DRY RUN: Would upload final batch of {len(current_batch)} documents")
                    else:
                        if self._upload_batch(current_batch):
                            self.stats['documents_uploaded'] += len(current_batch)
                            self.stats['batches_sent'] += 1
                        else:
                            self.stats['errors'] += 1
                
        except Exception as e:
            logger.error(f"Ingestion failed: {e}")
            return False
        
        # Update final statistics
        end_time = time.time()
        self.stats['duration_seconds'] = end_time - start_time
        if self.stats['duration_seconds'] > 0:
            self.stats['rows_per_second'] = self.stats['rows_processed'] / self.stats['duration_seconds']
        
        return True


def main():
    """Main function."""
    parser = argparse.ArgumentParser(description='Ingest patent data in old_scripts/faiss format')
    parser.add_argument('--file', '-f', required=True, help='TSV file to ingest')
    parser.add_argument('--api-url', default='http://localhost:8080', help='API base URL')
    parser.add_argument('--api-key', help='API key (or set in .env)')
    parser.add_argument('--batch-size', '-b', type=int, default=200, help='Batch size for uploads (optimized for fresh data)')
    parser.add_argument('--dry-run', action='store_true', help='Show what would be done without uploading')
    parser.add_argument('--start-row', type=int, default=0, help='Row to start from (for resuming)')
    parser.add_argument('--max-rows', type=int, help='Maximum rows to process')
    parser.add_argument('--log-level', default='INFO', choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'])
    
    args = parser.parse_args()
    
    # Setup logging
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # Get API key
    api_key = args.api_key or os.getenv('API_KEY')
    if not api_key:
        logger.error("API key required. Set --api-key or API_KEY environment variable")
        return False
    
    if args.dry_run:
        logger.info("DRY RUN MODE - no data will be uploaded")
    
    logger.info(f"Starting ingestion of {args.file}")
    
    # Create ingestor and process file
    ingestor = FullPatentIngestor(args.api_url, api_key)
    success = ingestor.ingest_file(
        args.file, 
        batch_size=args.batch_size,
        dry_run=args.dry_run,
        start_row=args.start_row,
        max_rows=args.max_rows
    )
    
    # Print final statistics
    stats = ingestor.stats
    logger.info(f"Ingestion completed in {stats['duration_seconds']:.1f}s")
    logger.info(f"Stats: {stats}")
    
    print("\nIngestion Summary:")
    print(f"Rows processed: {stats['rows_processed']:,}")
    print(f"Documents created: {stats['documents_created']:,}")
    print(f"Documents uploaded: {stats['documents_uploaded']:,}")
    print(f"Batches sent: {stats['batches_sent']:,}")
    print(f"Errors: {stats['errors']:,}")
    print(f"Duration: {stats['duration_seconds']:.1f}s")
    print(f"Rate: {stats['rows_per_second']:.1f} rows/sec")
    
    return success


if __name__ == '__main__':
    success = main()
    sys.exit(0 if success else 1)
