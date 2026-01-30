#!/usr/bin/env python3
"""
Optimized patent TSV ingestion script.

Only stores essential fields to reduce docstore size significantly.
Creates invention summary from summary_text + cpc_group + foreign_priority.
"""

import argparse
import csv
import logging
import requests
import sys
import time
from pathlib import Path
from typing import List, Dict, Any, Optional
from urllib.parse import urljoin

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


class OptimizedPatentIngestor:
    """Ingest patent data with minimal storage footprint."""
    
    def __init__(self, api_base_url: str, api_key: str, batch_size: int = 2000):
        """Initialize the ingestor."""
        self.api_base_url = api_base_url.rstrip('/')
        self.api_key = api_key
        self.batch_size = batch_size
        
        # Statistics
        self.stats = {
            'rows_processed': 0,
            'documents_created': 0,
            'documents_uploaded': 0,
            'errors': 0,
            'batches_sent': 0
        }
        
        # Setup session for persistent connections
        self.session = requests.Session()
        self.session.headers.update({
            'X-API-Key': api_key,
            'Content-Type': 'application/json'
        })
    
    def _create_document_id(self, patent_id: str, doc_type: str, index: int = 0) -> str:
        """Create a unique document ID."""
        if index > 0:
            return f"{patent_id}:{doc_type}-{index:02d}"
        else:
            return f"{patent_id}:{doc_type}"
    
    def _create_invention_summary(self, summary_text: str, cpc_groups: List[str], 
                                 foreign_priority: str, patent_title: str) -> str:
        """Create a concise invention summary from multiple fields."""
        summary_parts = []
        
        # Add patent title if available
        if patent_title and patent_title.strip():
            summary_parts.append(f"Title: {patent_title.strip()}")
        
        # Add summary text (truncated to 500 chars)
        if summary_text and summary_text.strip():
            summary_text_clean = summary_text.strip()[:500]
            if len(summary_text.strip()) > 500:
                summary_text_clean += "..."
            summary_parts.append(f"Summary: {summary_text_clean}")
        
        # Add CPC groups (top 3 most specific)
        if cpc_groups:
            # Sort by specificity (more specific = longer codes)
            sorted_cpc = sorted(cpc_groups, key=len, reverse=True)[:3]
            cpc_str = ", ".join(sorted_cpc)
            summary_parts.append(f"CPC: {cpc_str}")
        
        # Add foreign priority if available
        if foreign_priority and foreign_priority.strip():
            summary_parts.append(f"Priority: {foreign_priority.strip()}")
        
        return " | ".join(summary_parts) if summary_parts else "No summary available"
    
    def _process_claims(self, patent_id: str, claim_text: str) -> List[DocumentIn]:
        """Process claim text and create individual claim documents."""
        if not claim_text:
            return []
        
        claim_text = claim_text.strip()
        if not claim_text:
            return []
        
        documents = []
        
        # Split claims
        claims = split_claims(claim_text)
        
        for i, claim in enumerate(claims):
            if not claim.strip():
                continue
            
            # Classify claim type
            claim_type = classify_claim_type(claim)
            
            # Create document ID
            doc_id = self._create_document_id(patent_id, claim_type, i + 1)
            
            # Create document
            doc = DocumentIn(
                id=doc_id,
                patent_id=patent_id,
                jurisdiction=extract_jurisdiction_from_patent_id(patent_id),
                text_type=claim_type,
                text=claim.strip()
            )
            
            documents.append(doc)
        
        return documents
    
    def _process_row(self, row: Dict[str, str]) -> List[DocumentIn]:
        """Process a single TSV row and create essential documents only."""
        try:
            # Extract and normalize patent ID
            patent_id = normalize_patent_id(row.get('patent_id', ''))
            if not patent_id:
                logger.warning(f"Row missing patent_id: {row}")
                return []
            
            jurisdiction = extract_jurisdiction_from_patent_id(patent_id)
            documents = []
            
            # Extract essential fields
            filing_date = row.get('filing_date')
            patent_date = row.get('patent_date')
            cpc_groups = safe_json_loads(row.get('cpc_group'))
            ipc_groups = safe_json_loads(row.get('ipc_group'))
            
            # Extract TSV fields
            patent_type = row.get('patent_type')
            withdrawn = row.get('withdrawn')
            foreign_priority = row.get('foreign_priority')
            inventor = row.get('inventor')
            application_id = row.get('application_id')
            patent_title = (row.get('patent_title') or '').strip()
            summary_text = row.get('summary_text')
            
            # Create invention summary
            invention_summary = self._create_invention_summary(
                summary_text, cpc_groups, foreign_priority, patent_title
            )
            
            # Create minimal metadata (only for fields that don't have dedicated columns)
            metadata = {}
            
            # Process patent title (only if not empty)
            if patent_title:
                doc = DocumentIn(
                    id=self._create_document_id(patent_id, 'title'),
                    patent_id=patent_id,
                    jurisdiction=jurisdiction,
                    text_type='title',
                    text=patent_title,
                    cpc_group=cpc_groups,
                    ipc_group=ipc_groups,
                    filing_date=filing_date,
                    patent_date=patent_date,
                    metadata=metadata,
                    # Essential TSV fields
                    patent_type=patent_type,
                    patent_title=patent_title,
                    withdrawn=withdrawn,
                    application_id=application_id,
                    foreign_priority=foreign_priority,
                    inventor=inventor,
                    invention_summary=invention_summary
                )
                documents.append(doc)
            
            # Process abstract (only if not empty)
            abstract = (row.get('patent_abstract') or '').strip()
            if abstract:
                doc = DocumentIn(
                    id=self._create_document_id(patent_id, 'abstract'),
                    patent_id=patent_id,
                    jurisdiction=jurisdiction,
                    text_type='abstract',
                    text=abstract,
                    cpc_group=cpc_groups,
                    ipc_group=ipc_groups,
                    filing_date=filing_date,
                    patent_date=patent_date,
                    metadata=metadata,
                    # Essential TSV fields
                    patent_type=patent_type,
                    patent_title=patent_title,
                    withdrawn=withdrawn,
                    application_id=application_id,
                    foreign_priority=foreign_priority,
                    inventor=inventor,
                    invention_summary=invention_summary
                )
                documents.append(doc)
            
            # Process claims (split into individual claims)
            claim_text = (row.get('claim_text') or '').strip()
            if claim_text:
                claim_docs = self._process_claims(patent_id, claim_text)
                
                # Add common fields to claim documents
                for claim_doc in claim_docs:
                    claim_doc.cpc_group = cpc_groups
                    claim_doc.ipc_group = ipc_groups
                    claim_doc.filing_date = filing_date
                    claim_doc.patent_date = patent_date
                    claim_doc.metadata = metadata
                    # Essential TSV fields
                    claim_doc.patent_type = patent_type
                    claim_doc.patent_title = patent_title
                    claim_doc.withdrawn = withdrawn
                    claim_doc.application_id = application_id
                    claim_doc.foreign_priority = foreign_priority
                    claim_doc.inventor = inventor
                    claim_doc.invention_summary = invention_summary
                
                documents.extend(claim_docs)
            
            self.stats['documents_created'] += len(documents)
            return documents
        
        except Exception as e:
            logger.error(f"Error processing row for patent {row.get('patent_id', 'unknown')}: {e}")
            self.stats['errors'] += 1
            return []
    
    def _upload_batch(self, documents: List[DocumentIn], shard_id: Optional[str] = None) -> bool:
        """Upload a batch of documents to the API."""
        try:
            # Prepare batch request
            batch_data = {
                'documents': [doc.model_dump() for doc in documents],
                'shard_id': shard_id
            }
            
            # Send request
            url = urljoin(self.api_base_url, '/upsert_batch')
            response = self.session.post(url, json=batch_data, timeout=60)
            
            if response.status_code == 200:
                result = response.json()
                self.stats['documents_uploaded'] += len(documents)
                self.stats['batches_sent'] += 1
                logger.info(f"Batch uploaded: {len(documents)} documents")
                return True
            else:
                logger.error(f"Batch upload failed: {response.status_code} - {response.text}")
                return False
        
        except Exception as e:
            logger.error(f"Batch upload error: {e}")
            return False
    
    def ingest_file(self, file_path: Path, shard_id: Optional[str] = None, 
                   max_rows: Optional[int] = None, dry_run: bool = False) -> Dict[str, Any]:
        """Ingest patent data from TSV file."""
        logger.info(f"Starting ingestion of {file_path}")
        
        if dry_run:
            logger.info("DRY RUN MODE - no data will be uploaded")
        
        start_time = time.time()
        
        try:
            with open(file_path, 'r', encoding='utf-8') as file:
                # Read TSV with proper dialect
                reader = csv.DictReader(file, delimiter='\t')
                
                batch = []
                row_count = 0
                
                for row in reader:
                    row_count += 1
                    
                    # Check max_rows limit
                    if max_rows and row_count > max_rows:
                        logger.info(f"Reached max_rows limit: {max_rows}")
                        break
                    
                    # Process row
                    documents = self._process_row(row)
                    batch.extend(documents)
                    
                    # Upload batch when full
                    if len(batch) >= self.batch_size:
                        if not dry_run:
                            self._upload_batch(batch, shard_id)
                        batch = []
                    
                    self.stats['rows_processed'] += 1
                    
                    # Progress logging
                    if row_count % 10000 == 0:
                        logger.info(f"Processed {row_count} rows, created {self.stats['documents_created']} documents")
                
                # Upload final batch
                if batch:
                    if dry_run:
                        logger.info(f"DRY RUN: Would upload final batch of {len(batch)} documents")
                    else:
                        self._upload_batch(batch, shard_id)
        
        except Exception as e:
            logger.error(f"File ingestion error: {e}")
            self.stats['errors'] += 1
        
        # Calculate duration
        duration = time.time() - start_time
        self.stats['duration_seconds'] = duration
        
        if self.stats['rows_processed'] > 0:
            self.stats['rows_per_second'] = self.stats['rows_processed'] / duration
        
        logger.info(f"Ingestion completed in {duration:.1f}s")
        logger.info(f"Stats: {self.stats}")
        
        return self.stats


def main():
    """Main function."""
    parser = argparse.ArgumentParser(description='Ingest patent TSV data (optimized)')
    parser.add_argument('--file', type=Path, required=True, help='Path to TSV file')
    parser.add_argument('--url', default='http://localhost:8080', help='API base URL')
    parser.add_argument('--api-key', default='change-me', help='API key')
    parser.add_argument('--batch-size', type=int, default=2000, help='Batch size for uploads')
    parser.add_argument('--shard', help='Target shard ID (auto-determined if not specified)')
    parser.add_argument('--max-rows', type=int, help='Maximum rows to process (for testing)')
    parser.add_argument('--dry-run', action='store_true', help='Process but do not upload')
    parser.add_argument('--log-level', default='INFO', choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'])
    
    args = parser.parse_args()
    
    # Setup logging
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # Validate file exists
    if not args.file.exists():
        logger.error(f"File not found: {args.file}")
        sys.exit(1)
    
    # Create ingestor
    ingestor = OptimizedPatentIngestor(
        api_base_url=args.url,
        api_key=args.api_key,
        batch_size=args.batch_size
    )
    
    # Run ingestion
    try:
        stats = ingestor.ingest_file(
            file_path=args.file,
            shard_id=args.shard,
            max_rows=args.max_rows,
            dry_run=args.dry_run
        )
        
        # Print summary
        print("\nIngestion Summary:")
        print(f"Rows processed: {stats['rows_processed']}")
        print(f"Documents created: {stats['documents_created']}")
        print(f"Documents uploaded: {stats['documents_uploaded']}")
        print(f"Batches sent: {stats['batches_sent']}")
        print(f"Errors: {stats['errors']}")
        print(f"Duration: {stats['duration_seconds']:.1f}s")
        if stats['rows_per_second'] > 0:
            print(f"Rate: {stats['rows_per_second']:.1f} rows/sec")
        
        if args.dry_run:
            print("\n⚠️  DRY RUN MODE - No data was actually uploaded")
        
    except KeyboardInterrupt:
        logger.info("Ingestion interrupted by user")
        sys.exit(1)
    except Exception as e:
        logger.error(f"Unexpected error: {e}")
        sys.exit(1)


if __name__ == '__main__':
    main()
