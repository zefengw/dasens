"""SQLite document store for patent data."""

import sqlite3
import logging
import json
from typing import List, Dict, Any, Optional, Tuple
from pathlib import Path
from contextlib import contextmanager

from app.config import Config
from app.schemas.models import DocumentIn, DocumentOut
from app.services.utils import safe_json_dumps, safe_json_loads, Timer


logger = logging.getLogger(__name__)


class DocStore:
    """SQLite-based document store for patent documents."""
    
    def __init__(self, db_path: Optional[Path] = None):
        """Initialize the document store."""
        self.db_path = db_path or Config.DOCSTORE_PATH
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize_db()
    
    def _initialize_db(self) -> None:
        """Initialize database schema."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            
            # Create documents table with essential fields only
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS documents (
                    id TEXT PRIMARY KEY,
                    patent_id TEXT NOT NULL,
                    jurisdiction TEXT,
                    text_type TEXT NOT NULL,
                    text TEXT NOT NULL,
                    cpc_group TEXT,
                    ipc_group TEXT,
                    filing_date TEXT,
                    patent_date TEXT,
                    metadata TEXT,
                    -- Essential TSV fields only --
                    patent_type TEXT,
                    patent_title TEXT,
                    withdrawn TEXT,
                    application_id TEXT,
                    foreign_priority TEXT,
                    inventor TEXT,
                    -- Invention summary (computed from summary_text + cpc_group + foreign_priority) --
                    invention_summary TEXT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)
            
            # Create vector mappings table for FAISS index alignment
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS vector_mappings (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    document_id TEXT NOT NULL,
                    vector_id INTEGER NOT NULL,
                    shard_id TEXT NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    UNIQUE(document_id, vector_id, shard_id)
                )
            """)
            
            # Create indexes for vector mappings
            cursor.execute("""
                CREATE INDEX IF NOT EXISTS idx_vector_mappings_doc_id 
                ON vector_mappings(document_id)
            """)
            cursor.execute("""
                CREATE INDEX IF NOT EXISTS idx_vector_mappings_vector_id 
                ON vector_mappings(vector_id)
            """)
            cursor.execute("""
                CREATE INDEX IF NOT EXISTS idx_vector_mappings_shard_id 
                ON vector_mappings(shard_id)
            """)
            
            # Create indexes for common queries
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_docs_patent ON documents(patent_id)")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_docs_type ON documents(text_type)")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_docs_jur_dt ON documents(jurisdiction, patent_date)")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_docs_cpc ON documents(cpc_group)")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_docs_filing ON documents(filing_date)")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_docs_patent_type ON documents(patent_type)")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_docs_withdrawn ON documents(withdrawn)")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_docs_application_id ON documents(application_id)")
            
            # Add new columns to existing table if they don't exist
            cursor.execute("PRAGMA table_info(documents)")
            existing_columns = {row[1] for row in cursor.fetchall()}
            
            new_columns = [
                ('patent_type', 'TEXT'),
                ('patent_title', 'TEXT'),
                ('withdrawn', 'TEXT'),
                ('application_id', 'TEXT'),
                ('foreign_priority', 'TEXT'),
                ('inventor', 'TEXT'),
                ('invention_summary', 'TEXT')
            ]
            
            for col_name, col_type in new_columns:
                if col_name not in existing_columns:
                    cursor.execute(f"ALTER TABLE documents ADD COLUMN {col_name} {col_type}")
                    logger.info(f"Added column {col_name} to documents table")
            
            # Create vector mapping table for FAISS integration
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS vector_mappings (
                    document_id TEXT PRIMARY KEY,
                    vector_id INTEGER NOT NULL,
                    shard_id TEXT NOT NULL,
                    embedding_hash TEXT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (document_id) REFERENCES documents(id)
                )
            """)
            
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_vector_shard ON vector_mappings(shard_id)")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_vector_id ON vector_mappings(vector_id)")
            
            conn.commit()
    
    @contextmanager
    def _get_connection(self):
        """Get database connection with context management and performance optimizations."""
        conn = sqlite3.connect(str(self.db_path), timeout=60.0)  # Increased timeout
        try:
            conn.row_factory = sqlite3.Row  # Enable dict-like access
            
            # Performance optimizations for large-scale operations
            conn.execute("PRAGMA journal_mode=WAL")           # Write-Ahead Logging
            conn.execute("PRAGMA synchronous=NORMAL")         # Faster than FULL, safer than OFF  
            conn.execute("PRAGMA cache_size=200000")          # 200MB cache (was default ~2MB)
            conn.execute("PRAGMA temp_store=MEMORY")          # Keep temp tables in memory
            conn.execute("PRAGMA mmap_size=2147483648")       # 2GB memory map
            conn.execute("PRAGMA wal_autocheckpoint=10000")   # Less frequent checkpoints
            conn.execute("PRAGMA foreign_keys=ON")           # Enable foreign key constraints
            
            yield conn
        finally:
            conn.close()
    
    def upsert_documents(self, documents: List[DocumentIn], fresh_data: bool = True) -> Tuple[int, int, List[str]]:
        """Insert documents in batch with optimized performance.
        
        Args:
            documents: List of documents to insert
            fresh_data: If True, use INSERT (faster). If False, use INSERT OR REPLACE.
        """
        if not documents:
            return 0, 0, []
        
        inserted = 0
        updated = 0
        errors = []
        
        with Timer(f"Upserting {len(documents)} documents"):
            with self._get_connection() as conn:
                cursor = conn.cursor()
                
                # Begin explicit transaction for better performance
                cursor.execute("BEGIN IMMEDIATE")
                
                try:
                    # Use UPSERT (INSERT OR REPLACE) for better performance
                    # This avoids the need to check existence first
                    upsert_data = []
                    
                    for doc in documents:
                        try:
                            # Convert lists to JSON strings for storage
                            cpc_json = safe_json_dumps(doc.cpc_group) if doc.cpc_group else None
                            ipc_json = safe_json_dumps(doc.ipc_group) if doc.ipc_group else None
                            metadata_json = safe_json_dumps(doc.metadata) if doc.metadata else None
                            
                            upsert_data.append((
                                doc.id,
                                doc.patent_id, 
                                doc.jurisdiction,
                                doc.text_type,
                                doc.text,
                                cpc_json,
                                ipc_json,
                                doc.filing_date,
                                doc.patent_date,
                                metadata_json,
                                # Essential TSV fields
                                getattr(doc, 'patent_type', None),
                                getattr(doc, 'patent_title', None),
                                getattr(doc, 'withdrawn', None),
                                getattr(doc, 'application_id', None),
                                getattr(doc, 'foreign_priority', None),
                                getattr(doc, 'inventor', None),
                                # Invention summary
                                getattr(doc, 'invention_summary', None)
                            ))
                        
                        except Exception as e:
                            error_msg = f"Failed to process document {doc.id}: {str(e)}"
                            logger.error(error_msg)
                            errors.append(error_msg)
                    
                    # Execute batch insert/upsert with smart fallback
                    if upsert_data:
                        if fresh_data:
                            try:
                                # Fast INSERT for fresh data (no duplicate checking)
                                cursor.executemany("""
                                    INSERT INTO documents 
                                    (id, patent_id, jurisdiction, text_type, text, cpc_group, 
                                     ipc_group, filing_date, patent_date, metadata,
                                     patent_type, patent_title, withdrawn, application_id,
                                     foreign_priority, inventor, invention_summary)
                                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                                """, upsert_data)
                                inserted = len(upsert_data)
                            except sqlite3.IntegrityError as e:
                                if "UNIQUE constraint failed" in str(e):
                                    # Auto-fallback to upsert mode for edge cases
                                    logger.info(f"Detected duplicates, using upsert mode for batch of {len(upsert_data)} documents")
                                    cursor.executemany("""
                                        INSERT OR REPLACE INTO documents 
                                        (id, patent_id, jurisdiction, text_type, text, cpc_group, 
                                         ipc_group, filing_date, patent_date, metadata)
                                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                                    """, upsert_data)
                                    inserted = len(upsert_data)
                                else:
                                    raise  # Re-raise other integrity errors
                        else:
                            # Slower INSERT OR REPLACE for mixed data
                            cursor.executemany("""
                                INSERT OR REPLACE INTO documents 
                                (id, patent_id, jurisdiction, text_type, text, cpc_group, 
                                 ipc_group, filing_date, patent_date, metadata,
                                 patent_type, patent_title, withdrawn, application_id,
                                 foreign_priority, inventor, invention_summary)
                                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                            """, upsert_data)
                            inserted = len(upsert_data)  # Simplified counting
                    
                    # Commit the transaction
                    cursor.execute("COMMIT")
                    
                except Exception as e:
                    # Rollback on error
                    cursor.execute("ROLLBACK")
                    error_msg = f"Batch upsert failed: {str(e)}"
                    logger.error(error_msg)
                    errors.append(error_msg)
                    raise
        
        logger.info(f"Docstore upsert complete: {inserted} inserted, {updated} updated, {len(errors)} errors")
        return inserted, updated, errors
    
    def maintenance_optimize(self) -> None:
        """Perform database maintenance to keep performance optimal."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            
            # Analyze tables to update statistics
            cursor.execute("ANALYZE")
            
            # Optimize indexes and query plans  
            cursor.execute("PRAGMA optimize")
            
            # Check if WAL checkpoint is needed
            cursor.execute("PRAGMA wal_checkpoint(PASSIVE)")
            
            logger.info("Database maintenance completed")
    
    def vacuum_if_needed(self, threshold_mb: int = 1000) -> bool:
        """Vacuum database if it's grown beyond threshold."""
        try:
            # Get database size
            db_size_mb = self.db_path.stat().st_size / (1024 * 1024)
            
            if db_size_mb > threshold_mb:
                logger.info(f"Database size {db_size_mb:.1f}MB exceeds threshold, running VACUUM")
                with self._get_connection() as conn:
                    conn.execute("VACUUM")
                logger.info("VACUUM completed")
                return True
            else:
                logger.debug(f"Database size {db_size_mb:.1f}MB below threshold")
                return False
                
        except Exception as e:
            logger.error(f"Failed to vacuum database: {e}")
            return False
    
    def get_documents_by_ids(self, doc_ids: List[str]) -> List[DocumentOut]:
        """Retrieve documents by their IDs."""
        if not doc_ids:
            return []
        
        documents = []
        
        with self._get_connection() as conn:
            cursor = conn.cursor()
            
            # Use parameterized query with IN clause
            placeholders = ','.join('?' * len(doc_ids))
            query = f"""
                SELECT d.*, vm.vector_id 
                FROM documents d
                LEFT JOIN vector_mappings vm ON d.id = vm.document_id
                WHERE d.id IN ({placeholders})
            """
            
            cursor.execute(query, doc_ids)
            rows = cursor.fetchall()
            
            for row in rows:
                doc = DocumentOut(
                    id=row['id'],
                    patent_id=row['patent_id'],
                    jurisdiction=row['jurisdiction'],
                    text_type=row['text_type'],
                    text=row['text'],
                    cpc_group=safe_json_loads(row['cpc_group']),
                    ipc_group=safe_json_loads(row['ipc_group']),
                    filing_date=row['filing_date'],
                    patent_date=row['patent_date'],
                    metadata=safe_json_loads(row['metadata']),
                    vector_id=row['vector_id'],
                    # New TSV fields
                    patent_type=row.get('patent_type'),
                    patent_title=row.get('patent_title'),
                    withdrawn=row.get('withdrawn'),
                    application_id=row.get('application_id'),
                    foreign_priority=row.get('foreign_priority'),
                    inventor=row.get('inventor')
                )
                documents.append(doc)
        
        return documents
    
    def get_documents_by_patent_ids(self, patent_ids: List[str], text_types: Optional[List[str]] = None) -> List[DocumentOut]:
        """Retrieve all documents for given patent IDs."""
        if not patent_ids:
            return []
        
        documents = []
        
        with self._get_connection() as conn:
            cursor = conn.cursor()
            
            # Build query with optional text type filtering
            placeholders = ','.join('?' * len(patent_ids))
            query = f"""
                SELECT d.*, vm.vector_id 
                FROM documents d
                LEFT JOIN vector_mappings vm ON d.id = vm.document_id
                WHERE d.patent_id IN ({placeholders})
            """
            params = patent_ids
            
            if text_types:
                type_placeholders = ','.join('?' * len(text_types))
                query += f" AND d.text_type IN ({type_placeholders})"
                params.extend(text_types)
            
            query += " ORDER BY d.patent_id, d.text_type"
            
            cursor.execute(query, params)
            rows = cursor.fetchall()
            
            for row in rows:
                # Handle vector_id safely - it can be None if not indexed
                vector_id = row['vector_id']
                if vector_id is not None:
                    try:
                        vector_id = int(vector_id)
                    except (ValueError, TypeError):
                        vector_id = None
                
                doc = DocumentOut(
                    id=row['id'],
                    patent_id=row['patent_id'],
                    jurisdiction=row['jurisdiction'],
                    text_type=row['text_type'],
                    text=row['text'],
                    cpc_group=safe_json_loads(row['cpc_group']),
                    ipc_group=safe_json_loads(row['ipc_group']),
                    filing_date=row['filing_date'],
                    patent_date=row['patent_date'],
                    metadata=safe_json_loads(row['metadata']),
                    vector_id=vector_id
                )
                documents.append(doc)
        
        return documents
    
    def get_documents_for_embedding(self, text_types: List[str], limit: Optional[int] = None) -> List[DocumentOut]:
        """Get documents that need embedding (no vector mapping)."""
        documents = []
        
        with self._get_connection() as conn:
            cursor = conn.cursor()
            
            type_placeholders = ','.join('?' * len(text_types))
            query = f"""
                SELECT d.* FROM documents d
                LEFT JOIN vector_mappings vm ON d.id = vm.document_id
                WHERE d.text_type IN ({type_placeholders}) AND vm.document_id IS NULL
                ORDER BY d.created_at
            """
            
            if limit:
                query += f" LIMIT {limit}"
            
            cursor.execute(query, text_types)
            rows = cursor.fetchall()
            
            for row in rows:
                doc = DocumentOut(
                    id=row['id'],
                    patent_id=row['patent_id'],
                    jurisdiction=row['jurisdiction'],
                    text_type=row['text_type'],
                    text=row['text'],
                    cpc_group=safe_json_loads(row['cpc_group']),
                    ipc_group=safe_json_loads(row['ipc_group']),
                    filing_date=row['filing_date'],
                    patent_date=row['patent_date'],
                    metadata=safe_json_loads(row['metadata']),
                    # New TSV fields
                    patent_type=row.get('patent_type'),
                    patent_title=row.get('patent_title'),
                    withdrawn=row.get('withdrawn'),
                    application_id=row.get('application_id'),
                    foreign_priority=row.get('foreign_priority'),
                    inventor=row.get('inventor')
                )
                documents.append(doc)
        
        return documents
    
    def add_vector_mapping(self, document_id: str, vector_id: int, shard_id: str, embedding_hash: Optional[str] = None) -> None:
        """Add vector mapping for a document."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT OR REPLACE INTO vector_mappings 
                (document_id, vector_id, shard_id, embedding_hash)
                VALUES (?, ?, ?, ?)
            """, (document_id, vector_id, shard_id, embedding_hash))
            conn.commit()
    
    def get_vector_mappings_by_shard(self, shard_id: str) -> List[Tuple[str, int]]:
        """Get all document ID to vector ID mappings for a shard."""
        mappings = []
        
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT document_id, vector_id 
                FROM vector_mappings 
                WHERE shard_id = ?
                ORDER BY vector_id
            """, (shard_id,))
            mappings = cursor.fetchall()
        
        return [(row[0], row[1]) for row in mappings]
    
    def get_documents_for_embedding_batched(self, text_types: List[str], shard_id: str, batch_size: int = 10000):
        """Generator that yields batches of documents for embedding, filtered by shard."""
        # Parse shard_id to get filtering criteria (e.g., "US_2024_ALL" -> jurisdiction=US, year=2024)
        shard_parts = shard_id.split('_')
        jurisdiction_filter = shard_parts[0] if len(shard_parts) > 0 else None
        year_filter = None
        if len(shard_parts) > 1 and shard_parts[1].isdigit():
            year_filter = shard_parts[1]
        
        offset = 0
        
        while True:
            batch = []
            
            with self._get_connection() as conn:
                cursor = conn.cursor()
                
                type_placeholders = ','.join('?' * len(text_types))
                
                # Build query with shard filtering
                query = f"""
                    SELECT d.* FROM documents d
                    LEFT JOIN vector_mappings vm ON d.id = vm.document_id
                    WHERE d.text_type IN ({type_placeholders}) AND vm.document_id IS NULL
                """
                
                query_params = list(text_types)
                
                if jurisdiction_filter:
                    query += " AND d.jurisdiction = ?"
                    query_params.append(jurisdiction_filter)
                
                if year_filter:
                    query += " AND (d.patent_date LIKE ? OR d.filing_date LIKE ?)"
                    year_pattern = f"{year_filter}%"
                    query_params.extend([year_pattern, year_pattern])
                
                query += f" ORDER BY d.created_at LIMIT {batch_size} OFFSET {offset}"
                
                cursor.execute(query, query_params)
                rows = cursor.fetchall()
                
                if not rows:
                    break  # No more documents
                
                for row in rows:
                    doc = DocumentOut(
                        id=row['id'],
                        patent_id=row['patent_id'],
                        jurisdiction=row['jurisdiction'],
                        text_type=row['text_type'],
                        text=row['text'],
                        cpc_group=safe_json_loads(row['cpc_group']),
                        ipc_group=safe_json_loads(row['ipc_group']),
                        filing_date=row['filing_date'],
                        patent_date=row['patent_date'],
                        metadata=safe_json_loads(row['metadata'])
                    )
                    batch.append(doc)
            
            if not batch:
                break
                
            yield batch
            offset += batch_size
    
    def count_documents_for_embedding(self, text_types: List[str], shard_id: str = None) -> int:
        """Count documents that need embedding, optionally filtered by shard."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            
            type_placeholders = ','.join('?' * len(text_types))
            query = f"""
                SELECT COUNT(*) FROM documents d
                LEFT JOIN vector_mappings vm ON d.id = vm.document_id
                WHERE d.text_type IN ({type_placeholders}) AND vm.document_id IS NULL
            """
            
            query_params = list(text_types)
            
            # Add shard filtering if provided
            if shard_id:
                shard_parts = shard_id.split('_')
                jurisdiction_filter = shard_parts[0] if len(shard_parts) > 0 else None
                year_filter = None
                if len(shard_parts) > 1 and shard_parts[1].isdigit():
                    year_filter = shard_parts[1]
                
                if jurisdiction_filter:
                    query += " AND d.jurisdiction = ?"
                    query_params.append(jurisdiction_filter)
                
                if year_filter:
                    query += " AND (d.patent_date LIKE ? OR d.filing_date LIKE ?)"
                    year_pattern = f"{year_filter}%"
                    query_params.extend([year_pattern, year_pattern])
            
            cursor.execute(query, query_params)
            return cursor.fetchone()[0]
    
    def get_stats(self) -> Dict[str, Any]:
        """Get document store statistics."""
        stats = {}
        
        with self._get_connection() as conn:
            cursor = conn.cursor()
            
            # Total document count
            cursor.execute("SELECT COUNT(*) FROM documents")
            stats['total_documents'] = cursor.fetchone()[0]
            
            # Count by text type
            cursor.execute("""
                SELECT text_type, COUNT(*) 
                FROM documents 
                GROUP BY text_type
            """)
            stats['documents_by_type'] = dict(cursor.fetchall())
            
            # Count by jurisdiction
            cursor.execute("""
                SELECT jurisdiction, COUNT(*) 
                FROM documents 
                GROUP BY jurisdiction
                ORDER BY COUNT(*) DESC
                LIMIT 10
            """)
            stats['documents_by_jurisdiction'] = dict(cursor.fetchall())
            
            # Vector mapping stats
            cursor.execute("SELECT COUNT(*) FROM vector_mappings")
            stats['total_vectors'] = cursor.fetchone()[0]
            
            cursor.execute("""
                SELECT shard_id, COUNT(*) 
                FROM vector_mappings 
                GROUP BY shard_id
            """)
            stats['vectors_by_shard'] = dict(cursor.fetchall())
        
        return stats
    
    def delete_documents_by_ids(self, doc_ids: List[str]) -> int:
        """Delete documents by IDs."""
        if not doc_ids:
            return 0
        
        with self._get_connection() as conn:
            cursor = conn.cursor()
            
            placeholders = ','.join('?' * len(doc_ids))
            
            # Delete vector mappings first (foreign key constraint)
            cursor.execute(f"DELETE FROM vector_mappings WHERE document_id IN ({placeholders})", doc_ids)
            
            # Delete documents
            cursor.execute(f"DELETE FROM documents WHERE id IN ({placeholders})", doc_ids)
            deleted = cursor.rowcount
            
            conn.commit()
        
        return deleted
    
    def cleanup_orphaned_vectors(self) -> int:
        """Clean up vector mappings without corresponding documents."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                DELETE FROM vector_mappings 
                WHERE document_id NOT IN (SELECT id FROM documents)
            """)
            deleted = cursor.rowcount
            conn.commit()
        
        return deleted
    
    def add_vector_mapping(self, document_id: str, vector_id: int, shard_id: str) -> None:
        """Add a vector mapping between document ID and FAISS vector ID."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT OR REPLACE INTO vector_mappings 
                (document_id, vector_id, shard_id)
                VALUES (?, ?, ?)
            """, (document_id, vector_id, shard_id))
            conn.commit()
    
    def clear_vector_mappings_for_shard(self, shard_id: str) -> int:
        """Clear all vector mappings for a specific shard."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("DELETE FROM vector_mappings WHERE shard_id = ?", (shard_id,))
            deleted = cursor.rowcount
            conn.commit()
        
        return deleted
    
    def get_document_id_by_vector_id(self, vector_id: int, shard_id: str) -> Optional[str]:
        """Get document ID for a given vector ID in a shard."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT document_id FROM vector_mappings 
                WHERE vector_id = ? AND shard_id = ?
            """, (vector_id, shard_id))
            result = cursor.fetchone()
            return result[0] if result else None
    
    def get_vector_id_by_document_id(self, document_id: str, shard_id: str) -> Optional[int]:
        """Get vector ID for a given document ID in a shard."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT vector_id FROM vector_mappings 
                WHERE document_id = ? AND shard_id = ?
            """, (document_id, shard_id))
            result = cursor.fetchone()
            return result[0] if result else None
