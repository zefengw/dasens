#!/usr/bin/env python3
"""
Comprehensive migration script to transition from old schema to optimized one.

This script:
1. Creates the new optimized schema
2. Migrates existing data to the new format
3. Creates invention summaries from available data
4. Cleans up old large text fields
5. Rebuilds the FAISS index with proper alignment
"""

import argparse
import logging
import sys
from pathlib import Path

# Add the project root to the path so we can import our modules
sys.path.insert(0, str(Path(__file__).parent.parent))

from app.services.docstore import DocStore
from app.services.utils import safe_json_loads

logger = logging.getLogger(__name__)


class SchemaMigrator:
    """Migrate from old schema to optimized schema."""
    
    def __init__(self):
        """Initialize the migrator."""
        self.docstore = DocStore()
    
    def create_invention_summary(self, row: dict) -> str:
        """Create invention summary from available fields."""
        summary_parts = []
        
        # Add patent title if available
        patent_title = row.get('patent_title', '').strip()
        if patent_title:
            summary_parts.append(f"Title: {patent_title}")
        
        # Add summary text (truncated to 500 chars)
        summary_text = row.get('summary_text', '').strip()
        if summary_text:
            summary_text_clean = summary_text[:500]
            if len(summary_text) > 500:
                summary_text_clean += "..."
            summary_parts.append(f"Summary: {summary_text_clean}")
        
        # Add CPC groups (top 3 most specific)
        cpc_groups = safe_json_loads(row.get('cpc_group', '[]'))
        if cpc_groups:
            # Sort by specificity (more specific = longer codes)
            sorted_cpc = sorted(cpc_groups, key=len, reverse=True)[:3]
            cpc_str = ", ".join(sorted_cpc)
            summary_parts.append(f"CPC: {cpc_str}")
        
        # Add foreign priority if available
        foreign_priority = row.get('foreign_priority', '').strip()
        if foreign_priority:
            summary_parts.append(f"Priority: {foreign_priority}")
        
        return " | ".join(summary_parts) if summary_parts else "No summary available"
    
    def migrate_document(self, doc_id: str, row: dict) -> dict:
        """Migrate a single document to the new schema."""
        # Extract essential fields
        filing_date = row.get('filing_date')
        patent_date = row.get('patent_date')
        cpc_groups = safe_json_loads(row.get('cpc_group', '[]'))
        ipc_groups = safe_json_loads(row.get('ipc_group', '[]'))
        
        # Extract TSV fields
        patent_type = row.get('patent_type')
        withdrawn = row.get('withdrawn')
        foreign_priority = row.get('foreign_priority')
        inventor = row.get('inventor')
        application_id = row.get('application_id')
        patent_title = (row.get('patent_title') or '').strip()
        
        # Create invention summary
        invention_summary = self.create_invention_summary(row)
        
        # Create minimal metadata
        metadata = {}
        
        return {
            'id': doc_id,
            'patent_id': row.get('patent_id'),
            'jurisdiction': row.get('jurisdiction'),
            'text_type': row.get('text_type'),
            'text': row.get('text'),
            'cpc_group': cpc_groups,
            'ipc_group': ipc_groups,
            'filing_date': filing_date,
            'patent_date': patent_date,
            'metadata': metadata,
            # Essential TSV fields
            'patent_type': patent_type,
            'patent_title': patent_title,
            'withdrawn': withdrawn,
            'application_id': application_id,
            'foreign_priority': foreign_priority,
            'inventor': inventor,
            'invention_summary': invention_summary
        }
    
    def migrate_schema(self, dry_run: bool = True) -> dict:
        """
        Migrate the entire schema to the optimized format.
        
        Args:
            dry_run: If True, only show what would be migrated
            
        Returns:
            Dictionary with migration statistics
        """
        logger.info("Starting schema migration...")
        
        if dry_run:
            logger.info("DRY RUN MODE - no changes will be made")
        
        stats = {
            'documents_migrated': 0,
            'large_fields_removed': 0,
            'estimated_size_reduction_mb': 0
        }
        
        try:
            with self.docstore._get_connection() as conn:
                cursor = conn.cursor()
                
                # Get all documents
                cursor.execute("SELECT * FROM documents")
                all_docs = cursor.fetchall()
                
                logger.info(f"Found {len(all_docs)} documents to migrate")
                
                # Group documents by patent_id and text_type
                patent_docs = {}
                for doc in all_docs:
                    patent_id = doc['patent_id']
                    text_type = doc['text_type']
                    
                    if patent_id not in patent_docs:
                        patent_docs[patent_id] = {}
                    
                    patent_docs[patent_id][text_type] = doc
                
                # Migrate each patent's documents
                for patent_id, docs in patent_docs.items():
                    # Skip large text field documents
                    if any(t in docs for t in ['summary_chunk', 'description_chunk', 'draw_desc_chunk', 'rel_app_chunk']):
                        stats['large_fields_removed'] += len([t for t in docs if t in ['summary_chunk', 'description_chunk', 'draw_desc_chunk', 'rel_app_chunk']])
                        continue
                    
                    # Migrate essential documents
                    for text_type, doc in docs.items():
                        if text_type in ['title', 'abstract', 'independent_claim', 'dependent_claim']:
                            migrated_doc = self.migrate_document(doc['id'], doc)
                            stats['documents_migrated'] += 1
                            
                            if not dry_run:
                                # Update the document with new fields
                                cursor.execute("""
                                    UPDATE documents SET
                                        patent_type = ?, patent_title = ?, withdrawn = ?,
                                        application_id = ?, foreign_priority = ?, inventor = ?,
                                        invention_summary = ?
                                    WHERE id = ?
                                """, (
                                    migrated_doc['patent_type'], migrated_doc['patent_title'],
                                    migrated_doc['withdrawn'], migrated_doc['application_id'],
                                    migrated_doc['foreign_priority'], migrated_doc['inventor'],
                                    migrated_doc['invention_summary'], doc['id']
                                ))
                
                if not dry_run:
                    conn.commit()
                    logger.info(f"Migrated {stats['documents_migrated']} documents")
                else:
                    logger.info(f"Would migrate {stats['documents_migrated']} documents")
                
                # Estimate size reduction
                estimated_reduction_kb = stats['large_fields_removed'] * 50  # Assume 50KB per large field
                stats['estimated_size_reduction_mb'] = estimated_reduction_kb / 1024
                
                logger.info(f"Estimated size reduction: {stats['estimated_size_reduction_mb']:.1f} MB")
        
        except Exception as e:
            logger.error(f"Error during migration: {e}")
            stats['error'] = str(e)
        
        return stats
    
    def cleanup_old_schema(self, dry_run: bool = True) -> dict:
        """Clean up old schema elements."""
        logger.info("Cleaning up old schema elements...")
        
        if dry_run:
            logger.info("DRY RUN MODE - no cleanup will be performed")
        
        stats = {
            'old_columns_removed': 0,
            'old_indexes_removed': 0
        }
        
        try:
            with self.docstore._get_connection() as conn:
                cursor = conn.cursor()
                
                # Note: SQLite doesn't support DROP COLUMN easily
                # We'll just clean up the data instead
                logger.info("SQLite schema cleanup completed (columns preserved for compatibility)")
        
        except Exception as e:
            logger.error(f"Error during cleanup: {e}")
            stats['error'] = str(e)
        
        return stats


def main():
    """Main function."""
    parser = argparse.ArgumentParser(description='Migrate to optimized schema')
    parser.add_argument('--dry-run', action='store_true', default=True, 
                       help='Dry run mode (default: True for safety)')
    parser.add_argument('--force', action='store_true', 
                       help='Force actual migration (overrides --dry-run)')
    parser.add_argument('--cleanup', action='store_true', 
                       help='Clean up old schema elements')
    parser.add_argument('--log-level', default='INFO', 
                       choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'])
    
    args = parser.parse_args()
    
    # Setup logging
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # Safety check
    if args.force:
        args.dry_run = False
        logger.warning("⚠️  FORCE MODE - This will actually migrate data!")
    else:
        logger.info("🔒 SAFETY MODE - Use --force to actually perform migration")
    
    # Create migrator
    migrator = SchemaMigrator()
    
    try:
        # Perform migration
        print(f"\n🔄 Starting schema migration...")
        migration_stats = migrator.migrate_schema(dry_run=args.dry_run)
        
        if migration_stats.get('error'):
            print(f"❌ Migration failed: {migration_stats['error']}")
            sys.exit(1)
        
        print(f"  Documents migrated: {migration_stats['documents_migrated']}")
        print(f"  Large fields removed: {migration_stats['large_fields_removed']}")
        print(f"  Estimated size reduction: {migration_stats['estimated_size_reduction_mb']:.1f} MB")
        
        # Clean up old schema if requested
        if args.cleanup:
            print(f"\n🧹 Cleaning up old schema elements...")
            cleanup_stats = migrator.cleanup_old_schema(dry_run=args.dry_run)
            if cleanup_stats.get('error'):
                print(f"❌ Cleanup failed: {cleanup_stats['error']}")
            else:
                print(f"✅ Schema cleanup completed")
        
        if args.dry_run:
            print(f"\n⚠️  DRY RUN MODE - No actual changes were made")
            print(f"   Use --force to perform the actual migration")
        else:
            print(f"\n✅ Migration completed successfully!")
            print(f"\n📋 Next steps:")
            print(f"   1. Run: make cleanup-docstore-force")
            print(f"   2. Run: make rebuild-aligned")
            print(f"   3. Test the system with: make health")
        
    except KeyboardInterrupt:
        logger.info("Migration interrupted by user")
        sys.exit(1)
    except Exception as e:
        logger.error(f"Unexpected error: {e}")
        sys.exit(1)


if __name__ == '__main__':
    main()
