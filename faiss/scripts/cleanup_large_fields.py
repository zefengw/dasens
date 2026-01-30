#!/usr/bin/env python3
"""
Clean up large text fields that are taking up massive amounts of space.

This script specifically targets:
- summary_text (19.2 GB)
- description_text (142 GB) 
- draw_desc_text (5.8 GB)
- rel_app_text (0.9 GB)

Total space to free: ~168 GB
"""

import argparse
import logging
import sys
from pathlib import Path

# Add the project root to the path so we can import our modules
sys.path.insert(0, str(Path(__file__).parent.parent))

from app.services.docstore import DocStore

logger = logging.getLogger(__name__)


class LargeFieldCleaner:
    """Clean up large text fields to free up massive amounts of space."""
    
    def __init__(self):
        """Initialize the cleaner."""
        self.docstore = DocStore()
        
        # Fields to clean up with their estimated sizes
        self.large_fields = {
            'summary_text': '19.2 GB',
            'description_text': '142 GB', 
            'draw_desc_text': '5.8 GB',
            'rel_app_text': '0.9 GB'
        }
    
    def analyze_large_fields(self) -> dict:
        """Analyze the large text fields and their sizes."""
        logger.info("Analyzing large text fields...")
        
        try:
            with self.docstore._get_connection() as conn:
                cursor = conn.cursor()
                
                analysis = {}
                total_bytes = 0
                
                for field in self.large_fields.keys():
                    cursor.execute(f"""
                        SELECT COUNT(*) as doc_count, 
                               SUM(LENGTH({field})) as total_bytes,
                               AVG(LENGTH({field})) as avg_bytes
                        FROM documents 
                        WHERE {field} IS NOT NULL AND {field} != ''
                    """)
                    
                    result = cursor.fetchone()
                    if result and result[1]:
                        doc_count, field_bytes, avg_bytes = result
                        field_mb = field_bytes / (1024 * 1024)
                        field_gb = field_mb / 1024
                        
                        analysis[field] = {
                            'document_count': doc_count,
                            'total_bytes': field_bytes,
                            'total_mb': field_mb,
                            'total_gb': field_gb,
                            'avg_bytes': avg_bytes
                        }
                        
                        total_bytes += field_bytes
                        
                        logger.info(f"{field}: {doc_count:,} docs, {field_gb:.1f} GB")
                    else:
                        analysis[field] = {
                            'document_count': 0,
                            'total_bytes': 0,
                            'total_mb': 0,
                            'total_gb': 0,
                            'avg_bytes': 0
                        }
                
                analysis['total'] = {
                    'total_bytes': total_bytes,
                    'total_mb': total_bytes / (1024 * 1024),
                    'total_gb': total_bytes / (1024 * 1024 * 1024)
                }
                
                return analysis
        
        except Exception as e:
            logger.error(f"Error analyzing large fields: {e}")
            return {'error': str(e)}
    
    def cleanup_large_fields(self, dry_run: bool = True) -> dict:
        """
        Clean up the large text fields.
        
        Args:
            dry_run: If True, only show what would be cleaned up
            
        Returns:
            Dictionary with cleanup statistics
        """
        logger.info("Starting cleanup of large text fields...")
        
        if dry_run:
            logger.info("DRY RUN MODE - no changes will be made")
        
        stats = {
            'fields_cleaned': 0,
            'total_bytes_freed': 0,
            'total_gb_freed': 0,
            'documents_affected': 0
        }
        
        try:
            with self.docstore._get_connection() as conn:
                cursor = conn.cursor()
                
                for field in self.large_fields.keys():
                    logger.info(f"Processing field: {field}")
                    
                    # Count documents and bytes for this field
                    cursor.execute(f"""
                        SELECT COUNT(*) as doc_count, SUM(LENGTH({field})) as total_bytes
                        FROM documents 
                        WHERE {field} IS NOT NULL AND {field} != ''
                    """)
                    
                    result = cursor.fetchone()
                    if result and result[1]:
                        doc_count, field_bytes = result
                        field_gb = field_bytes / (1024 * 1024 * 1024)
                        
                        logger.info(f"  Found {doc_count:,} documents with {field_gb:.1f} GB of data")
                        
                        if not dry_run:
                            # Clear the field (set to NULL)
                            cursor.execute(f"UPDATE documents SET {field} = NULL WHERE {field} IS NOT NULL AND {field} != ''")
                            updated_count = cursor.rowcount
                            
                            stats['fields_cleaned'] += 1
                            stats['total_bytes_freed'] += field_bytes
                            stats['total_gb_freed'] += field_gb
                            stats['documents_affected'] += updated_count
                            
                            logger.info(f"  Cleared {updated_count:,} documents")
                        else:
                            stats['total_bytes_freed'] += field_bytes
                            stats['total_gb_freed'] += field_gb
                            stats['documents_affected'] += doc_count
                            logger.info(f"  Would clear {doc_count:,} documents")
                
                if not dry_run:
                    conn.commit()
                    logger.info(f"Cleanup completed: {stats['fields_cleaned']} fields processed")
                else:
                    logger.info(f"Cleanup preview: {len(self.large_fields)} fields would be processed")
        
        except Exception as e:
            logger.error(f"Error during cleanup: {e}")
            stats['error'] = str(e)
        
        return stats
    
    def optimize_database(self, dry_run: bool = True) -> dict:
        """Optimize the database after cleanup."""
        logger.info("Starting database optimization...")
        
        if dry_run:
            logger.info("DRY RUN MODE - no optimization will be performed")
            return {'message': 'Would run VACUUM and ANALYZE'}
        
        try:
            with self.docstore._get_connection() as conn:
                cursor = conn.cursor()
                
                # Run VACUUM to reclaim space
                logger.info("Running VACUUM...")
                cursor.execute("VACUUM")
                
                # Run ANALYZE to update statistics
                logger.info("Running ANALYZE...")
                cursor.execute("ANALYZE")
                
                conn.commit()
                
                logger.info("Database optimization completed")
                return {'message': 'VACUUM and ANALYZE completed successfully'}
        
        except Exception as e:
            logger.error(f"Error during optimization: {e}")
            return {'error': str(e)}


def main():
    """Main function."""
    parser = argparse.ArgumentParser(description='Clean up large text fields to free up space')
    parser.add_argument('--dry-run', action='store_true', default=True, 
                       help='Dry run mode (default: True for safety)')
    parser.add_argument('--force', action='store_true', 
                       help='Force actual cleanup (overrides --dry-run)')
    parser.add_argument('--optimize', action='store_true', 
                       help='Run database optimization (VACUUM + ANALYZE)')
    parser.add_argument('--analyze', action='store_true', 
                       help='Analyze large text fields')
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
        logger.warning("⚠️  FORCE MODE - This will actually delete large text data!")
    else:
        logger.info("🔒 SAFETY MODE - Use --force to actually perform cleanup")
    
    # Create cleaner
    cleaner = LargeFieldCleaner()
    
    try:
        # Show what we're targeting
        print(f"\n🎯 Targeting large text fields:")
        for field, size in cleaner.large_fields.items():
            print(f"  {field}: {size}")
        print(f"  Total estimated space to free: ~168 GB")
        
        # Analyze large fields if requested
        if args.analyze:
            print(f"\n📊 Large Field Analysis:")
            analysis = cleaner.analyze_large_fields()
            
            if analysis.get('error'):
                print(f"❌ Analysis failed: {analysis['error']}")
            else:
                print(f"Total space in large fields: {analysis['total']['total_gb']:.1f} GB")
                print(f"Breakdown:")
                for field, info in analysis.items():
                    if field != 'total' and info['total_gb'] > 0:
                        print(f"  {field}: {info['document_count']:,} docs, {info['total_gb']:.1f} GB")
        
        # Perform cleanup
        print(f"\n🧹 Cleaning up large text fields...")
        cleanup_stats = cleaner.cleanup_large_fields(dry_run=args.dry_run)
        
        if cleanup_stats.get('error'):
            print(f"❌ Cleanup failed: {cleanup_stats['error']}")
            sys.exit(1)
        
        print(f"  Fields cleaned: {cleanup_stats['fields_cleaned']}")
        print(f"  Documents affected: {cleanup_stats['documents_affected']:,}")
        print(f"  Total bytes freed: {cleanup_stats['total_bytes_freed']:,}")
        print(f"  Total GB freed: {cleanup_stats['total_gb_freed']:.1f} GB")
        
        # Run optimization if requested
        if args.optimize:
            print(f"\n⚡ Running database optimization...")
            opt_result = cleaner.optimize_database(dry_run=args.dry_run)
            if opt_result.get('error'):
                print(f"❌ Optimization failed: {opt_result['error']}")
            else:
                print(f"✅ {opt_result['message']}")
        
        if args.dry_run:
            print(f"\n⚠️  DRY RUN MODE - No actual changes were made")
            print(f"   Use --force to perform the actual cleanup")
            print(f"   This will free up approximately {cleanup_stats['total_gb_freed']:.1f} GB of space!")
        else:
            print(f"\n✅ Cleanup completed successfully!")
            print(f"   Freed up approximately {cleanup_stats['total_gb_freed']:.1f} GB of space!")
        
    except KeyboardInterrupt:
        logger.info("Cleanup interrupted by user")
        sys.exit(1)
    except Exception as e:
        logger.error(f"Unexpected error: {e}")
        sys.exit(1)


if __name__ == '__main__':
    main()


