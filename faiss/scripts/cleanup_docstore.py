#!/usr/bin/env python3
"""
Clean up existing docstore and migrate to optimized schema.

This script:
1. Removes the old large text fields (summary_text, description_text, draw_desc_text, rel_app_text)
2. Migrates to the new optimized schema with invention_summary
3. Significantly reduces docstore size
"""

import argparse
import logging
import sys
from pathlib import Path

# Add the project root to the path so we can import our modules
sys.path.insert(0, str(Path(__file__).parent.parent))

from app.services.docstore import DocStore

logger = logging.getLogger(__name__)


class DocStoreCleaner:
    """Clean up docstore and migrate to optimized schema."""
    
    def __init__(self):
        """Initialize the cleaner."""
        self.docstore = DocStore()
    
    def get_current_stats(self) -> dict:
        """Get current docstore statistics."""
        return self.docstore.get_stats()
    
    def cleanup_large_text_fields(self, dry_run: bool = True) -> dict:
        """
        Clean up large text fields to reduce docstore size.
        
        Args:
            dry_run: If True, only show what would be cleaned up
            
        Returns:
            Dictionary with cleanup statistics
        """
        logger.info("Starting cleanup of large text fields...")
        
        if dry_run:
            logger.info("DRY RUN MODE - no changes will be made")
        
        stats = {
            'documents_processed': 0,
            'large_fields_removed': 0,
            'estimated_size_reduction_mb': 0
        }
        
        try:
            # Get all documents
            with self.docstore._get_connection() as conn:
                cursor = conn.cursor()
                
                # Count documents with large text fields
                cursor.execute("""
                    SELECT COUNT(*) FROM documents 
                    WHERE text_type IN ('summary_chunk', 'description_chunk', 'draw_desc_chunk', 'rel_app_chunk')
                """)
                large_field_count = cursor.fetchone()[0]
                
                if large_field_count == 0:
                    logger.info("No large text field documents found to clean up")
                    return stats
                
                logger.info(f"Found {large_field_count} documents with large text fields")
                
                if not dry_run:
                    # Delete documents with large text fields
                    cursor.execute("""
                        DELETE FROM documents 
                        WHERE text_type IN ('summary_chunk', 'description_chunk', 'draw_desc_chunk', 'rel_app_chunk')
                    """)
                    deleted_count = cursor.rowcount
                    conn.commit()
                    
                    stats['large_fields_removed'] = deleted_count
                    stats['documents_processed'] = deleted_count
                    
                    logger.info(f"Deleted {deleted_count} large text field documents")
                else:
                    stats['large_fields_removed'] = large_field_count
                    stats['documents_processed'] = large_field_count
                    logger.info(f"Would delete {large_field_count} large text field documents")
                
                # Estimate size reduction (rough calculation)
                # Assume each large text field document is ~50KB on average
                estimated_reduction_kb = large_field_count * 50
                stats['estimated_size_reduction_mb'] = estimated_reduction_kb / 1024
                
                logger.info(f"Estimated size reduction: {stats['estimated_size_reduction_mb']:.1f} MB")
        
        except Exception as e:
            logger.error(f"Error during cleanup: {e}")
            stats['error'] = str(e)
        
        return stats
    
    def optimize_database(self, dry_run: bool = True) -> dict:
        """
        Optimize the database by running VACUUM and ANALYZE.
        
        Args:
            dry_run: If True, only show what would be done
            
        Returns:
            Dictionary with optimization results
        """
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
    
    def verify_cleanup(self) -> dict:
        """Verify that cleanup was successful."""
        logger.info("Verifying cleanup results...")
        
        try:
            # Get updated stats
            current_stats = self.docstore.get_stats()
            
            # Check for remaining large text field documents
            with self.docstore._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute("""
                    SELECT COUNT(*) FROM documents 
                    WHERE text_type IN ('summary_chunk', 'description_chunk', 'draw_desc_chunk', 'rel_app_chunk')
                """)
                remaining_large_fields = cursor.fetchone()[0]
            
            verification = {
                'total_documents': current_stats.get('total_documents', 0),
                'remaining_large_fields': remaining_large_fields,
                'cleanup_successful': remaining_large_fields == 0,
                'current_stats': current_stats
            }
            
            if verification['cleanup_successful']:
                logger.info("✅ Cleanup verification successful - no large text fields remain")
            else:
                logger.warning(f"⚠️  Cleanup verification failed - {remaining_large_fields} large text fields remain")
            
            return verification
        
        except Exception as e:
            logger.error(f"Error during verification: {e}")
            return {'error': str(e)}


def main():
    """Main function."""
    parser = argparse.ArgumentParser(description='Clean up docstore and migrate to optimized schema')
    parser.add_argument('--dry-run', action='store_true', default=True, 
                       help='Dry run mode (default: True for safety)')
    parser.add_argument('--force', action='store_true', 
                       help='Force actual cleanup (overrides --dry-run)')
    parser.add_argument('--optimize', action='store_true', 
                       help='Run database optimization (VACUUM + ANALYZE)')
    parser.add_argument('--verify', action='store_true', 
                       help='Verify cleanup results')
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
        logger.warning("⚠️  FORCE MODE - This will actually delete data!")
    else:
        logger.info("🔒 SAFETY MODE - Use --force to actually perform cleanup")
    
    # Create cleaner
    cleaner = DocStoreCleaner()
    
    try:
        # Show current stats
        print("\n📊 Current DocStore Statistics:")
        current_stats = cleaner.get_current_stats()
        for key, value in current_stats.items():
            print(f"  {key}: {value}")
        
        # Perform cleanup
        print(f"\n🧹 Cleaning up large text fields...")
        cleanup_stats = cleaner.cleanup_large_text_fields(dry_run=args.dry_run)
        
        if cleanup_stats.get('error'):
            print(f"❌ Cleanup failed: {cleanup_stats['error']}")
            sys.exit(1)
        
        print(f"  Documents processed: {cleanup_stats['documents_processed']}")
        print(f"  Large fields removed: {cleanup_stats['large_fields_removed']}")
        print(f"  Estimated size reduction: {cleanup_stats['estimated_size_reduction_mb']:.1f} MB")
        
        # Run optimization if requested
        if args.optimize:
            print(f"\n⚡ Running database optimization...")
            opt_result = cleaner.optimize_database(dry_run=args.dry_run)
            if opt_result.get('error'):
                print(f"❌ Optimization failed: {opt_result['error']}")
            else:
                print(f"✅ {opt_result['message']}")
        
        # Verify cleanup if requested
        if args.verify:
            print(f"\n🔍 Verifying cleanup results...")
            verification = cleaner.verify_cleanup()
            if verification.get('error'):
                print(f"❌ Verification failed: {verification['error']}")
            else:
                print(f"  Total documents: {verification['total_documents']}")
                print(f"  Remaining large fields: {verification['remaining_large_fields']}")
                print(f"  Cleanup successful: {'✅ Yes' if verification['cleanup_successful'] else '❌ No'}")
        
        # Show final stats
        print(f"\n📊 Final DocStore Statistics:")
        final_stats = cleaner.get_current_stats()
        for key, value in final_stats.items():
            print(f"  {key}: {value}")
        
        if args.dry_run:
            print(f"\n⚠️  DRY RUN MODE - No actual changes were made")
            print(f"   Use --force to perform the actual cleanup")
        else:
            print(f"\n✅ Cleanup completed successfully!")
        
    except KeyboardInterrupt:
        logger.info("Cleanup interrupted by user")
        sys.exit(1)
    except Exception as e:
        logger.error(f"Unexpected error: {e}")
        sys.exit(1)


if __name__ == '__main__':
    main()
