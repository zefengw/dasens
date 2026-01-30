#!/usr/bin/env python3
"""
Targeted cleanup script for extremely long text fields.

This script identifies and removes documents with extremely long text fields
that are likely the old summary_text, description_text, etc. fields.
"""

import argparse
import logging
import sys
from pathlib import Path

# Add the project root to the path so we can import our modules
sys.path.insert(0, str(Path(__file__).parent.parent))

from app.services.docstore import DocStore

logger = logging.getLogger(__name__)


class LargeTextCleaner:
    """Clean up extremely long text fields."""
    
    def __init__(self):
        """Initialize the cleaner."""
        self.docstore = DocStore()
    
    def analyze_text_lengths(self) -> dict:
        """Analyze text length distribution in the database."""
        logger.info("Analyzing text length distribution...")
        
        try:
            with self.docstore._get_connection() as conn:
                cursor = conn.cursor()
                
                # Get text length distribution
                cursor.execute("""
                    SELECT 
                        CASE 
                            WHEN LENGTH(text) > 100000 THEN '>100KB'
                            WHEN LENGTH(text) > 50000 THEN '50-100KB'
                            WHEN LENGTH(text) > 10000 THEN '10-50KB'
                            WHEN LENGTH(text) > 1000 THEN '1-10KB'
                            ELSE '<1KB'
                        END as size_range,
                        COUNT(*) as count,
                        AVG(LENGTH(text)) as avg_length,
                        SUM(LENGTH(text)) as total_bytes
                    FROM documents 
                    GROUP BY size_range
                    ORDER BY total_bytes DESC
                """)
                
                results = cursor.fetchall()
                
                analysis = {
                    'size_ranges': [],
                    'total_documents': 0,
                    'total_bytes': 0
                }
                
                for row in results:
                    size_range, count, avg_length, total_bytes = row
                    analysis['size_ranges'].append({
                        'range': size_range,
                        'count': count,
                        'avg_length': avg_length,
                        'total_bytes': total_bytes
                    })
                    analysis['total_documents'] += count
                    analysis['total_bytes'] += total_bytes
                
                return analysis
        
        except Exception as e:
            logger.error(f"Error analyzing text lengths: {e}")
            return {'error': str(e)}
    
    def find_large_text_documents(self, min_length: int = 50000) -> list:
        """Find documents with text longer than min_length."""
        logger.info(f"Finding documents with text longer than {min_length} characters...")
        
        try:
            with self.docstore._get_connection() as conn:
                cursor = conn.cursor()
                
                cursor.execute("""
                    SELECT id, patent_id, text_type, LENGTH(text) as text_length
                    FROM documents 
                    WHERE LENGTH(text) > ?
                    ORDER BY LENGTH(text) DESC
                    LIMIT 100
                """, (min_length,))
                
                results = cursor.fetchall()
                
                documents = []
                for row in results:
                    documents.append({
                        'id': row[0],
                        'patent_id': row[1],
                        'text_type': row[2],
                        'text_length': row[3]
                    })
                
                return documents
        
        except Exception as e:
            logger.error(f"Error finding large text documents: {e}")
            return []
    
    def cleanup_large_texts(self, min_length: int = 50000, dry_run: bool = True) -> dict:
        """
        Clean up documents with extremely long text fields.
        
        Args:
            min_length: Minimum text length to consider for cleanup
            dry_run: If True, only show what would be cleaned up
            
        Returns:
            Dictionary with cleanup statistics
        """
        logger.info(f"Starting cleanup of documents with text longer than {min_length} characters...")
        
        if dry_run:
            logger.info("DRY RUN MODE - no changes will be made")
        
        stats = {
            'documents_found': 0,
            'documents_removed': 0,
            'bytes_freed': 0,
            'estimated_size_reduction_mb': 0
        }
        
        try:
            with self.docstore._get_connection() as conn:
                cursor = conn.cursor()
                
                # Count documents to be removed
                cursor.execute("SELECT COUNT(*), SUM(LENGTH(text)) FROM documents WHERE LENGTH(text) > ?", (min_length,))
                result = cursor.fetchone()
                
                if result and result[0]:
                    stats['documents_found'] = result[0]
                    stats['bytes_freed'] = result[1] or 0
                    stats['estimated_size_reduction_mb'] = stats['bytes_freed'] / (1024 * 1024)
                    
                    logger.info(f"Found {stats['documents_found']} documents with text longer than {min_length} characters")
                    logger.info(f"Total bytes to free: {stats['bytes_freed']:,}")
                    logger.info(f"Estimated size reduction: {stats['estimated_size_reduction_mb']:.1f} MB")
                    
                    if not dry_run:
                        # Delete the large text documents
                        cursor.execute("DELETE FROM documents WHERE LENGTH(text) > ?", (min_length,))
                        deleted_count = cursor.rowcount
                        conn.commit()
                        
                        stats['documents_removed'] = deleted_count
                        logger.info(f"Deleted {deleted_count} large text documents")
                    else:
                        logger.info(f"Would delete {stats['documents_found']} large text documents")
                else:
                    logger.info("No documents found with extremely long text")
        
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
    parser = argparse.ArgumentParser(description='Clean up extremely long text fields')
    parser.add_argument('--min-length', type=int, default=50000, 
                       help='Minimum text length to consider for cleanup (default: 50000)')
    parser.add_argument('--dry-run', action='store_true', default=True, 
                       help='Dry run mode (default: True for safety)')
    parser.add_argument('--force', action='store_true', 
                       help='Force actual cleanup (overrides --dry-run)')
    parser.add_argument('--optimize', action='store_true', 
                       help='Run database optimization (VACUUM + ANALYZE)')
    parser.add_argument('--analyze', action='store_true', 
                       help='Analyze text length distribution')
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
    cleaner = LargeTextCleaner()
    
    try:
        # Analyze text lengths if requested
        if args.analyze:
            print(f"\n📊 Text Length Analysis:")
            analysis = cleaner.analyze_text_lengths()
            
            if analysis.get('error'):
                print(f"❌ Analysis failed: {analysis['error']}")
            else:
                print(f"Total documents: {analysis['total_documents']:,}")
                print(f"Total bytes: {analysis['total_bytes']:,} ({analysis['total_bytes'] / (1024*1024):.1f} MB)")
                print(f"\nSize distribution:")
                for range_info in analysis['size_ranges']:
                    print(f"  {range_info['range']}: {range_info['count']:,} docs, "
                          f"{range_info['total_bytes'] / (1024*1024):.1f} MB")
        
        # Find large text documents
        print(f"\n🔍 Finding large text documents...")
        large_docs = cleaner.find_large_text_documents(min_length=args.min_length)
        
        if large_docs:
            print(f"Found {len(large_docs)} documents with text longer than {args.min_length} characters:")
            for doc in large_docs[:10]:  # Show first 10
                print(f"  {doc['id']} ({doc['text_type']}): {doc['text_length']:,} chars")
            if len(large_docs) > 10:
                print(f"  ... and {len(large_docs) - 10} more")
        else:
            print("No large text documents found")
        
        # Perform cleanup
        print(f"\n🧹 Cleaning up large text fields...")
        cleanup_stats = cleaner.cleanup_large_texts(
            min_length=args.min_length, 
            dry_run=args.dry_run
        )
        
        if cleanup_stats.get('error'):
            print(f"❌ Cleanup failed: {cleanup_stats['error']}")
            sys.exit(1)
        
        print(f"  Documents found: {cleanup_stats['documents_found']:,}")
        print(f"  Documents removed: {cleanup_stats['documents_removed']:,}")
        print(f"  Bytes freed: {cleanup_stats['bytes_freed']:,}")
        print(f"  Estimated size reduction: {cleanup_stats['estimated_size_reduction_mb']:.1f} MB")
        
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
