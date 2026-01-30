"""
================================================================================
NEO4J DATABASE RESET UTILITY
================================================================================

OVERVIEW:
This utility script provides a clean slate for Neo4j database operations by
completely resetting the database state. It removes all nodes, relationships,
and recreates necessary constraints for fresh knowledge graph processing.

PRIMARY FUNCTION:
- Deletes all nodes and relationships from Neo4j database
- Removes outdated or problematic constraints
- Recreates essential constraints for knowledge graph structure
- Provides clean database state for new processing sessions
- Reports deletion and constraint creation statistics

RELATIONSHIP TO OTHER FILES:
- SUPPORTS: All knowledge graph builders (label_json.py, label.py, extract.py)
- DATABASE UTILITY: Part of database management utilities group with:
  * cleanup_*.py files (specific cleanup operations)
  * check_*.py files (database inspection utilities)
- COMPLEMENTARY TO: Other database maintenance scripts

KEY OPERATIONS:
1. Complete Node Deletion: Removes all nodes of any type
2. Relationship Deletion: DETACH DELETE removes all relationships
3. Constraint Management: Drops outdated constraints, creates new ones
4. Statistics Reporting: Shows count of deleted nodes
5. Constraint Recreation: Sets up required uniqueness constraints

CONSTRAINTS MANAGED:
- Document.name uniqueness for patent documents
- Removes legacy Entity.id constraints that are no longer needed
- Prepares database for current entity deduplication approach

TYPICAL USAGE SCENARIOS:
- Before starting fresh knowledge graph processing
- When database becomes corrupted or inconsistent
- During development/testing cycles
- When switching between different processing approaches
- For cleaning up experimental or test data

SAFETY CONSIDERATIONS:
⚠️  WARNING: This script PERMANENTLY DELETES ALL DATA in the Neo4j database.
- Use only when you want to completely start over
- Ensure you have backups if any data needs to be preserved
- Verify database connection settings before running
- Consider using more selective cleanup utilities for partial resets

WORKFLOW:
1. Connect to Neo4j database using environment credentials
2. Execute DETACH DELETE to remove all nodes and relationships
3. Drop any legacy constraints that might cause conflicts
4. Create fresh constraints for current schema requirements
5. Report completion status and statistics

CONFIGURATION:
- Uses environment variables for Neo4j connection (NEO4J_URI, username, password)
- Requires .env file with database credentials
- No additional configuration needed

OUTPUT:
- Reports number of nodes/relationships deleted
- Shows constraint management operations
- Confirms successful database reset completion

DEPENDENCIES:
- Neo4j Python driver for database operations
- python-dotenv for environment variable management
- Proper Neo4j database access credentials

RELATED OPERATIONS:
- Use check_entities.py to verify database state after reset
- Use specific cleanup_*.py scripts for targeted cleaning
- Combine with constraint checking utilities for validation

================================================================================
"""

from neo4j import GraphDatabase
import os
from dotenv import load_dotenv

load_dotenv()
driver = GraphDatabase.driver(os.getenv('NEO4J_URI'), auth=(os.getenv('NEO4J_USERNAME'), os.getenv('NEO4J_PASSWORD')))

with driver.session() as session:
    print("Resetting Neo4j database...")
    
    # Delete all nodes and relationships
    result = session.run("""
        MATCH (n)
        DETACH DELETE n
        RETURN count(n) as deleted
    """)
    deleted = result.single()['deleted']
    print(f"Deleted {deleted} nodes and their relationships")
    
    # Recreate constraints
    try:
        session.run("DROP CONSTRAINT constraint_1ed05907 IF EXISTS")
        print("Dropped old Entity.id constraint")
    except Exception as e:
        print(f"Note: {e}")
    
    session.run("CREATE CONSTRAINT IF NOT EXISTS FOR (d:Document) REQUIRE d.name IS UNIQUE")
    print("Created Document.name uniqueness constraint")
    
    print("Database reset completed!")

driver.close() 