"""
================================================================================
NEO4J ENTITY INSPECTION UTILITY
================================================================================

OVERVIEW:
This database inspection utility analyzes the current state of Entity nodes
in the Neo4j knowledge graph. It provides detailed information about entity
distribution, identifies potential data quality issues, and helps monitor
the health of the knowledge graph structure.

PRIMARY FUNCTION:
- Retrieves and analyzes all Entity nodes from Neo4j database
- Identifies duplicate entity names that may indicate data quality issues
- Provides statistical overview of entity distribution and types
- Shows sample entities for manual verification
- Helps detect entity deduplication problems
- Monitors overall knowledge graph entity health

RELATIONSHIP TO OTHER FILES:
- INSPECTS DATA FROM: All knowledge graph builders that create entities:
  * label_json.py (invention entity processing)
  * label.py (patent document entity processing)  
  * extract.py (advanced entity extraction)
- DATABASE UTILITY: Part of database inspection utilities group with:
  * check_*.py files (various database inspection tools)
  * cleanup_*.py files (database maintenance utilities)
- QUALITY ASSURANCE FOR: Entity deduplication and data integrity

KEY ANALYSIS FEATURES:
- Entity Enumeration: Lists all entities with ID, name, and type
- Duplicate Detection: Identifies entities with identical names
- Statistical Summary: Total entity count and duplicate statistics
- Sample Display: Shows first 10 entities for quick verification
- Type Distribution: Analysis of entity types if available
- Data Quality Assessment: Flags potential issues for investigation

DUPLICATE DETECTION LOGIC:
- Scans all entity names for exact matches
- Reports count of duplicate instances per name
- Shows entity IDs and types for duplicate names
- Helps identify entity deduplication failures
- Useful for debugging entity creation logic

TYPICAL USAGE SCENARIOS:
- After running knowledge graph processing to verify results
- When investigating unexpected entity counts or relationships
- For quality assurance of entity deduplication logic
- During debugging of knowledge graph building processes
- To monitor database growth and entity distribution
- Before and after cleanup operations

OUTPUT INFORMATION:
1. Total Entity Count: Overall number of entities in database
2. Duplicate Analysis: Count and details of duplicate entity names
3. Duplicate Listing: Specific instances of entities with same names
4. Sample Entities: First 10 entities for manual inspection
5. Entity Details: ID, name, and type for each entity

QUALITY INDICATORS:
- Zero duplicates: Good entity deduplication working correctly
- Many duplicates: Potential issues with deduplication logic
- Unexpected entity counts: May indicate processing problems
- Missing entity types: Possible data quality issues

CONFIGURATION:
- Uses environment variables for Neo4j connection
- Requires .env file with database credentials
- No additional configuration parameters needed
- Automatically connects and queries current database state

DEPENDENCIES:
- Neo4j Python driver for database queries
- python-dotenv for environment variable management
- Standard Python libraries for data analysis

INTEGRATION WITH OTHER UTILITIES:
- Run after reset_db.py to verify clean state
- Use before cleanup operations to understand current state
- Combine with other check_*.py utilities for comprehensive analysis
- Helpful for debugging results from any knowledge graph builder

INTERPRETATION GUIDE:
- High duplicate counts may indicate entity deduplication problems
- Consistent entity types suggest good data structure
- Sample entities should show relevant technical terminology
- Entity IDs should follow expected format for the system

================================================================================
"""

from neo4j import GraphDatabase
import os
from dotenv import load_dotenv

load_dotenv()
driver = GraphDatabase.driver(os.getenv('NEO4J_URI'), auth=(os.getenv('NEO4J_USERNAME'), os.getenv('NEO4J_PASSWORD')))

with driver.session() as session:
    result = session.run('MATCH (e:Entity) RETURN e.id, e.name, e.type ORDER BY e.name')
    print('Current entities:')
    entities = []
    for record in result:
        entities.append((record['e.id'], record['e.name'], record['e.type']))
        
    # Check for duplicate names
    names = [e[1] for e in entities]
    duplicates = set([name for name in names if names.count(name) > 1])
    
    print(f"Total entities: {len(entities)}")
    print(f"Duplicate names: {len(duplicates)}")
    
    if duplicates:
        print("\nDuplicate entity names found:")
        for name in duplicates:
            matching = [e for e in entities if e[1] == name]
            print(f"  '{name}': {len(matching)} instances")
            for e in matching:
                print(f"ID: {e[0]}, Type: {e[2]}")
    
    # Show some recent entities
    print(f"\nFirst 10 entities:")
    for i, entity in enumerate(entities[:10]):
        print(f"  {entity[0]} | {entity[1]} | {entity[2]}")

driver.close() 