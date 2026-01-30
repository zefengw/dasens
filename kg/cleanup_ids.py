from neo4j import GraphDatabase
import os
from dotenv import load_dotenv

load_dotenv()
driver = GraphDatabase.driver(os.getenv('NEO4J_URI'), auth=(os.getenv('NEO4J_USERNAME'), os.getenv('NEO4J_PASSWORD')))

with driver.session() as session:
    print("Cleaning up old custom ID system...")
    
    # Drop the old custom ID constraint
    try:
        session.run("DROP CONSTRAINT constraint_1ed05907 IF EXISTS")
        print("Dropped old Entity.id constraint")
    except Exception as e:
        print(f"Note: {e}")
    
    # Remove custom id property from entities
    result = session.run("MATCH (e:Entity) REMOVE e.id RETURN count(e) as updated")
    updated = result.single()['updated']
    print(f"Removed custom id property from {updated} entities")
    
    # Remove section document nodes (keep only main document nodes)
    result = session.run("""
        MATCH (d:Document)
        WHERE d.name CONTAINS '_Abstract' OR d.name CONTAINS '_Drawing' OR 
              d.name CONTAINS '_Claims' OR d.name CONTAINS '_Specification' OR
              d.name CONTAINS '_Background'
        DETACH DELETE d
        RETURN count(d) as deleted
    """)
    deleted_sections = result.single()['deleted']
    print(f"Deleted {deleted_sections} section document nodes")
    
    # Update remaining document nodes with patent application info
    result = session.run("""
        MATCH (d:Document)
        WHERE d.name STARTS WITH 'Patent_' AND d.patent_application IS NULL
        WITH d, split(d.name, '_') as parts
        WHERE size(parts) >= 3
        SET d.patent_application = parts[1]
        RETURN count(d) as updated
    """)
    updated_docs = result.single()['updated']
    print(f"Updated {updated_docs} documents with patent application numbers")
    
    # Get final counts
    result = session.run('MATCH (d:Document) RETURN count(d) as total')
    total_docs = result.single()['total']
    
    result = session.run('MATCH (e:Entity) RETURN count(e) as total')
    total_entities = result.single()['total']
    
    result = session.run('MATCH ()-[r]->() RETURN count(r) as total')
    total_relationships = result.single()['total']
    
    print(f"\nFinal counts:")
    print(f"Documents: {total_docs}")
    print(f"Entities: {total_entities}")
    print(f"Relationships: {total_relationships}")

driver.close() 