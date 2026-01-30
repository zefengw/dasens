from neo4j import GraphDatabase
import os
from dotenv import load_dotenv

load_dotenv()
driver = GraphDatabase.driver(os.getenv('NEO4J_URI'), auth=(os.getenv('NEO4J_USERNAME'), os.getenv('NEO4J_PASSWORD')))

with driver.session() as session:
    print("Cleaning up problematic relationships...")
    
    # Remove self-referential relationships
    result = session.run('MATCH (e:Entity)-[r]->(e) DELETE r RETURN count(r) as deleted')
    self_refs_deleted = result.single()['deleted']
    print(f"Deleted {self_refs_deleted} self-referential relationships")
    
    # Remove excessive COMPLEMENTS relationships (keep only a reasonable number)
    result = session.run('''
        MATCH (a:Entity)-[r:COMPLEMENTS]->(b:Entity)
        WITH a, b, collect(r) as rels
        WHERE size(rels) > 1
        FOREACH (rel in rels[1..] | DELETE rel)
        RETURN count(*) as cleaned
    ''')
    complements_cleaned = result.single()['cleaned']
    print(f"Cleaned up {complements_cleaned} duplicate COMPLEMENTS relationships")
    
    # Get final counts
    result = session.run('MATCH ()-[r]->() RETURN count(r) as total')
    total_relationships = result.single()['total']
    
    result = session.run('MATCH (e:Entity) RETURN count(e) as total')
    total_entities = result.single()['total']
    
    print(f"\nFinal counts:")
    print(f"Entities: {total_entities}")
    print(f"Relationships: {total_relationships}")

driver.close() 