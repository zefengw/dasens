from neo4j import GraphDatabase
import os
from dotenv import load_dotenv

load_dotenv()
driver = GraphDatabase.driver(os.getenv('NEO4J_URI'), auth=(os.getenv('NEO4J_USERNAME'), os.getenv('NEO4J_PASSWORD')))

with driver.session() as session:
    # Count total entities
    result = session.run('MATCH (e:Entity) RETURN count(e) as total')
    total_entities = result.single()['total']
    
    # Count relationships
    result = session.run('MATCH ()-[r]->() RETURN count(r) as total')
    total_relationships = result.single()['total']
    
    # Check for self-referential relationships
    result = session.run('MATCH (e:Entity)-[r]->(e) RETURN e.name, type(r), count(*) as count ORDER BY count DESC')
    self_refs = result.data()
    
    print(f'Actual entities in DB: {total_entities}')
    print(f'Actual relationships in DB: {total_relationships}')
    print(f'Self-referential relationships: {len(self_refs)}')
    
    if self_refs:
        print('\nSelf-referential relationships found:')
        for ref in self_refs[:10]:
            print(f'  "{ref["e.name"]}" -[{ref["type(r)"]}]-> itself ({ref["count"]} times)')
    
    # Check relationship types
    result = session.run('MATCH ()-[r]->() RETURN type(r) as rel_type, count(*) as count ORDER BY count DESC')
    rel_types = result.data()
    
    print(f'\nRelationship types:')
    for rel in rel_types:
        print(f'  {rel["rel_type"]}: {rel["count"]}')
    
    # Check for duplicate entity names (should be 0 due to constraint)
    result = session.run('MATCH (e:Entity) WITH e.name as name, collect(e) as entities WHERE size(entities) > 1 RETURN name, size(entities) as count')
    duplicates = result.data()
    
    print(f'\nDuplicate entity names: {len(duplicates)}')
    for dup in duplicates:
        print(f'  "{dup["name"]}" appears {dup["count"]} times')

driver.close() 