from neo4j import GraphDatabase
import os
from dotenv import load_dotenv

load_dotenv()
driver = GraphDatabase.driver(os.getenv('NEO4J_URI'), auth=(os.getenv('NEO4J_USERNAME'), os.getenv('NEO4J_PASSWORD')))

with driver.session() as session:
    # Check documents in database
    result = session.run('MATCH (d:Document) RETURN d.name as name, d.patent_application as app ORDER BY d.name')
    docs = result.data()
    
    print("Documents in database:")
    for doc in docs:
        print(f"  {doc['name']} (App: {doc['app']})")
    
    # Check entities per document
    print(f"\nEntities per document:")
    for doc in docs:
        result = session.run("""
            MATCH (e:Entity)-[:PART_OF]->(d:Document {name: $doc_name})
            RETURN count(e) as entity_count
        """, doc_name=doc['name'])
        count = result.single()['entity_count']
        print(f"  {doc['name']}: {count} entities")
    
    # Check for entities that appear in multiple documents (should be through cross-document relationships)
    result = session.run("""
        MATCH (e:Entity)-[:PART_OF]->(d:Document)
        WITH e.name as entity_name, collect(DISTINCT d.name) as docs
        WHERE size(docs) > 1
        RETURN entity_name, docs
        ORDER BY size(docs) DESC, entity_name
    """)
    multi_doc_entities = result.data()
    
    print(f"\nEntities appearing in multiple documents: {len(multi_doc_entities)}")
    for entity in multi_doc_entities[:10]:  # Show first 10
        print(f"  '{entity['entity_name']}' in: {', '.join(entity['docs'])}")

driver.close() 