from neo4j import GraphDatabase
import os
from dotenv import load_dotenv

load_dotenv()
driver = GraphDatabase.driver(os.getenv('NEO4J_URI'), auth=(os.getenv('NEO4J_USERNAME'), os.getenv('NEO4J_PASSWORD')))

with driver.session() as session:
    # Check documents in database
    result = session.run('MATCH (d:Document) RETURN d.name as name, d.patent_application as app ORDER BY d.name')
    docs = result.data()
    
    print(f"{'='*80}")
    print("KNOWLEDGE GRAPH ANALYSIS RESULTS")
    print(f"{'='*80}")
    
    print(f"\nDocuments in database: {len(docs)}")
    for doc in docs:
        print(f"  • {doc['name']} (App: {doc['app']})")
    
    # Check entities per document
    print(f"\nEntities per document:")
    for doc in docs:
        result = session.run("""
            MATCH (e:Entity)-[:PART_OF]->(d:Document {name: $doc_name})
            RETURN count(e) as entity_count
        """, doc_name=doc['name'])
        count = result.single()['entity_count']
        print(f"  • {doc['name']}: {count} entities")
    
    # Check total entities
    result = session.run('MATCH (e:Entity) RETURN count(e) as count')
    total_entities = result.single()['count']
    print(f"\nTotal unique entities: {total_entities}")
    
    # Check relationship types
    result = session.run("""
        MATCH ()-[r]->()
        WHERE type(r) <> 'PART_OF'
        RETURN type(r) as type, count(r) as count
        ORDER BY count DESC
    """)
    rel_types = result.data()
    
    print(f"\nRelationship types:")
    for rel in rel_types:
        print(f"  • {rel['type']}: {rel['count']}")
    
    # Check for entities that appear in multiple documents
    result = session.run("""
        MATCH (e:Entity)-[:PART_OF]->(d:Document)
        WITH e.name as entity_name, collect(DISTINCT d.name) as docs
        WHERE size(docs) > 1
        RETURN entity_name, docs, size(docs) as doc_count
        ORDER BY doc_count DESC, entity_name
        LIMIT 15
    """)
    shared_entities = result.data()
    
    print(f"\nTop entities appearing in multiple documents: {len(shared_entities)}")
    for entity in shared_entities:
        print(f"  • '{entity['entity_name']}' in {entity['doc_count']} docs: {', '.join(entity['docs'])}")
    
    # Check for cross-document relationships
    result = session.run("""
        MATCH (e1:Entity)-[r]->(e2:Entity)
        WHERE type(r) <> 'PART_OF'
        MATCH (e1)-[:PART_OF]->(d1:Document)
        MATCH (e2)-[:PART_OF]->(d2:Document)
        WHERE d1.name <> d2.name
        RETURN type(r) as relationship, e1.name as from_entity, e2.name as to_entity, 
               d1.name as from_doc, d2.name as to_doc
        LIMIT 10
    """)
    cross_doc_rels = result.data()
    
    print(f"\nSample cross-document relationships:")
    for rel in cross_doc_rels:
        print(f"  • [{rel['from_doc']}] '{rel['from_entity']}' -[{rel['relationship']}]-> '{rel['to_entity']}' [{rel['to_doc']}]")

driver.close() 