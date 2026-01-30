from neo4j import GraphDatabase
import os
from dotenv import load_dotenv

load_dotenv()
driver = GraphDatabase.driver(os.getenv('NEO4J_URI'), auth=(os.getenv('NEO4J_USERNAME'), os.getenv('NEO4J_PASSWORD')))

with driver.session() as session:
    result = session.run('SHOW CONSTRAINTS')
    print('Current constraints:')
    for record in result:
        print(record)
        
    result2 = session.run('SHOW INDEXES')
    print('\nCurrent indexes:')
    for record in result2:
        print(record)

driver.close() 