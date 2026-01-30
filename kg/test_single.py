import os
from dotenv import load_dotenv
from label import PatentKnowledgeGraphBuilder, process_single_document

load_dotenv()

# Process just the specification document
pdf_path = "Patents/Patent_18844745_12.pdf"  # Specification

try:
    # Initialize knowledge graph builder
    kg_builder = PatentKnowledgeGraphBuilder(
        os.getenv("NEO4J_URI"), 
        os.getenv("NEO4J_USERNAME"), 
        os.getenv("NEO4J_PASSWORD")
    )
    
    # Process the document
    print(f"\nProcessing document: {os.path.basename(pdf_path)}")
    result = process_single_document(pdf_path, kg_builder)
    
    kg_builder.close()
    
    print(f"\nProcessed {len(result['entities'])} entities and {len(result['relationships'])} relationships")
    
except Exception as e:
    print(f"\nERROR: {e}")
    import traceback
    traceback.print_exc() 