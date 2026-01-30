import os
from dotenv import load_dotenv
from label import PatentKnowledgeGraphBuilder, process_single_document, analyze_patent_with_llm

load_dotenv()

# Process an alternative document
pdf_path = "Patents/Patent_18844745_11.pdf"  # Try this document instead

try:
    # Initialize knowledge graph builder
    kg_builder = PatentKnowledgeGraphBuilder(
        os.getenv("NEO4J_URI"), 
        os.getenv("NEO4J_USERNAME"), 
        os.getenv("NEO4J_PASSWORD")
    )
    
    # First, check if we can extract text from this document
    from label import extract_text_from_pdf
    text = extract_text_from_pdf(pdf_path)
    print(f"Extracted {len(text)} characters from {pdf_path}")
    
    if len(text) > 0:
        # Process the document
        print(f"\nProcessing document: {os.path.basename(pdf_path)}")
        result = process_single_document(pdf_path, kg_builder)
        
        print(f"\nProcessed {len(result['entities'])} entities and {len(result['relationships'])} relationships")
    else:
        print("Text extraction failed, cannot process document")
    
    # Run check_docs.py to see the full results
    print("\nRunning document checks to verify entity reuse...")
    os.system("python check_docs.py")
    
    kg_builder.close()
    
except Exception as e:
    print(f"\nERROR: {e}")
    import traceback
    traceback.print_exc() 