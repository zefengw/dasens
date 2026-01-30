import os
from dotenv import load_dotenv
from label import PatentKnowledgeGraphBuilder, process_single_document

load_dotenv()

# Process documents in a specific order
pdf_paths = [
    # Process specification first (has most entities)
    "Patents/Patent_18844745_12.pdf",  # Specification
    
    # Process claims next (should reuse entities from specification)
    "Patents/Patent_18844745_9.pdf",   # Claims
    
    # Process other documents
    "Patents/Patent_18844745_11.pdf",
    "Patents/Patent_18844745_2.pdf"
]

try:
    # Initialize knowledge graph builder
    kg_builder = PatentKnowledgeGraphBuilder(
        os.getenv("NEO4J_URI"), 
        os.getenv("NEO4J_USERNAME"), 
        os.getenv("NEO4J_PASSWORD")
    )
    
    all_results = []
    
    # Process each document in order
    for i, pdf_path in enumerate(pdf_paths):
        print(f"\n{'#'*80}")
        print(f"PROCESSING DOCUMENT {i+1}/{len(pdf_paths)}: {os.path.basename(pdf_path)}")
        print(f"{'#'*80}")
        
        if not os.path.exists(pdf_path):
            print(f"ERROR: File not found: {pdf_path}")
            continue
        
        try:
            result = process_single_document(pdf_path, kg_builder)
            all_results.append({
                'document': os.path.basename(pdf_path),
                'entities': len(result['entities']),
                'relationships': len(result['relationships'])
            })
        except Exception as e:
            print(f"ERROR processing {pdf_path}: {e}")
            import traceback
            traceback.print_exc()
            continue
    
    kg_builder.close()
    
    # Final summary
    print(f"\n{'='*80}")
    print("FINAL SUMMARY")
    print(f"{'='*80}")
    print(f"Successfully processed {len(all_results)} documents:")
    
    total_entities = 0
    total_relationships = 0
    
    for result in all_results:
        print(f"• {result['document']}: {result['entities']} entities, {result['relationships']} relationships")
        total_entities += result['entities']
        total_relationships += result['relationships']
    
    print(f"\nTotal: {total_entities} entities, {total_relationships} relationships")
    print("Cross-document relationships have been automatically detected and created.")
    print("You can now query your Neo4j database to explore the comprehensive knowledge graph.")
    print(f"{'='*80}")
    
except Exception as e:
    print(f"\nERROR: {e}")
    import traceback
    traceback.print_exc() 