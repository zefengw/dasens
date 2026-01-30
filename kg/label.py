"""
================================================================================
PATENT KNOWLEDGE GRAPH BUILDER - PDF DOCUMENT PROCESSOR
================================================================================

OVERVIEW:
This is the core knowledge graph builder for processing patent documents from
PDF files. It extracts text from PDFs and creates patent knowledge graphs in 
Neo4j by identifying technical entities and their relationships.

PRIMARY FUNCTION:
- Extracts text from PDF patent documents using pdfplumber
- Processes documents in chunks for LLM analysis due to token limits
- Creates Document nodes (patents) linked to Entity nodes via PART_OF relationships  
- Establishes semantic relationships between entities within and across documents
- Handles cross-document analysis to find relationships between different patents
- Supports both specification and drawing document types

RELATIONSHIP TO OTHER FILES:
- CORE GROUP: Part of the core knowledge graph builders along with:
  * label_json.py (structured JSON invention processing)
  * extract.py (advanced PDF extraction with GROBID)
- COMPARED TO: Different from label_json.py in several ways:
  * Works with PDF files (vs structured JSON input)
  * Creates Document nodes (vs Invention nodes)
  * Uses PART_OF relationships (vs CONTAINS relationships)
  * Focuses on patent-specific terminology and structures
- TESTS: Tested by:
  * Various test_*.py files for specific patent processing scenarios
  * debug_pdf_extraction.py for PDF text extraction debugging

KEY DIFFERENCES FROM OTHER PROCESSORS:
- PDF text extraction and preprocessing for patent documents
- Document-centric approach (Document -> PART_OF -> Entities)
- Cross-document relationship analysis for patent portfolios
- Chunk-based processing to handle large patent documents
- Patent application number extraction and tracking
- Specialized entity types for patent terminology

TYPICAL WORKFLOW:
1. Extract text from PDF using pdfplumber
2. Split text into manageable chunks for LLM processing
3. Extract entities and relationships from each chunk using OpenAI
4. Create document node with patent metadata
5. Create entity nodes with deduplication by name
6. Establish PART_OF relationships (Entity -> Document)
7. Create semantic relationships between entities
8. Analyze cross-document relationships with existing patents
9. Return processing statistics and entity/relationship counts

DOCUMENT TYPES SUPPORTED:
- Patent specifications (technical descriptions)
- Patent drawings (with extractable text)
- Mixed patent document types

ENTITY TYPES EXTRACTED:
DEVICE, COMPONENT, METHOD, FUNCTION, MATERIAL, PROCESS, SYSTEM, and other
patent-specific technical terminology

RELATIONSHIP TYPES CREATED:
RELATED_TO, COMPLEMENTS, and various semantic relationships between technical
components and processes described in patents

USAGE:
Designed for batch processing of patent PDF files. Requires proper PDF text
extraction capabilities and handles both text-based and scanned PDFs.

DEPENDENCIES:
- pdfplumber for PDF text extraction
- OpenAI API for entity/relationship extraction  
- Neo4j database for knowledge graph storage
- python-dotenv for environment configuration

DEBUGGING:
Use debug_pdf_extraction.py to diagnose PDF text extraction issues before
processing documents with this system.

================================================================================
"""

import pdfplumber
import os
import re
from dotenv import load_dotenv
from openai import OpenAI
import json
from neo4j import GraphDatabase

# Load environment variables from .env file
load_dotenv()

# Get API key from environment variables
api_key = os.getenv("OPENAI_API_KEY")
if not api_key:
    raise ValueError("OPENAI_API_KEY not found in environment variables. Please add it to .env file.")

client = OpenAI(api_key=api_key)

class PatentKnowledgeGraphBuilder:
    """Knowledge Graph Builder for creating patent knowledge graphs in Neo4j.
    
    This class handles the creation of Document nodes, Entity nodes, and their relationships
    following the pattern: Document -> PART_OF -> Entities -> Semantic Relationships
    """
    def __init__(self, uri, user, password):
        """Initialize connection to Neo4j database."""
        self.driver = GraphDatabase.driver(uri, auth=(user, password))
        self._create_constraints()
        
    def close(self):
        self.driver.close()

    def _create_constraints(self):
        """Create unique constraints for nodes."""
        with self.driver.session() as session:
            # Create constraints for unique identification
            session.run("CREATE CONSTRAINT IF NOT EXISTS FOR (d:Document) REQUIRE d.name IS UNIQUE")
            # Entity uniqueness is now based on name only (no custom id property)

    def create_document_node(self, session, doc_name, doc_type="Patent"):
        """Create a document node in the knowledge graph."""
        # Extract patent application number from document name
        # Format: Patent_<application_number>_<document_number>
        parts = doc_name.split('_')
        if len(parts) >= 3 and parts[0] == "Patent":
            patent_app_number = parts[1]
        else:
            patent_app_number = "Unknown"
        
        session.run("""
            MERGE (d:Document {name: $name})
            SET d.type = $type, d.patent_application = $patent_app
            RETURN d
        """, name=doc_name, type=doc_type, patent_app=patent_app_number)
        print(f"Created document node: {doc_name} (Patent Application: {patent_app_number})")

    def create_entity_node(self, session, entity_name, entity_type):
        """Create an entity node in the knowledge graph."""
        try:
            # First check if an entity with this name already exists
            existing = session.run("""
                MATCH (e:Entity {name: $name})
                RETURN elementId(e) as existing_id
                LIMIT 1
            """, name=entity_name).single()
            
            if existing:
                # Entity with this name already exists, return the existing element ID
                print(f"Entity '{entity_name}' already exists with ID: {existing['existing_id']}")
                return existing['existing_id']
            else:
                # Create new entity using Neo4j's native element ID system
                result = session.run("""
                    CREATE (e:Entity {name: $name, type: $type})
                    RETURN elementId(e) as new_id
                """, name=entity_name, type=entity_type)
                new_id = result.single()['new_id']
                return new_id
                
        except Exception as e:
            print(f"Error creating entity node - Name: {entity_name}, Type: {entity_type}")
            print(f"Error details: {e}")
            raise

    def create_part_of_relationship(self, session, entity_id, document_name):
        """Create PART_OF relationship between entity and document."""
        session.run("""
            MATCH (e:Entity), (d:Document {name: $doc_name})
            WHERE elementId(e) = $entity_id
            MERGE (e)-[:PART_OF]->(d)
        """, entity_id=entity_id, doc_name=document_name)

    def create_semantic_relationship(self, session, from_entity_id, to_entity_id, relationship_type):
        """Create semantic relationship between entities."""
        session.run(f"""
            MATCH (a:Entity), (b:Entity)
            WHERE elementId(a) = $from_id AND elementId(b) = $to_id
            MERGE (a)-[:{relationship_type}]->(b)
        """, from_id=from_entity_id, to_id=to_entity_id)

    def find_cross_document_relationships(self, session, new_doc_name, new_entities, entity_id_mapping):
        """Find and create relationships between entities from different documents."""
        print("Analyzing cross-document relationships...")
        
        # Get existing entities from other documents (excluding current document)
        existing_entities = session.run("""
            MATCH (e:Entity)-[:PART_OF]->(d:Document)
            WHERE d.name <> $doc_name AND d.type = 'Patent'
            RETURN elementId(e) as id, e.name as name, e.type as type, d.name as doc_name
        """, doc_name=new_doc_name).data()
        
        if not existing_entities:
            print("No existing documents found for cross-document analysis")
            return []
        
        cross_relationships = []
        
        # Compare new entities with existing ones from OTHER documents only
        for new_entity in new_entities:
            actual_new_id = entity_id_mapping[new_entity["id"]]
            
            for existing_entity in existing_entities:
                # Skip if it's the same entity (shouldn't happen, but safety check)
                if actual_new_id == existing_entity["id"]:
                    continue
                
                # Check for similar entities (same name with high similarity)
                if (new_entity["name"].lower() == existing_entity["name"].lower() or
                    (new_entity["type"] == existing_entity["type"] and 
                     self._entities_are_similar(new_entity["name"], existing_entity["name"]))):
                    
                    # Create RELATED_TO relationship between similar entities
                    cross_relationships.append({
                        "from_entity": actual_new_id,
                        "to_entity": existing_entity["id"],
                        "relationship_type": "RELATED_TO",
                        "reason": f"Similar entity across documents"
                    })
                
                # Check for complementary relationships (be more selective)
                elif self._are_complementary_entities(new_entity, existing_entity):
                    cross_relationships.append({
                        "from_entity": actual_new_id,
                        "to_entity": existing_entity["id"],
                        "relationship_type": "COMPLEMENTS",
                        "reason": f"Complementary entities across document types"
                    })
        
        # Create the cross-document relationships (avoid duplicates)
        created_relationships = set()
        for rel in cross_relationships:
            rel_key = (rel["from_entity"], rel["to_entity"], rel["relationship_type"])
            if rel_key not in created_relationships:
                self.create_semantic_relationship(
                    session,
                    rel["from_entity"],
                    rel["to_entity"],
                    rel["relationship_type"]
                )
                created_relationships.add(rel_key)
        
        print(f"Created {len(created_relationships)} cross-document relationships")
        return list(created_relationships)
    
    def _entities_are_similar(self, name1, name2):
        """Check if two entity names are similar enough to be related."""
        # Simple similarity check - can be enhanced with more sophisticated NLP
        words1 = set(name1.lower().split())
        words2 = set(name2.lower().split())
        
        # If they share significant words, consider them similar
        intersection = words1.intersection(words2)
        union = words1.union(words2)
        
        if len(union) == 0:
            return False
        
        similarity = len(intersection) / len(union)
        return similarity > 0.5  # 50% word overlap threshold
    
    def _are_complementary_entities(self, entity1, entity2):
        """Check if entities are complementary (e.g., specification describes what drawing shows)."""
        # Define complementary relationships - be more selective
        complementary_pairs = [
            ("DEVICE", "COMPONENT"),
            ("METHOD", "DEVICE"),
            ("FUNCTION", "DEVICE")
        ]
        
        type1, type2 = entity1["type"], entity2["type"]
        
        # Only create COMPLEMENTS if types are complementary AND names are somewhat related
        if (type1, type2) in complementary_pairs or (type2, type1) in complementary_pairs:
            # Additional check: entities should have some semantic relationship
            # (share at least one significant word)
            words1 = set(entity1["name"].lower().split())
            words2 = set(entity2["name"].lower().split())
            
            # Remove common stop words
            stop_words = {"the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for", "of", "with", "by"}
            words1 = words1 - stop_words
            words2 = words2 - stop_words
            
            # Check if they share meaningful words
            intersection = words1.intersection(words2)
            return len(intersection) > 0
        
        return False

    def import_patent_knowledge_graph(self, doc_name, extracted_data):
        """Import complete patent knowledge graph with proper structure and cross-document analysis."""
        try:
            with self.driver.session() as session:
                # 1. Create main document node
                self.create_document_node(session, doc_name)
                
                # 2. Process entities - create new ones and track existing ones
                entity_id_mapping = {}
                new_entity_count = 0
                existing_entity_count = 0
                
                for entity in extracted_data["entities"]:
                    if entity.get('existing', False):
                        # This entity already exists in the database, use its ID
                        entity_id = entity_id_mapping.get(entity["id"], None)
                        if not entity_id:
                            # Look up by name if needed
                            record = self._find_similar_entity(session, entity["name"], entity["type"])
                            if record:
                                entity_id = record["id"]
                                entity_id_mapping[entity["id"]] = entity_id
                                print(f"Matched entity '{entity['name']}' to existing entity '{record['name']}'")
                                existing_entity_count += 1
                    else:
                        # Create new entity
                        entity_id = self.create_entity_node(
                            session,
                            entity["name"],
                            entity["type"]
                        )
                        entity_id_mapping[entity["id"]] = entity_id
                        new_entity_count += 1
                
                # 3. Create PART_OF relationships (entities to document)
                for entity in extracted_data["entities"]:
                    actual_entity_id = entity_id_mapping.get(entity["id"])
                    if actual_entity_id:
                        # Connect to main document only
                        self.create_part_of_relationship(session, actual_entity_id, doc_name)
                
                # 4. Create semantic relationships between entities (avoid duplicates and self-references)
                created_semantic_rels = set()
                for relation in extracted_data["relationships"]:
                    from_id = entity_id_mapping.get(relation["from_entity"])
                    to_id = entity_id_mapping.get(relation["to_entity"])
                    
                    # Skip if we couldn't map the IDs
                    if not from_id or not to_id:
                        continue
                        
                    # Skip self-referential relationships
                    if from_id == to_id:
                        continue
                    
                    # Skip duplicate relationships
                    rel_key = (from_id, to_id, relation["relationship_type"])
                    if rel_key not in created_semantic_rels:
                        self.create_semantic_relationship(
                            session,
                            from_id,
                            to_id,
                            relation["relationship_type"]
                        )
                        created_semantic_rels.add(rel_key)
                
                # 5. Find and create cross-document relationships
                cross_rels = self.find_cross_document_relationships(session, doc_name, extracted_data["entities"], entity_id_mapping)
                
                print(f"Successfully imported patent knowledge graph for: {doc_name}")
                print(f"- Processed {len(extracted_data['entities'])} entities ({new_entity_count} new, {existing_entity_count} existing)")
                print(f"- Created {len(created_semantic_rels)} semantic relationships (from {len(extracted_data['relationships'])} extracted)")
                print(f"- Created {len(cross_rels) if cross_rels else 0} cross-document relationships")
                        
        except Exception as e:
            print(f"Error importing patent knowledge graph: {e}")
            import traceback
            traceback.print_exc()
            raise

    def _find_similar_entity(self, session, entity_name, entity_type=None):
        """Find a similar entity in the database by name and type."""
        # First try exact match
        result = session.run("""
            MATCH (e:Entity)
            WHERE toLower(e.name) = toLower($name)
            RETURN elementId(e) as id, e.name as name, e.type as type
            LIMIT 1
        """, name=entity_name)
        
        record = result.single()
        if record:
            return record
        
        # If no exact match and we know the type, try similar names with same type
        if entity_type:
            result = session.run("""
                MATCH (e:Entity)
                WHERE e.type = $type AND 
                      (toLower(e.name) CONTAINS toLower($name) OR 
                       toLower($name) CONTAINS toLower(e.name))
                RETURN elementId(e) as id, e.name as name, e.type as type
                LIMIT 1
            """, name=entity_name, type=entity_type)
            
            record = result.single()
            if record:
                return record
        
        # No match found
        return None

# Enhanced prompt for patent-specific NER and RE
PATENT_ANALYSIS_PROMPT = """
You are an expert patent analyzer who extracts structured technical information from patent documents.

Your task is to extract key technical entities and their relationships from a patent document
and output them in a valid JSON format that will be used to build a knowledge graph.

Follow this exact JSON structure:
{
  "entities": [
    {
      "id": "E1",
      "name": "lithium-ion battery",
      "type": "DEVICE",
      "document_sections": ["Specification", "Drawing", "Claims"]
    },
    {
      "id": "E2", 
      "name": "silicon anode",
      "type": "COMPONENT",
      "document_sections": ["Specification", "Drawing"]
    },
    {
      "id": "E3",
      "name": "graphene oxide",
      "type": "MATERIAL",
      "document_sections": ["Specification"]
    }
  ],
  "relationships": [
    {
      "from_entity": "E1",
      "to_entity": "E2", 
      "relationship_type": "HAS_ANODE"
    },
    {
      "from_entity": "E2",
      "to_entity": "E3",
      "relationship_type": "COATED_WITH"
    }
  ]
}

Entity Types:
- DEVICE: Complete devices, systems, or apparatus
- COMPONENT: Parts, components, or subassemblies
- MATERIAL: Materials, chemicals, substances, or compounds
- METHOD: Processes, techniques, or procedures
- FUNCTION: Capabilities, functions, or purposes
- PROPERTY: Characteristics, properties, or parameters
- SENSOR: Sensing devices or measurement components
- STRUCTURE: Physical structures or arrangements

Relationship Types (use these exact names):
- HAS_COMPONENT: Device has a component
- HAS_ANODE: Battery has an anode
- HAS_CATHODE: Battery has a cathode
- MADE_OF: Component is made of material
- COATED_WITH: Surface is coated with material
- CONNECTED_TO: Physical connection between components
- EMBEDDED_IN: Component is embedded in another
- MONITORED_BY: Parameter is monitored by sensor
- CONTROLLED_BY: Component is controlled by another
- USED_FOR: Component is used for a function
- PERFORMS: Device performs a function
- IMPROVES: Method improves a property
- GENERATES: Component generates something
- PROCESSES: System processes materials/data
- PART_OF_ASSEMBLY: Component is part of larger assembly

Document Sections (use when entity appears in these sections):
- "Specification": Technical description and detailed explanation
- "Drawing": Figures, diagrams, and illustrations
- "Claims": Patent claims and legal definitions
- "Abstract": Summary and overview
- "Background": Prior art and problem statement

 Instructions:
 1. Extract 25-40 key technical entities from the patent text
 2. Create 20-35 meaningful relationships between entities
 3. Focus on ALL technical details: components, materials, methods, processes, properties, measurements, functions
 4. Include document_sections for each entity based on where they likely appear
 5. Use only the relationship types listed above
 6. Entity IDs must be "E1", "E2", etc. with no gaps
 7. Output ONLY valid JSON with no explanations
 8. Be comprehensive - capture fine-grained technical details, not just high-level concepts
 9. Include specific measurements, materials properties, process parameters
 10. Extract both physical components AND functional/operational aspects
"""

def extract_text_from_pdf(pdf_path: str) -> str:
    """Extract full text from a PDF file using pdfplumber."""
    text_content = []
    try:
        with pdfplumber.open(pdf_path) as pdf:
            for page_num, page in enumerate(pdf.pages):
                page_text = page.extract_text()
                if page_text:
                    text_content.append(f"--- Page {page_num + 1} ---\n{page_text}")
        
        full_text = "\n\n".join(text_content)
        print(f"Extracted {len(full_text)} characters from {len(pdf.pages)} pages")
        return full_text
    
    except Exception as e:
        print(f"Error extracting text from PDF: {e}")
        raise

def extract_json_from_response(text):
    """Extract and parse JSON from LLM response."""
    # Look for JSON structure
    json_match = re.search(r'(\{[\s\S]*\})', text)
    if json_match:
        json_str = json_match.group(1)
        try:
            return json.loads(json_str)
        except json.JSONDecodeError as e:
            print(f"JSON parsing error: {e}")
            print(f"Problematic JSON: {json_str[:200]}...")
    return None

def analyze_patent_with_llm(text: str, doc_name: str = "", chunk_size: int = 8000, kg_builder=None) -> dict:
    """Analyze patent document using LLM for comprehensive NER and RE extraction.
    
    If kg_builder is provided, will check for existing entities in the knowledge graph.
    """
    print("Analyzing patent document with LLM (processing full document)...")
    
    # If we have a knowledge graph builder, get existing entities first
    existing_entities = {}
    if kg_builder:
        print("Checking for existing entities in the knowledge graph...")
        with kg_builder.driver.session() as session:
            result = session.run("""
                MATCH (e:Entity)
                RETURN e.name as name, e.type as type, elementId(e) as id
            """)
            for record in result:
                existing_entities[record['name'].lower()] = {
                    'id': record['id'],
                    'name': record['name'],
                    'type': record['type']
                }
        print(f"Found {len(existing_entities)} existing entities in the knowledge graph")
    
    try:
        # Process the document in chunks to handle large documents while preserving detail
        chunks = []
        for i in range(0, len(text), chunk_size):
            chunk = text[i:i + chunk_size]
            # Ensure we don't cut off mid-sentence
            if i + chunk_size < len(text):
                last_period = chunk.rfind('.')
                if last_period > chunk_size * 0.8:  # Only adjust if period is in last 20%
                    chunk = chunk[:last_period + 1]
            chunks.append(chunk)
        
        print(f"Processing document in {len(chunks)} chunks for comprehensive extraction...")
        
        all_entities = []
        all_relationships = []
        entity_counter = 1
        entity_id_mapping = {}  # Maps LLM-generated IDs to actual entity IDs
        
        # Process each chunk
        for i, chunk in enumerate(chunks):
            print(f"Processing chunk {i+1}/{len(chunks)} ({len(chunk)} characters)...")
            
            chunk_prompt = PATENT_ANALYSIS_PROMPT + f"""

IMPORTANT: Start entity IDs from E{entity_counter}. Extract 20-30 entities and 15-25 relationships from this text chunk.
Focus on technical details, components, materials, processes, and their interactions.
"""
            
            response = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {"role": "system", "content": chunk_prompt},
                    {"role": "user", "content": f"Extract entities and relationships from this patent text chunk:\n\n{chunk}"}
                ],
                temperature=0.1,
                response_format={"type": "json_object"}
            )
            
            content = response.choices[0].message.content
            
            # Parse JSON response for this chunk
            try:
                chunk_result = json.loads(content)
            except json.JSONDecodeError:
                print(f"JSON parsing failed for chunk {i+1}, attempting extraction...")
                chunk_result = extract_json_from_response(content)
                if not chunk_result:
                    print(f"Skipping chunk {i+1} due to parsing error")
                    continue
            
            # Validate chunk structure
            if not isinstance(chunk_result, dict) or 'entities' not in chunk_result or 'relationships' not in chunk_result:
                print(f"Skipping chunk {i+1} due to invalid structure")
                continue
            
            # Process entities - check for existing entities first
            chunk_entities = []
            for entity in chunk_result['entities']:
                entity_name = entity['name']
                entity_type = entity['type']
                entity_id = entity['id']
                
                # Check if this entity already exists in the knowledge graph
                existing = existing_entities.get(entity_name.lower())
                if existing:
                    # Use the existing entity ID
                    entity_id_mapping[entity_id] = existing['id']
                    # Add to chunk entities with the existing ID
                    entity['id'] = entity_id
                    entity['name'] = existing['name']  # Use the exact name from the database
                    entity['type'] = existing['type']  # Use the type from the database
                    entity['existing'] = True  # Mark as existing
                    chunk_entities.append(entity)
                    print(f"Using existing entity: {entity_name} (ID: {existing['id']})")
                else:
                    # This is a new entity
                    entity_id_mapping[entity_id] = entity_id  # Will be replaced with actual ID later
                    entity['existing'] = False  # Mark as new
                    chunk_entities.append(entity)
                    entity_counter += 1
            
            # Add entities to global list
            all_entities.extend(chunk_entities)
            
            # Process relationships
            chunk_relationships = []
            for relationship in chunk_result['relationships']:
                from_id = relationship['from_entity']
                to_id = relationship['to_entity']
                rel_type = relationship['relationship_type']
                
                # Map entity IDs (will be replaced with actual Neo4j IDs during import)
                from_mapped = entity_id_mapping.get(from_id, from_id)
                to_mapped = entity_id_mapping.get(to_id, to_id)
                
                chunk_relationships.append({
                    'from_entity': from_mapped,
                    'to_entity': to_mapped,
                    'relationship_type': rel_type
                })
            
            all_relationships.extend(chunk_relationships)
            print(f"Chunk {i+1}: extracted {len(chunk_entities)} entities ({len([e for e in chunk_entities if not e.get('existing', False)])} new), {len(chunk_relationships)} relationships")
        
        # Combine all results
        result = {
            "entities": all_entities,
            "relationships": all_relationships,
            "entity_id_mapping": entity_id_mapping
        }
        
        print(f"Total extraction: {len(result['entities'])} entities and {len(result['relationships'])} relationships")
        return result
    
    except Exception as e:
        print(f"Error in LLM analysis: {e}")
        if 'content' in locals():
            print("LLM response preview:")
            print(content[:300] + "..." if len(content) > 300 else content)
        import traceback
        traceback.print_exc()
        raise

def display_extraction_results(result, doc_name):
    """Display the extracted entities and relationships in a readable format."""
    print(f"\n{'='*60}")
    print(f"PATENT KNOWLEDGE GRAPH EXTRACTION RESULTS")
    print(f"Document: {doc_name}")
    print(f"{'='*60}")
    
    print(f"\nENTITIES ({len(result['entities'])}):")
    print("-" * 40)
    for i, entity in enumerate(result['entities'], 1):
        sections = ", ".join(entity.get('document_sections', ['N/A']))
        print(f"{i:2d}. {entity['name']} ({entity['type']})")
        print(f"     Sections: {sections}")
    
    print(f"\nRELATIONSHIPS ({len(result['relationships'])}):")
    print("-" * 40)
    entity_lookup = {e['id']: e['name'] for e in result['entities']}
    
    for i, rel in enumerate(result['relationships'], 1):
        from_name = entity_lookup.get(rel['from_entity'], 'Unknown')
        to_name = entity_lookup.get(rel['to_entity'], 'Unknown')
        print(f"{i:2d}. ({from_name}) -[{rel['relationship_type']}]-> ({to_name})")
    
    print(f"\nKNOWLEDGE GRAPH STRUCTURE:")
    print("-" * 40)
    print(f"• Document Node: {doc_name}")
    print(f"• Entity Nodes: {len(result['entities'])}")
    print(f"• PART_OF relationships: {len(result['entities'])} (entities -> document)")
    print(f"• Semantic relationships: {len(result['relationships'])}")

def process_single_document(pdf_path, kg_builder):
    """Process a single patent document and add it to the knowledge graph."""
    doc_name = os.path.basename(pdf_path).replace('.pdf', '')
    
    print(f"Processing patent document: {pdf_path}")
    print("="*60)
    
    # Step 1: Extract text from PDF
    print("Step 1: Extracting text from PDF...")
    text = extract_text_from_pdf(pdf_path)
    
    # Step 2: Analyze with LLM for comprehensive NER and RE
    print("\nStep 2: Analyzing with LLM for comprehensive entity and relationship extraction...")
    extraction_result = analyze_patent_with_llm(text, doc_name, kg_builder=kg_builder)
    
    # Step 3: Display results
    display_extraction_results(extraction_result, doc_name)
    
    # Step 4: Build knowledge graph in Neo4j
    print(f"\nStep 3: Building knowledge graph in Neo4j...")
    kg_builder.import_patent_knowledge_graph(doc_name, extraction_result)
    
    print(f"\n{'='*60}")
    print(f"SUCCESS: Patent document '{doc_name}' processed successfully!")
    print(f"{'='*60}")
    
    return extraction_result

if __name__ == "__main__":
    # Configuration - can process single or multiple documents
    pdf_paths = [
        # "Patents/18844745/Patent_18844745_12.pdf", # specification
        # # Add more PDF paths here to process multiple documents
        # "Patents/18844745/Patent_18844745_11.pdf", # drawing
        # "Patents/Patent_PCTUS2379670/Patent_PCTUS2379670_6.pdf", # specification
        "Patents/Patent_PCTUS2379670/Patent_PCTUS2379670_1.pdf", # drawing
        "Patents/Patent_18367007/Patent_18367007_2.pdf", #drawing
        "Patents/Patent_18367007/Patent_18367007_5.pdf", #claim
    ]
    
    # Validate environment variables
    required_env_vars = ["NEO4J_URI", "NEO4J_USERNAME", "NEO4J_PASSWORD", "OPENAI_API_KEY"]
    missing_vars = [var for var in required_env_vars if not os.getenv(var)]
    if missing_vars:
        print(f"Error: Missing environment variables: {', '.join(missing_vars)}")
        print("Please set these in your .env file")
        exit(1)
    
    try:
        # Initialize knowledge graph builder
        kg_builder = PatentKnowledgeGraphBuilder(
            os.getenv("NEO4J_URI"), 
            os.getenv("NEO4J_USERNAME"), 
            os.getenv("NEO4J_PASSWORD")
        )
        
        all_results = []
        
        # Process each document
        for i, pdf_path in enumerate(pdf_paths):
            print(f"\n{'#'*80}")
            print(f"PROCESSING DOCUMENT {i+1}/{len(pdf_paths)}")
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
        exit(1)