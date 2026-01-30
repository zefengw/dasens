"""
================================================================================
INVENTION KNOWLEDGE GRAPH BUILDER - STRUCTURED JSON PROCESSOR
================================================================================

OVERVIEW:
This is the core knowledge graph builder for processing structured invention data
from JSON format. It creates comprehensive invention knowledge graphs in Neo4j
by extracting entities and relationships from invention descriptions.

PRIMARY FUNCTION:
- Processes invention data with predefined fields (title, summary, problemSolved, 
  innovation, inventivePrinciple, solution, justification)
- Uses OpenAI GPT for entity extraction and relationship identification
- Creates Invention nodes linked to Entity nodes via CONTAINS relationships
- Establishes semantic relationships between entities
- Performs cross-invention analysis to find relationships between different inventions
- Handles entity deduplication to prevent duplicate nodes

RELATIONSHIP TO OTHER FILES:
- CORE GROUP: Part of the core knowledge graph builders along with:
  * label.py (PDF patent processing)
  * extract.py (advanced PDF extraction with GROBID)
- SERVER VERSION: Has a Flask server equivalent:
  * label_json_server.py (HTTP API version with identical functionality)
- QUERY VERSION: Contrasts with:
  * flask_invention_server.py (generates Cypher queries instead of direct execution)
- TESTS: Tested by:
  * test_invention_kg.py (comprehensive functionality tests)
  * test_label_server.py (server version tests)

KEY DIFFERENCES FROM OTHER PROCESSORS:
- Works with structured JSON input (vs PDF extraction in label.py)
- Direct Neo4j execution (vs query generation in flask_invention_server.py)
- Focus on invention-specific entity types and relationships
- Cross-invention relationship analysis for connecting related inventions
- Advanced entity deduplication using element IDs

TYPICAL WORKFLOW:
1. Load invention JSON data with structured fields
2. Extract 25-40 entities per invention using OpenAI
3. Create invention node with metadata
4. Create entity nodes with deduplication
5. Establish CONTAINS relationships (Invention -> Entities)
6. Create semantic relationships between entities
7. Analyze cross-invention relationships with existing data
8. Return comprehensive processing statistics

ENTITY TYPES EXTRACTED:
SYSTEM, DEVICE, COMPONENT, MATERIAL, SENSOR, CONTROLLER, ALGORITHM, PROCESS,
METHOD, FUNCTION, PROPERTY, PROBLEM, SOLUTION, PRINCIPLE, ENERGY, NETWORK, INTERFACE

RELATIONSHIP TYPES CREATED:
USES_SENSOR, CONTROLLED_BY, CONTROLS, IMPLEMENTS, ADDRESSES, BASED_ON, CONTAINS,
MADE_OF, CONNECTS_TO, PROCESSES, RELATED_TO, COMPLEMENTS

USAGE:
Can be run as standalone script or imported as module. Requires OpenAI API key
and Neo4j connection. Processes both single inventions and batch operations.

DEPENDENCIES:
- OpenAI API for entity/relationship extraction
- Neo4j database for knowledge graph storage
- python-dotenv for environment configuration

================================================================================
"""

import json
import os
import re
from dotenv import load_dotenv
from openai import OpenAI
from neo4j import GraphDatabase

# Load environment variables from .env file
load_dotenv()

# Get API key from environment variables
api_key = os.getenv("OPENAI_API_KEY")
if not api_key:
    raise ValueError("OPENAI_API_KEY not found in environment variables. Please add it to .env file.")

client = OpenAI(api_key=api_key)

class InventionKnowledgeGraphBuilder:
    """Knowledge Graph Builder for creating invention knowledge graphs in Neo4j from structured JSON input.
    
    This class handles the creation of Invention nodes, Entity nodes, and their relationships
    following the pattern: Invention -> CONTAINS -> Entities -> Semantic Relationships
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
            session.run("CREATE CONSTRAINT IF NOT EXISTS FOR (i:Invention) REQUIRE i.title IS UNIQUE")
            session.run("CREATE CONSTRAINT IF NOT EXISTS FOR (e:Entity) REQUIRE e.name IS UNIQUE")

    def create_invention_node(self, session, invention_data):
        """Create an invention node in the knowledge graph."""
        session.run("""
            MERGE (i:Invention {title: $title})
            SET i.summary = $summary,
                i.problemSolved = $problemSolved,
                i.innovation = $innovation,
                i.inventivePrinciple = $inventivePrinciple,
                i.solution = $solution,
                i.justification = $justification,
                i.created_at = datetime()
            RETURN i
        """, 
        title=invention_data.get("title", ""),
        summary=invention_data.get("summary", ""),
        problemSolved=invention_data.get("problemSolved", ""),
        innovation=invention_data.get("innovation", ""),
        inventivePrinciple=invention_data.get("inventivePrinciple", ""),
        solution=invention_data.get("solution", ""),
        justification=invention_data.get("justification", ""))
        
        print(f"Created invention node: {invention_data.get('title', 'Unknown')}")

    def create_entity_node(self, session, entity_name, entity_type, field_source=None):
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
                    CREATE (e:Entity {name: $name, type: $type, field_source: $field_source})
                    RETURN elementId(e) as new_id
                """, name=entity_name, type=entity_type, field_source=field_source)
                new_id = result.single()['new_id']
                print(f"Created new entity: {entity_name} ({entity_type}) from field: {field_source}")
                return new_id
                
        except Exception as e:
            print(f"Error creating entity node - Name: {entity_name}, Type: {entity_type}")
            print(f"Error details: {e}")
            raise

    def create_contains_relationship(self, session, entity_id, invention_title):
        """Create CONTAINS relationship between invention and entity."""
        session.run("""
            MATCH (e:Entity), (i:Invention {title: $title})
            WHERE elementId(e) = $entity_id
            MERGE (i)-[:CONTAINS]->(e)
        """, entity_id=entity_id, title=invention_title)

    def create_semantic_relationship(self, session, from_entity_id, to_entity_id, relationship_type):
        """Create semantic relationship between entities."""
        session.run(f"""
            MATCH (a:Entity), (b:Entity)
            WHERE elementId(a) = $from_id AND elementId(b) = $to_id
            MERGE (a)-[:{relationship_type}]->(b)
        """, from_id=from_entity_id, to_id=to_entity_id)

    def find_cross_invention_relationships(self, session, new_invention_title, new_entities, entity_id_mapping):
        """Find and create relationships between entities from different inventions."""
        print("Analyzing cross-invention relationships...")
        
        # Get existing entities from other inventions (excluding current invention)
        existing_entities = session.run("""
            MATCH (e:Entity)<-[:CONTAINS]-(i:Invention)
            WHERE i.title <> $title
            RETURN elementId(e) as id, e.name as name, e.type as type, i.title as invention_title
        """, title=new_invention_title).data()
        
        if not existing_entities:
            print("No existing inventions found for cross-invention analysis")
            return []
        
        cross_relationships = []
        
        # Compare new entities with existing ones from OTHER inventions only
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
                        "reason": f"Similar entity across inventions"
                    })
                
                # Check for complementary relationships
                elif self._are_complementary_entities(new_entity, existing_entity):
                    cross_relationships.append({
                        "from_entity": actual_new_id,
                        "to_entity": existing_entity["id"],
                        "relationship_type": "COMPLEMENTS",
                        "reason": f"Complementary entities across inventions"
                    })
        
        # Create the cross-invention relationships (avoid duplicates)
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
        
        print(f"Created {len(created_relationships)} cross-invention relationships")
        return list(created_relationships)
    
    def _entities_are_similar(self, name1, name2):
        """Check if two entity names are similar enough to be related."""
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
        """Check if entities are complementary."""
        complementary_pairs = [
            ("DEVICE", "COMPONENT"),
            ("METHOD", "DEVICE"),
            ("FUNCTION", "DEVICE"),
            ("MATERIAL", "COMPONENT"),
            ("PROCESS", "MATERIAL"),
            ("SENSOR", "SYSTEM"),
            ("CONTROLLER", "SENSOR"),
            ("ALGORITHM", "CONTROLLER")
        ]
        
        type1, type2 = entity1["type"], entity2["type"]
        
        if (type1, type2) in complementary_pairs or (type2, type1) in complementary_pairs:
            words1 = set(entity1["name"].lower().split())
            words2 = set(entity2["name"].lower().split())
            
            stop_words = {"the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for", "of", "with", "by"}
            words1 = words1 - stop_words
            words2 = words2 - stop_words
            
            intersection = words1.intersection(words2)
            return len(intersection) > 0
        
        return False

    def import_invention_knowledge_graph(self, invention_data, extracted_data):
        """Import complete invention knowledge graph with proper structure and cross-invention analysis."""
        try:
            invention_title = invention_data.get("title", "Unknown Invention")
            
            with self.driver.session() as session:
                # 1. Create main invention node
                self.create_invention_node(session, invention_data)
                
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
                            entity["type"],
                            entity.get("field_source", None)
                        )
                        entity_id_mapping[entity["id"]] = entity_id
                        new_entity_count += 1
                
                # 3. Create CONTAINS relationships (invention to entities)
                for entity in extracted_data["entities"]:
                    actual_entity_id = entity_id_mapping.get(entity["id"])
                    if actual_entity_id:
                        self.create_contains_relationship(session, actual_entity_id, invention_title)
                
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
                
                # 5. Find and create cross-invention relationships
                cross_rels = self.find_cross_invention_relationships(session, invention_title, extracted_data["entities"], entity_id_mapping)
                
                print(f"Successfully imported invention knowledge graph for: {invention_title}")
                print(f"- Processed {len(extracted_data['entities'])} entities ({new_entity_count} new, {existing_entity_count} existing)")
                print(f"- Created {len(created_semantic_rels)} semantic relationships (from {len(extracted_data['relationships'])} extracted)")
                print(f"- Created {len(cross_rels) if cross_rels else 0} cross-invention relationships")
                        
        except Exception as e:
            print(f"Error importing invention knowledge graph: {e}")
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

# Enhanced prompt for invention-specific NER and RE
INVENTION_ANALYSIS_PROMPT = """
You are an expert invention analyzer who extracts structured technical information from invention documents.

Your task is to extract key technical entities and their relationships from an invention description
and output them in a valid JSON format that will be used to build a knowledge graph.

Follow this exact JSON structure:
{
  "entities": [
    {
      "id": "E1",
      "name": "solar tracking system",
      "type": "SYSTEM",
      "field_source": "title"
    },
    {
      "id": "E2", 
      "name": "light sensors",
      "type": "SENSOR",
      "field_source": "innovation"
    },
    {
      "id": "E3",
      "name": "machine learning controller",
      "type": "CONTROLLER",
      "field_source": "solution"
    }
  ],
  "relationships": [
    {
      "from_entity": "E1",
      "to_entity": "E2", 
      "relationship_type": "USES_SENSOR"
    },
    {
      "from_entity": "E3",
      "to_entity": "E1",
      "relationship_type": "CONTROLS"
    }
  ]
}

Entity Types:
- SYSTEM: Complete systems, apparatus, or integrated solutions
- DEVICE: Devices, equipment, or hardware components
- COMPONENT: Parts, subcomponents, or mechanical elements
- MATERIAL: Materials, substances, compounds, or physical matter
- SENSOR: Sensing devices, detectors, or measurement components
- CONTROLLER: Control systems, processors, or decision-making units
- ALGORITHM: Software algorithms, computational methods, or logic
- PROCESS: Manufacturing processes, procedures, or methods
- METHOD: Techniques, approaches, or operational procedures
- FUNCTION: Capabilities, functions, or operational purposes
- PROPERTY: Characteristics, parameters, or measurable attributes
- PROBLEM: Issues, challenges, or limitations being addressed
- SOLUTION: Answers, resolutions, or innovations addressing problems
- PRINCIPLE: Fundamental concepts, theories, or governing principles
- ENERGY: Energy types, storage systems, or power-related concepts
- NETWORK: Communication networks, distributed systems, or connectivity
- INTERFACE: User interfaces, connections, or interaction points

Relationship Types (use these exact names):
- USES_SENSOR: System uses a sensor
- CONTROLLED_BY: Component is controlled by controller
- CONTROLS: Controller controls a component/system
- IMPLEMENTS: System implements an algorithm/method
- ADDRESSES: Solution addresses a problem
- BASED_ON: Solution is based on a principle
- CONTAINS: System contains components
- MADE_OF: Component is made of material
- CONNECTS_TO: Component connects to another
- PROCESSES: System processes materials/data
- GENERATES: Component generates energy/output
- MONITORS: Sensor monitors a parameter
- OPTIMIZES: Algorithm optimizes a function
- PREVENTS: Solution prevents a problem
- IMPROVES: Innovation improves a property
- REQUIRES: System requires a component
- PROVIDES: Component provides a function
- STORES: System stores energy/data
- TRANSMITS: Network transmits information
- ADAPTS_TO: System adapts to conditions
- PREDICTS: Algorithm predicts outcomes
- CALIBRATES: System calibrates parameters
- INTEGRATES: System integrates components
- MANUFACTURES: Process manufactures components
- OPERATES: System operates under conditions

Field Sources (where entity was extracted from):
- "title": From the invention title
- "summary": From the summary field
- "problemSolved": From the problem description
- "innovation": From the innovation description
- "solution": From the solution description
- "justification": From the justification field
- "inventivePrinciple": From the inventive principle

Instructions:
1. Extract 25-40 key technical entities from ALL fields of the invention data
2. Create 20-35 meaningful relationships between entities
3. Focus on technical details: systems, components, materials, processes, sensors, controllers, algorithms
4. Include manufacturing processes, materials, and operational methods
5. Capture problems being solved and solutions provided
6. Include field_source for each entity based on where it was found
7. Use only the relationship types listed above
8. Entity IDs must be "E1", "E2", etc. with no gaps
9. Output ONLY valid JSON with no explanations
10. Be comprehensive - extract fine-grained technical details from each field
11. Include cross-field relationships (e.g., solution addresses problem)
12. Focus on actionable technical components and their interactions
"""

def analyze_invention_json_with_llm(invention_data: dict, kg_builder=None) -> dict:
    """Analyze invention document from structured JSON input using LLM for comprehensive NER and RE extraction.
    
    If kg_builder is provided, will check for existing entities in the knowledge graph.
    """
    print("Analyzing invention document from structured JSON input with LLM...")
    
    # Combine all text fields for analysis
    text_content = f"""
Title: {invention_data.get('title', '')}

Summary: {invention_data.get('summary', '')}

Problem Solved: {invention_data.get('problemSolved', '')}

Innovation: {invention_data.get('innovation', '')}

Inventive Principle: {invention_data.get('inventivePrinciple', '')}

Solution: {invention_data.get('solution', '')}

Justification: {invention_data.get('justification', '')}
"""
    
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
        # Process the text using LLM
        chunk_prompt = INVENTION_ANALYSIS_PROMPT + f"""

IMPORTANT: Extract 25-35 entities and 20-30 relationships from this invention data.
Focus on technical systems, components, materials, processes, sensors, controllers, algorithms, and manufacturing details.
Pay special attention to the relationships between problems and solutions, and between different technical components.
"""
        
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": chunk_prompt},
                {"role": "user", "content": f"Extract entities and relationships from this invention data:\n\n{text_content}"}
            ],
            temperature=0.1,
            response_format={"type": "json_object"}
        )
        
        content = response.choices[0].message.content
        
        # Parse JSON response
        try:
            llm_result = json.loads(content)
        except json.JSONDecodeError:
            print(f"JSON parsing failed, attempting extraction...")
            llm_result = extract_json_from_response(content)
            if not llm_result:
                raise ValueError("Could not parse LLM response as JSON")
        
        # Validate structure
        if not isinstance(llm_result, dict) or 'entities' not in llm_result or 'relationships' not in llm_result:
            raise ValueError("Invalid LLM response structure")
        
        # Process entities - check for existing entities first
        processed_entities = []
        entity_id_mapping = {}
        
        for entity in llm_result['entities']:
            entity_name = entity['name']
            entity_type = entity['type']
            entity_id = entity['id']
            field_source = entity.get('field_source', 'unknown')
            
            # Check if this entity already exists in the knowledge graph
            existing = existing_entities.get(entity_name.lower())
            if existing:
                # Use the existing entity ID
                entity_id_mapping[entity_id] = existing['id']
                # Add to processed entities with the existing ID
                entity['id'] = entity_id
                entity['name'] = existing['name']  # Use the exact name from the database
                entity['type'] = existing['type']  # Use the type from the database
                entity['field_source'] = field_source
                entity['existing'] = True  # Mark as existing
                processed_entities.append(entity)
                print(f"Using existing entity: {entity_name} (ID: {existing['id']})")
            else:
                # This is a new entity
                entity_id_mapping[entity_id] = entity_id  # Will be replaced with actual ID later
                entity['existing'] = False  # Mark as new
                entity['field_source'] = field_source
                processed_entities.append(entity)
        
        # Process relationships
        processed_relationships = []
        for relationship in llm_result['relationships']:
            from_id = relationship['from_entity']
            to_id = relationship['to_entity']
            rel_type = relationship['relationship_type']
            
            # Map entity IDs (will be replaced with actual Neo4j IDs during import)
            from_mapped = entity_id_mapping.get(from_id, from_id)
            to_mapped = entity_id_mapping.get(to_id, to_id)
            
            processed_relationships.append({
                'from_entity': from_mapped,
                'to_entity': to_mapped,
                'relationship_type': rel_type
            })
        
        # Combine all results
        result = {
            "entities": processed_entities,
            "relationships": processed_relationships,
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

def display_extraction_results(result, invention_title):
    """Display the extracted entities and relationships in a readable format."""
    print(f"\n{'='*60}")
    print(f"INVENTION KNOWLEDGE GRAPH EXTRACTION RESULTS")
    print(f"Invention: {invention_title}")
    print(f"{'='*60}")
    
    print(f"\nENTITIES ({len(result['entities'])}):")
    print("-" * 40)
    for i, entity in enumerate(result['entities'], 1):
        field_source = entity.get('field_source', 'N/A')
        existing_status = " (existing)" if entity.get('existing', False) else " (new)"
        print(f"{i:2d}. {entity['name']} ({entity['type']}){existing_status}")
        print(f"     Source Field: {field_source}")
    
    print(f"\nRELATIONSHIPS ({len(result['relationships'])}):")
    print("-" * 40)
    entity_lookup = {e['id']: e['name'] for e in result['entities']}
    
    for i, rel in enumerate(result['relationships'], 1):
        from_name = entity_lookup.get(rel['from_entity'], 'Unknown')
        to_name = entity_lookup.get(rel['to_entity'], 'Unknown')
        print(f"{i:2d}. ({from_name}) -[{rel['relationship_type']}]-> ({to_name})")
    
    print(f"\nKNOWLEDGE GRAPH STRUCTURE:")
    print("-" * 40)
    print(f"• Invention Node: {invention_title}")
    print(f"• Entity Nodes: {len(result['entities'])}")
    print(f"• CONTAINS relationships: {len(result['entities'])} (invention -> entities)")
    print(f"• Semantic relationships: {len(result['relationships'])}")

def process_single_invention_document(invention_data, kg_builder):
    """Process a single invention document from JSON input and add it to the knowledge graph."""
    invention_title = invention_data.get("title", "Unknown Invention")
    print(f"Processing invention document: {invention_title}")
    print("="*60)
    
    # Step 1: Analyze with LLM for comprehensive NER and RE
    print("Step 1: Analyzing invention data with LLM for comprehensive entity and relationship extraction...")
    extraction_result = analyze_invention_json_with_llm(invention_data, kg_builder=kg_builder)
    
    # Step 2: Display results
    display_extraction_results(extraction_result, invention_title)
    
    # Step 3: Build knowledge graph in Neo4j
    print(f"\nStep 2: Building knowledge graph in Neo4j...")
    kg_builder.import_invention_knowledge_graph(invention_data, extraction_result)
    
    print(f"\n{'='*60}")
    print(f"SUCCESS: Invention '{invention_title}' processed successfully!")
    print(f"{'='*60}")
    
    return extraction_result

# Updated dummy JSON data for testing with the new format
DUMMY_INVENTION_DATA_1 = {
    "title": "Self-Adjusting Solar Tracking Mount",
    "summary": "A solar panel mounting system that autonomously adjusts its orientation to maximize energy capture throughout the day, using a network of light sensors and actuators. It requires no manual calibration and adapts to changing weather patterns.",
    "problemSolved": "Conventional solar trackers require manual recalibration and perform poorly under partial shading or variable light conditions.",
    "innovation": "Combines distributed light-intensity sensing with a machine-learning controller to predict optimal panel angles in real time.",
    "inventivePrinciple": "Continuity of useful action",
    "solution": "Design a self-adjusting solar tracking system using a distributed network of light sensors that continuously monitor light intensity and a machine learning controller that processes this data to predict and adjust the optimal angle of solar panels in real-time. This system ensures continuous operation and optimization without the need for manual recalibration. Additionally, incorporate an energy buffer system that stores excess energy during periods of high sunlight to be released during lower sunlight availability, maintaining consistent energy generation.",
    "justification": "The inventive principle of 'Continuity of useful action' is optimal in this context as it addresses the challenge of downtime and manual recalibration that conventional solar trackers face, merging continuous light detection with self-adjusting capabilities. The utilization of machine learning allows the system to adapt dynamically, improving speed (parameter improved) while also reducing the risk of energy loss (parameter worsened). This integration not only enhances the efficiency of solar energy capture but also makes the solution future-proof and adaptable to changing environmental conditions."
}

DUMMY_INVENTION_DATA_2 = {
    "title": "Smart Battery Management System with Predictive Analytics",
    "summary": "An intelligent battery management system that uses machine learning algorithms to predict battery health, optimize charging cycles, and prevent thermal runaway events in lithium-ion battery packs.",
    "problemSolved": "Traditional battery management systems are reactive rather than predictive, leading to unexpected failures, suboptimal performance, and safety risks.",
    "innovation": "Integrates real-time sensor data with predictive machine learning models to anticipate battery degradation patterns and optimize performance proactively.",
    "inventivePrinciple": "Preliminary action",
    "solution": "Develop a smart battery management system that incorporates multiple sensors (temperature, voltage, current, impedance) throughout the battery pack, connected to a central processing unit running machine learning algorithms. The system continuously analyzes patterns in battery behavior to predict optimal charging parameters, identify early signs of cell degradation, and implement preventive measures before problems occur. Include automated cell balancing, thermal management control, and emergency shutdown protocols.",
    "justification": "The inventive principle of 'Preliminary action' is applied by taking preventive measures before problems occur, rather than reacting to issues after they arise. This proactive approach significantly improves battery safety and longevity while optimizing performance, addressing the fundamental limitation of reactive battery management systems."
}

if __name__ == "__main__":
    # Configuration
    invention_documents = [
        DUMMY_INVENTION_DATA_1,
        DUMMY_INVENTION_DATA_2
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
        kg_builder = InventionKnowledgeGraphBuilder(
            os.getenv("NEO4J_URI"), 
            os.getenv("NEO4J_USERNAME"), 
            os.getenv("NEO4J_PASSWORD")
        )
        
        all_results = []
        
        # Process each invention document
        for i, invention_data in enumerate(invention_documents):
            print(f"\n{'#'*80}")
            print(f"PROCESSING INVENTION DOCUMENT {i+1}/{len(invention_documents)}")
            print(f"{'#'*80}")
            
            try:
                result = process_single_invention_document(invention_data, kg_builder)
                all_results.append({
                    'invention': invention_data.get('title', 'Unknown'),
                    'entities': len(result['entities']),
                    'relationships': len(result['relationships'])
                })
            except Exception as e:
                print(f"ERROR processing {invention_data.get('title', 'Unknown')}: {e}")
                import traceback
                traceback.print_exc()
                continue
        
        kg_builder.close()
        
        # Final summary
        print(f"\n{'='*80}")
        print("FINAL SUMMARY")
        print(f"{'='*80}")
        print(f"Successfully processed {len(all_results)} invention documents:")
        
        total_entities = 0
        total_relationships = 0
        
        for result in all_results:
            print(f"• {result['invention']}: {result['entities']} entities, {result['relationships']} relationships")
            total_entities += result['entities']
            total_relationships += result['relationships']
        
        print(f"\nTotal: {total_entities} entities, {total_relationships} relationships")
        print("Cross-invention relationships have been automatically detected and created.")
        print("You can now query your Neo4j database to explore the comprehensive knowledge graph.")
        print(f"{'='*80}")
        
    except Exception as e:
        print(f"\nERROR: {e}")
        import traceback
        traceback.print_exc()
        exit(1) 