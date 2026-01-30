#!/usr/bin/env python3
"""
================================================================================
FLASK INVENTION KNOWLEDGE GRAPH SERVER - DIRECT NEO4J EXECUTION
================================================================================

OVERVIEW:
This is the Flask web server version of label_json.py that provides HTTP API
access to invention knowledge graph building functionality. It maintains exact
same processing logic but makes it accessible via REST endpoints with direct
Neo4j database execution.

PRIMARY FUNCTION:
- Provides HTTP REST API for invention knowledge graph creation
- Processes structured invention JSON data via POST requests
- Executes knowledge graph operations directly in Neo4j database
- Supports both single and batch invention processing
- Returns comprehensive processing statistics and results
- Handles cross-invention relationship analysis in real-time

RELATIONSHIP TO OTHER FILES:
- SERVER VERSION OF: Exact Flask equivalent of label_json.py
  * Same InventionKnowledgeGraphBuilder class
  * Same entity extraction and relationship logic
  * Same cross-invention analysis capabilities
  * Same entity deduplication using element IDs
- CONTRASTS WITH: Different from flask_invention_server.py
  * Direct Neo4j execution vs Cypher query generation
  * Real-time processing vs query preparation for n8n
  * Different port (8001 vs 8000) to avoid conflicts
- TESTED BY: test_label_server.py for comprehensive API testing

KEY ARCHITECTURAL DIFFERENCES:
- HTTP API Layer: Flask routing and request handling
- Direct Execution: Connects to Neo4j and executes operations immediately
- Error Handling: Web-appropriate error responses with proper HTTP status codes
- CORS Support: Enabled for cross-origin requests
- Logging: Structured logging for web service monitoring
- Content Limits: Request size limitations for web safety

API ENDPOINTS:
- GET  /          : API information and usage documentation
- GET  /health    : Health check with Neo4j and OpenAI connectivity status
- POST /process   : Process single invention document
- POST /process-multiple : Batch process multiple inventions

TYPICAL API WORKFLOW:
1. Client sends POST request to /process with invention JSON
2. Server validates input and checks OpenAI/Neo4j connectivity
3. Extracts entities and relationships using identical logic to label_json.py
4. Creates invention and entity nodes directly in Neo4j
5. Establishes relationships and performs cross-invention analysis
6. Returns detailed processing results with statistics
7. All changes are immediately committed to database

INPUT FORMAT (identical to label_json.py):
{
  "title": "invention title",
  "summary": "brief description", 
  "problemSolved": "problem being addressed",
  "innovation": "key innovation",
  "inventivePrinciple": "TRIZ principle",
  "solution": "detailed solution",
  "justification": "why this solution works"
}

RESPONSE FORMAT:
{
  "success": true,
  "invention_title": "processed invention",
  "entities_extracted": 25,
  "relationships_extracted": 22,
  "new_entities_created": 20,
  "existing_entities_reused": 5,
  "semantic_relationships_created": 22,
  "cross_invention_relationships_created": 3,
  "processing_time": 15.4
}

CONFIGURATION:
- PORT: 8001 (different from query server on 8000)
- Environment variables for OpenAI API key and Neo4j connection
- Configurable request size limits and CORS settings
- Debug mode support for development

USAGE SCENARIOS:
- Direct invention processing without n8n workflow
- Real-time knowledge graph building applications
- Integration with custom frontends or workflows
- Immediate feedback on processing results
- When you need actual database changes, not just queries

DEPENDENCIES:
- Flask and Flask-CORS for web framework
- All dependencies from label_json.py (OpenAI, Neo4j, etc.)
- python-dotenv for environment configuration

DEPLOYMENT:
Can be deployed as standalone web service, in containers, or behind
load balancers for production use. Requires Neo4j database connectivity.

================================================================================
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
import json
import os
import re
import logging
from datetime import datetime
from dotenv import load_dotenv
from openai import OpenAI
from neo4j import GraphDatabase

# Load environment variables
load_dotenv()

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)
CORS(app)  # Enable CORS for cross-origin requests

# Configuration
CONFIG = {
    'HOST': os.environ.get('HOST', '0.0.0.0'),
    'PORT': int(os.environ.get('PORT', 8001)),  # Different port from the query server
    'DEBUG': os.environ.get('FLASK_DEBUG', 'false').lower() == 'true',
    'OPENAI_API_KEY': os.environ.get('OPENAI_API_KEY'),
    'NEO4J_URI': os.environ.get('NEO4J_URI'),
    'NEO4J_USERNAME': os.environ.get('NEO4J_USERNAME'),
    'NEO4J_PASSWORD': os.environ.get('NEO4J_PASSWORD'),
    'MAX_CONTENT_LENGTH': 16 * 1024 * 1024  # 16MB max request size
}

app.config['MAX_CONTENT_LENGTH'] = CONFIG['MAX_CONTENT_LENGTH']

# Initialize OpenAI client
if CONFIG['OPENAI_API_KEY']:
    client = OpenAI(api_key=CONFIG['OPENAI_API_KEY'])
else:
    client = None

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
        
        logger.info(f"Created invention node: {invention_data.get('title', 'Unknown')}")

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
                logger.info(f"Entity '{entity_name}' already exists with ID: {existing['existing_id']}")
                return existing['existing_id']
            else:
                # Create new entity using Neo4j's native element ID system
                result = session.run("""
                    CREATE (e:Entity {name: $name, type: $type, field_source: $field_source})
                    RETURN elementId(e) as new_id
                """, name=entity_name, type=entity_type, field_source=field_source)
                new_id = result.single()['new_id']
                logger.info(f"Created new entity: {entity_name} ({entity_type}) from field: {field_source}")
                return new_id
                
        except Exception as e:
            logger.error(f"Error creating entity node - Name: {entity_name}, Type: {entity_type}")
            logger.error(f"Error details: {e}")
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
        logger.info("Analyzing cross-invention relationships...")
        
        # Get existing entities from other inventions (excluding current invention)
        existing_entities = session.run("""
            MATCH (e:Entity)<-[:CONTAINS]-(i:Invention)
            WHERE i.title <> $title
            RETURN elementId(e) as id, e.name as name, e.type as type, i.title as invention_title
        """, title=new_invention_title).data()
        
        if not existing_entities:
            logger.info("No existing inventions found for cross-invention analysis")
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
        
        logger.info(f"Created {len(created_relationships)} cross-invention relationships")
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
                                logger.info(f"Matched entity '{entity['name']}' to existing entity '{record['name']}'")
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
                
                logger.info(f"Successfully imported invention knowledge graph for: {invention_title}")
                logger.info(f"- Processed {len(extracted_data['entities'])} entities ({new_entity_count} new, {existing_entity_count} existing)")
                logger.info(f"- Created {len(created_semantic_rels)} semantic relationships (from {len(extracted_data['relationships'])} extracted)")
                logger.info(f"- Created {len(cross_rels) if cross_rels else 0} cross-invention relationships")
                
                return {
                    "entities_processed": len(extracted_data['entities']),
                    "new_entities": new_entity_count,
                    "existing_entities": existing_entity_count,
                    "semantic_relationships": len(created_semantic_rels),
                    "cross_invention_relationships": len(cross_rels) if cross_rels else 0
                }
                        
        except Exception as e:
            logger.error(f"Error importing invention knowledge graph: {e}")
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
    logger.info("Analyzing invention document from structured JSON input with LLM...")
    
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
        logger.info("Checking for existing entities in the knowledge graph...")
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
        logger.info(f"Found {len(existing_entities)} existing entities in the knowledge graph")
    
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
            logger.error("JSON parsing failed, attempting extraction...")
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
                logger.info(f"Using existing entity: {entity_name} (ID: {existing['id']})")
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
        
        logger.info(f"Total extraction: {len(result['entities'])} entities and {len(result['relationships'])} relationships")
        return result
    
    except Exception as e:
        logger.error(f"Error in LLM analysis: {e}")
        if 'content' in locals():
            logger.error("LLM response preview:")
            logger.error(content[:300] + "..." if len(content) > 300 else content)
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
            logger.error(f"JSON parsing error: {e}")
            logger.error(f"Problematic JSON: {json_str[:200]}...")
    return None

def process_single_invention_document(invention_data, kg_builder):
    """Process a single invention document from JSON input and add it to the knowledge graph."""
    invention_title = invention_data.get("title", "Unknown Invention")
    logger.info(f"Processing invention document: {invention_title}")
    
    # Step 1: Analyze with LLM for comprehensive NER and RE
    logger.info("Step 1: Analyzing invention data with LLM for comprehensive entity and relationship extraction...")
    extraction_result = analyze_invention_json_with_llm(invention_data, kg_builder=kg_builder)
    
    # Step 2: Build knowledge graph in Neo4j
    logger.info("Step 2: Building knowledge graph in Neo4j...")
    graph_result = kg_builder.import_invention_knowledge_graph(invention_data, extraction_result)
    
    logger.info(f"SUCCESS: Invention '{invention_title}' processed successfully!")
    
    return {
        "extraction_result": extraction_result,
        "graph_result": graph_result
    }

# Flask routes
@app.before_request
def log_request_info():
    """Log incoming requests for debugging"""
    logger.info(f"Request: {request.method} {request.url} from {request.remote_addr}")

@app.errorhandler(413)
def request_entity_too_large(error):
    """Handle request too large error"""
    return jsonify({
        "success": False,
        "error": "Request too large. Maximum size is 16MB."
    }), 413

@app.errorhandler(404)
def not_found(error):
    """Handle 404 errors"""
    return jsonify({
        "success": False,
        "error": "Endpoint not found. Use POST /process to process inventions."
    }), 404

@app.errorhandler(405)
def method_not_allowed(error):
    """Handle method not allowed errors"""
    return jsonify({
        "success": False,
        "error": "Method not allowed. Use POST for /process endpoint."
    }), 405

@app.route('/', methods=['GET'])
def root():
    """Root endpoint with API information"""
    return jsonify({
        "service": "Invention Knowledge Graph Builder (Direct Neo4j)",
        "version": "1.0.0",
        "status": "running",
        "description": "Processes inventions and creates knowledge graphs directly in Neo4j",
        "endpoints": {
            "health": "GET /health",
            "process": "POST /process",
            "process_multiple": "POST /process-multiple"
        },
        "timestamp": datetime.now().isoformat()
    })

@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    # Check database connection
    neo4j_connected = False
    if all([CONFIG['NEO4J_URI'], CONFIG['NEO4J_USERNAME'], CONFIG['NEO4J_PASSWORD']]):
        try:
            test_kg = InventionKnowledgeGraphBuilder(
                CONFIG['NEO4J_URI'], 
                CONFIG['NEO4J_USERNAME'], 
                CONFIG['NEO4J_PASSWORD']
            )
            test_kg.close()
            neo4j_connected = True
        except Exception as e:
            logger.error(f"Neo4j connection test failed: {e}")
    
    return jsonify({
        "status": "healthy",
        "service": "Invention Knowledge Graph Builder (Direct Neo4j)",
        "timestamp": datetime.now().isoformat(),
        "openai_configured": bool(CONFIG['OPENAI_API_KEY']),
        "neo4j_configured": bool(all([CONFIG['NEO4J_URI'], CONFIG['NEO4J_USERNAME'], CONFIG['NEO4J_PASSWORD']])),
        "neo4j_connected": neo4j_connected
    })

@app.route('/process', methods=['POST'])
def process_invention():
    """Main endpoint: Process invention data and create knowledge graph directly in Neo4j"""
    try:
        # Get request data
        data = request.get_json()
        
        if not data:
            return jsonify({
                "success": False,
                "error": "No JSON data provided"
            }), 400
        
        # Validate configuration
        if not client:
            return jsonify({
                "success": False,
                "error": "OpenAI API key not configured"
            }), 500
        
        if not all([CONFIG['NEO4J_URI'], CONFIG['NEO4J_USERNAME'], CONFIG['NEO4J_PASSWORD']]):
            return jsonify({
                "success": False,
                "error": "Neo4j connection not configured. Please set NEO4J_URI, NEO4J_USERNAME, NEO4J_PASSWORD"
            }), 500
        
        # Extract invention data - handle both direct format and nested format
        invention_data = data.get('invention', data)
        
        # Validate required fields
        required_fields = ['title', 'summary', 'problemSolved', 'innovation', 'inventivePrinciple', 'solution', 'justification']
        missing_fields = [field for field in required_fields if field not in invention_data]
        
        if missing_fields:
            return jsonify({
                "success": False,
                "error": f"Missing required invention fields: {', '.join(missing_fields)}"
            }), 400
        
        logger.info(f"Processing invention: {invention_data.get('title', 'Unknown')}")
        
        # Initialize knowledge graph builder
        kg_builder = InventionKnowledgeGraphBuilder(
            CONFIG['NEO4J_URI'], 
            CONFIG['NEO4J_USERNAME'], 
            CONFIG['NEO4J_PASSWORD']
        )
        
        try:
            # Process the invention
            result = process_single_invention_document(invention_data, kg_builder)
            
            # Return successful response
            return jsonify({
                "success": True,
                "invention_title": invention_data.get("title", "Unknown"),
                "entities_extracted": len(result["extraction_result"]["entities"]),
                "relationships_extracted": len(result["extraction_result"]["relationships"]),
                "entities_processed": result["graph_result"]["entities_processed"],
                "new_entities_created": result["graph_result"]["new_entities"],
                "existing_entities_reused": result["graph_result"]["existing_entities"],
                "semantic_relationships_created": result["graph_result"]["semantic_relationships"],
                "cross_invention_relationships_created": result["graph_result"]["cross_invention_relationships"],
                "timestamp": datetime.now().isoformat()
            }), 200
            
        finally:
            kg_builder.close()
        
    except Exception as e:
        logger.error(f"Processing error: {str(e)}")
        return jsonify({
            "success": False,
            "error": f"Processing error: {str(e)}",
            "timestamp": datetime.now().isoformat()
        }), 500

@app.route('/process-multiple', methods=['POST'])
def process_multiple_inventions():
    """Process multiple inventions in a batch"""
    try:
        # Get request data
        data = request.get_json()
        
        if not data:
            return jsonify({
                "success": False,
                "error": "No JSON data provided"
            }), 400
        
        # Extract inventions list
        inventions_list = data.get('inventions')
        
        if not inventions_list:
            return jsonify({
                "success": False,
                "error": "Missing 'inventions' field in request"
            }), 400
        
        if not isinstance(inventions_list, list):
            return jsonify({
                "success": False,
                "error": "'inventions' must be an array"
            }), 400
        
        # Validate configuration
        if not client:
            return jsonify({
                "success": False,
                "error": "OpenAI API key not configured"
            }), 500
        
        if not all([CONFIG['NEO4J_URI'], CONFIG['NEO4J_USERNAME'], CONFIG['NEO4J_PASSWORD']]):
            return jsonify({
                "success": False,
                "error": "Neo4j connection not configured"
            }), 500
        
        # Initialize knowledge graph builder
        kg_builder = InventionKnowledgeGraphBuilder(
            CONFIG['NEO4J_URI'], 
            CONFIG['NEO4J_USERNAME'], 
            CONFIG['NEO4J_PASSWORD']
        )
        
        results = []
        
        try:
            # Process each invention
            for i, invention_data in enumerate(inventions_list):
                # Validate invention data format
                required_fields = ['title', 'summary', 'problemSolved', 'innovation', 'inventivePrinciple', 'solution', 'justification']
                missing_fields = [field for field in required_fields if field not in invention_data]
                
                if missing_fields:
                    results.append({
                        "success": False,
                        "invention_index": i,
                        "invention_title": invention_data.get('title', 'Unknown'),
                        "error": f"Missing required fields: {', '.join(missing_fields)}"
                    })
                    continue
                
                try:
                    # Process the invention
                    result = process_single_invention_document(invention_data, kg_builder)
                    
                    results.append({
                        "success": True,
                        "invention_index": i,
                        "invention_title": invention_data.get("title", "Unknown"),
                        "entities_extracted": len(result["extraction_result"]["entities"]),
                        "relationships_extracted": len(result["extraction_result"]["relationships"]),
                        "entities_processed": result["graph_result"]["entities_processed"],
                        "new_entities_created": result["graph_result"]["new_entities"],
                        "existing_entities_reused": result["graph_result"]["existing_entities"],
                        "semantic_relationships_created": result["graph_result"]["semantic_relationships"],
                        "cross_invention_relationships_created": result["graph_result"]["cross_invention_relationships"]
                    })
                    
                except Exception as e:
                    logger.error(f"Error processing invention {i}: {e}")
                    results.append({
                        "success": False,
                        "invention_index": i,
                        "invention_title": invention_data.get('title', 'Unknown'),
                        "error": str(e)
                    })
            
            return jsonify({
                "success": True,
                "total_inventions": len(inventions_list),
                "processed_successfully": len([r for r in results if r.get("success", False)]),
                "results": results,
                "timestamp": datetime.now().isoformat()
            }), 200
            
        finally:
            kg_builder.close()
    
    except Exception as e:
        logger.error(f"Batch processing error: {str(e)}")
        return jsonify({
            "success": False,
            "error": f"Batch processing error: {str(e)}",
            "timestamp": datetime.now().isoformat()
        }), 500

if __name__ == '__main__':
    # Startup information
    print("=" * 70)
    print("🚀 Invention Knowledge Graph Builder - Direct Neo4j Server")
    print("=" * 70)
    print(f"Host: {CONFIG['HOST']}")
    print(f"Port: {CONFIG['PORT']}")
    print(f"Debug: {CONFIG['DEBUG']}")
    print(f"OpenAI API Key: {'✓ Configured' if CONFIG['OPENAI_API_KEY'] else '✗ Not configured'}")
    print(f"Neo4j URI: {'✓ Configured' if CONFIG['NEO4J_URI'] else '✗ Not configured'}")
    print(f"Neo4j Username: {'✓ Configured' if CONFIG['NEO4J_USERNAME'] else '✗ Not configured'}")
    print(f"Neo4j Password: {'✓ Configured' if CONFIG['NEO4J_PASSWORD'] else '✗ Not configured'}")
    print("\nAvailable endpoints:")
    print("- GET  /         - API information")
    print("- GET  /health   - Health check")
    print("- POST /process  - Process single invention (creates knowledge graph)")
    print("- POST /process-multiple - Process multiple inventions")
    print("\nThis server processes inventions and creates knowledge graphs DIRECTLY in Neo4j")
    print("(Unlike the query server, this executes operations immediately)")
    print("=" * 70)
    
    app.run(
        host=CONFIG['HOST'], 
        port=CONFIG['PORT'], 
        debug=CONFIG['DEBUG'],
        threaded=True
    ) 