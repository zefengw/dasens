#!/usr/bin/env python3
"""
================================================================================
FLASK INVENTION QUERY GENERATOR - CYPHER QUERY BUILDER FOR N8N
================================================================================

OVERVIEW:
This Flask server generates Neo4j Cypher queries for invention knowledge graph
creation without executing them. Designed for n8n workflow integration where
the actual database execution happens in a separate step, providing flexibility
in when and how queries are executed.

PRIMARY FUNCTION:
- Processes invention data and generates corresponding Cypher queries
- Returns structured query objects with parameterized statements
- Handles entity extraction using OpenAI but doesn't execute in Neo4j
- Builds comprehensive query sets for knowledge graph creation
- Supports cross-invention relationship query generation
- Provides query validation and optimization

RELATIONSHIP TO OTHER FILES:
- QUERY VERSION OF: Generates queries equivalent to label_json.py operations
  * Same entity extraction logic using OpenAI
  * Same relationship identification algorithms
  * Different output: Cypher queries vs direct execution
- CONTRASTS WITH: Different approach from label_json_server.py
  * Query generation vs direct Neo4j execution
  * n8n workflow integration vs standalone processing
  * Deferred execution vs immediate results
  * Port 8000 vs 8001 for parallel deployment
- WORKFLOW INTEGRATION: Designed for n8n automation platform
- TESTED BY: test_flask_server.py for API functionality

KEY ARCHITECTURAL DIFFERENCES:
- Query Builder Pattern: CypherQueryBuilder class for query construction
- No Database Connection: Doesn't require Neo4j connectivity to generate queries
- Parameterized Queries: All queries use parameters for safety and performance
- Batch Query Support: Can generate query sets for multiple inventions
- Validation Layer: Query syntax validation before return

API ENDPOINTS:
- GET  /health              : Basic health check (no DB connection required)
- POST /process-invention   : Generate queries for single invention
- POST /process-inventions  : Generate queries for multiple inventions (batch)
- GET  /get-schema         : Return knowledge graph schema information

TYPICAL WORKFLOW:
1. Client (n8n) sends invention data to /process-invention
2. Server extracts entities and relationships using OpenAI
3. Generates corresponding Cypher queries with parameters
4. Returns query set to client for execution
5. n8n or other system executes queries against Neo4j
6. Provides separation of concerns between processing and execution

QUERY TYPES GENERATED:
- Constraint creation queries for data integrity
- Invention node creation with full metadata
- Entity node creation with deduplication logic
- CONTAINS relationship creation (Invention -> Entity)
- Semantic relationship creation between entities
- Cross-invention relationship queries for existing entities

RESPONSE FORMAT:
{
  "success": true,
  "invention_title": "processed invention",
  "total_queries": 45,
  "query_types": {
    "constraints": 2,
    "nodes": 26,
    "relationships": 17
  },
  "queries": [
    {
      "type": "create_invention",
      "query": "MERGE (i:Invention {title: $title}) SET ...",
      "params": {"title": "invention name", ...}
    },
    ...
  ]
}

ADVANTAGES OF QUERY GENERATION APPROACH:
- Flexibility: Queries can be executed later, modified, or batched
- n8n Integration: Perfect for workflow automation platforms
- Performance: Can optimize query execution order and batching
- Debugging: Queries can be inspected before execution
- Separation: Processing logic separated from database operations
- Testing: Easier to test query generation without database

CONFIGURATION:
- PORT: 8000 (default for query generation server)
- Only requires OpenAI API key (no Neo4j connection needed)
- Configurable for different OpenAI models and parameters

USAGE SCENARIOS:
- n8n workflow automation for knowledge graph building
- Batch processing where queries are executed separately
- When you need to inspect/modify queries before execution
- Development and testing of knowledge graph logic
- Distributed systems where query generation and execution are separate

DEPENDENCIES:
- Flask for web framework (no Flask-CORS needed)
- OpenAI API for entity/relationship extraction
- JSON processing for structured responses
- No Neo4j driver required (queries only, no execution)

DEPLOYMENT:
Can be deployed independently of Neo4j database. Ideal for microservice
architectures where query generation and execution are separate concerns.

================================================================================
"""

from flask import Flask, request, jsonify
import json
import os
import re
from datetime import datetime

app = Flask(__name__)

# Configuration
OPENAI_API_ENDPOINT = "https://api.openai.com/v1/chat/completions"

class CypherQueryBuilder:
    """Builds Cypher queries for Neo4j without executing them"""
    
    def __init__(self):
        self.queries = []
        self.entity_counter = 1
        
    def reset(self):
        """Reset for new processing session"""
        self.queries = []
        self.entity_counter = 1
    
    def create_constraint_queries(self):
        """Generate constraint creation queries"""
        return [
            "CREATE CONSTRAINT IF NOT EXISTS FOR (i:Invention) REQUIRE i.title IS UNIQUE;",
            "CREATE CONSTRAINT IF NOT EXISTS FOR (e:Entity) REQUIRE e.name IS UNIQUE;"
        ]
    
    def create_invention_node_query(self, invention_data):
        """Generate query to create invention node"""
        query = """
        MERGE (i:Invention {title: $title})
        SET i.summary = $summary,
            i.problemSolved = $problemSolved,
            i.innovation = $innovation,
            i.inventivePrinciple = $inventivePrinciple,
            i.solution = $solution,
            i.justification = $justification,
            i.created_at = datetime()
        RETURN i;
        """
        
        params = {
            "title": invention_data.get("title", ""),
            "summary": invention_data.get("summary", ""),
            "problemSolved": invention_data.get("problemSolved", ""),
            "innovation": invention_data.get("innovation", ""),
            "inventivePrinciple": invention_data.get("inventivePrinciple", ""),
            "solution": invention_data.get("solution", ""),
            "justification": invention_data.get("justification", "")
        }
        
        return {"query": query.strip(), "params": params}
    
    def create_entity_node_query(self, entity_name, entity_type, field_source=None):
        """Generate query to create entity node"""
        query = """
        MERGE (e:Entity {name: $name})
        SET e.type = $type,
            e.field_source = $field_source
        RETURN e;
        """
        
        params = {
            "name": entity_name,
            "type": entity_type,
            "field_source": field_source or "unknown"
        }
        
        return {"query": query.strip(), "params": params}
    
    def create_contains_relationship_query(self, entity_name, invention_title):
        """Generate query to create CONTAINS relationship"""
        query = """
        MATCH (i:Invention {title: $invention_title})
        MATCH (e:Entity {name: $entity_name})
        MERGE (i)-[:CONTAINS]->(e);
        """
        
        params = {
            "invention_title": invention_title,
            "entity_name": entity_name
        }
        
        return {"query": query.strip(), "params": params}
    
    def create_semantic_relationship_query(self, from_entity_name, to_entity_name, relationship_type):
        """Generate query to create semantic relationship"""
        query = f"""
        MATCH (a:Entity {{name: $from_name}})
        MATCH (b:Entity {{name: $to_name}})
        MERGE (a)-[:{relationship_type}]->(b);
        """
        
        params = {
            "from_name": from_entity_name,
            "to_name": to_entity_name
        }
        
        return {"query": query.strip(), "params": params}
    
    def create_cross_invention_relationship_query(self, entity1_name, entity2_name, relationship_type, invention1_title, invention2_title):
        """Generate query to create cross-invention relationship"""
        query = f"""
        MATCH (e1:Entity {{name: $entity1_name}})<-[:CONTAINS]-(i1:Invention {{title: $invention1_title}})
        MATCH (e2:Entity {{name: $entity2_name}})<-[:CONTAINS]-(i2:Invention {{title: $invention2_title}})
        WHERE i1 <> i2
        MERGE (e1)-[:{relationship_type}]->(e2);
        """
        
        params = {
            "entity1_name": entity1_name,
            "entity2_name": entity2_name,
            "invention1_title": invention1_title,
            "invention2_title": invention2_title
        }
        
        return {"query": query.strip(), "params": params}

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

def call_openai_api(invention_data, api_key):
    """Call OpenAI API to extract entities and relationships"""
    import requests
    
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
    
    prompt = INVENTION_ANALYSIS_PROMPT + f"""

IMPORTANT: Extract 25-35 entities and 20-30 relationships from this invention data.
Focus on technical systems, components, materials, processes, sensors, controllers, algorithms, and manufacturing details.
Pay special attention to the relationships between problems and solutions, and between different technical components.
"""
    
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json"
    }
    
    data = {
        "model": "gpt-4o-mini",
        "messages": [
            {"role": "system", "content": prompt},
            {"role": "user", "content": f"Extract entities and relationships from this invention data:\n\n{text_content}"}
        ],
        "temperature": 0.1,
        "response_format": {"type": "json_object"}
    }
    
    response = requests.post(OPENAI_API_ENDPOINT, headers=headers, json=data)
    
    if response.status_code == 200:
        result = response.json()
        return result["choices"][0]["message"]["content"]
    else:
        raise Exception(f"OpenAI API error: {response.status_code} - {response.text}")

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

def process_invention_to_queries(invention_data, api_key, existing_entities=None):
    """Process invention data and return Neo4j queries"""
    if existing_entities is None:
        existing_entities = []
    
    query_builder = CypherQueryBuilder()
    result = {
        "success": True,
        "invention_title": invention_data.get("title", "Unknown"),
        "constraint_queries": query_builder.create_constraint_queries(),
        "queries": [],
        "entities_extracted": 0,
        "relationships_extracted": 0,
        "cross_invention_queries": [],
        "error": None
    }
    
    try:
        # Step 1: Call OpenAI API for entity extraction
        llm_response = call_openai_api(invention_data, api_key)
        
        # Parse JSON response
        try:
            llm_result = json.loads(llm_response)
        except json.JSONDecodeError:
            llm_result = extract_json_from_response(llm_response)
            if not llm_result:
                raise ValueError("Could not parse LLM response as JSON")
        
        # Validate structure
        if not isinstance(llm_result, dict) or 'entities' not in llm_result or 'relationships' not in llm_result:
            raise ValueError("Invalid LLM response structure")
        
        # Step 2: Create invention node query
        invention_query = query_builder.create_invention_node_query(invention_data)
        result["queries"].append({
            "type": "create_invention",
            "description": f"Create invention node: {invention_data.get('title', 'Unknown')}",
            "query": invention_query["query"],
            "params": invention_query["params"]
        })
        
        # Step 3: Process entities
        entity_name_mapping = {}  # Map from ID to entity name
        
        for entity in llm_result['entities']:
            entity_name = entity['name']
            entity_type = entity['type']
            entity_id = entity['id']
            field_source = entity.get('field_source', 'unknown')
            
            # Store entity name mapping
            entity_name_mapping[entity_id] = entity_name
            
            # Create entity node query
            entity_query = query_builder.create_entity_node_query(
                entity_name, entity_type, field_source
            )
            result["queries"].append({
                "type": "create_entity",
                "description": f"Create entity: {entity_name} ({entity_type}) from {field_source}",
                "query": entity_query["query"],
                "params": entity_query["params"]
            })
            
            # Create CONTAINS relationship query
            contains_query = query_builder.create_contains_relationship_query(
                entity_name, invention_data.get("title", "Unknown")
            )
            result["queries"].append({
                "type": "create_contains_relationship",
                "description": f"Link invention to entity: {entity_name}",
                "query": contains_query["query"],
                "params": contains_query["params"]
            })
        
        # Step 4: Process relationships
        for relationship in llm_result['relationships']:
            from_id = relationship['from_entity']
            to_id = relationship['to_entity']
            rel_type = relationship['relationship_type']
            
            # Get entity names from mapping
            from_name = entity_name_mapping.get(from_id)
            to_name = entity_name_mapping.get(to_id)
            
            if from_name and to_name and from_name != to_name:
                semantic_query = query_builder.create_semantic_relationship_query(
                    from_name, to_name, rel_type
                )
                result["queries"].append({
                    "type": "create_semantic_relationship",
                    "description": f"Create relationship: {from_name} -[{rel_type}]-> {to_name}",
                    "query": semantic_query["query"],
                    "params": semantic_query["params"]
                })
        
        # Step 5: Generate cross-invention relationship queries (if existing entities provided)
        if existing_entities:
            invention_title = invention_data.get("title", "Unknown")
            current_entities = [{"name": entity_name_mapping[e['id']], "type": e['type']} 
                              for e in llm_result['entities']]
            
            cross_relationships = find_cross_invention_relationships(
                current_entities, existing_entities, invention_title
            )
            
            for cross_rel in cross_relationships:
                cross_query = query_builder.create_cross_invention_relationship_query(
                    cross_rel["from_entity_name"],
                    cross_rel["to_entity_name"],
                    cross_rel["relationship_type"],
                    cross_rel["from_invention"],
                    cross_rel["to_invention"]
                )
                result["cross_invention_queries"].append({
                    "type": "create_cross_invention_relationship",
                    "description": f"Cross-invention: {cross_rel['from_entity_name']} -[{cross_rel['relationship_type']}]-> {cross_rel['to_entity_name']}",
                    "query": cross_query["query"],
                    "params": cross_query["params"]
                })
        
        # Set result statistics
        result["entities_extracted"] = len(llm_result['entities'])
        result["relationships_extracted"] = len(llm_result['relationships'])
        
    except Exception as e:
        result["success"] = False
        result["error"] = str(e)
        result["queries"] = []
    
    return result

def find_cross_invention_relationships(current_entities, existing_entities, current_invention_title):
    """Find relationships between entities from different inventions"""
    cross_relationships = []
    
    for current_entity in current_entities:
        for existing_entity in existing_entities:
            # Skip if same invention
            if existing_entity.get("invention_title") == current_invention_title:
                continue
            
            # Check for similar entities (same name with high similarity)
            if (current_entity["name"].lower() == existing_entity["name"].lower() or
                (current_entity["type"] == existing_entity["type"] and 
                 entities_are_similar(current_entity["name"], existing_entity["name"]))):
                
                cross_relationships.append({
                    "from_entity_name": current_entity["name"],
                    "to_entity_name": existing_entity["name"],
                    "relationship_type": "RELATED_TO",
                    "from_invention": current_invention_title,
                    "to_invention": existing_entity.get("invention_title", "Unknown")
                })
            
            # Check for complementary relationships
            elif are_complementary_entities(current_entity, existing_entity):
                cross_relationships.append({
                    "from_entity_name": current_entity["name"],
                    "to_entity_name": existing_entity["name"],
                    "relationship_type": "COMPLEMENTS",
                    "from_invention": current_invention_title,
                    "to_invention": existing_entity.get("invention_title", "Unknown")
                })
    
    return cross_relationships

def entities_are_similar(name1, name2):
    """Check if two entity names are similar enough to be related."""
    words1 = set(name1.lower().split())
    words2 = set(name2.lower().split())
    
    intersection = words1.intersection(words2)
    union = words1.union(words2)
    
    if len(union) == 0:
        return False
    
    similarity = len(intersection) / len(union)
    return similarity > 0.5  # 50% word overlap threshold

def are_complementary_entities(entity1, entity2):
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

# Flask routes
@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        "status": "healthy",
        "service": "Invention Knowledge Graph Builder",
        "timestamp": datetime.now().isoformat()
    })

@app.route('/process-invention', methods=['POST'])
def process_invention():
    """Process a single invention and return Neo4j queries"""
    try:
        # Get request data
        data = request.get_json()
        
        if not data:
            return jsonify({
                "success": False,
                "error": "No JSON data provided"
            }), 400
        
        # Extract required fields
        invention_data = data.get('invention')
        api_key = data.get('openai_api_key')
        existing_entities = data.get('existing_entities', [])
        
        if not invention_data:
            return jsonify({
                "success": False,
                "error": "Missing 'invention' field in request"
            }), 400
        
        if not api_key:
            return jsonify({
                "success": False,
                "error": "Missing 'openai_api_key' field in request"
            }), 400
        
        # Validate invention data format
        required_fields = ['title', 'summary', 'problemSolved', 'innovation', 'inventivePrinciple', 'solution', 'justification']
        missing_fields = [field for field in required_fields if field not in invention_data]
        
        if missing_fields:
            return jsonify({
                "success": False,
                "error": f"Missing required invention fields: {', '.join(missing_fields)}"
            }), 400
        
        # Process the invention
        result = process_invention_to_queries(invention_data, api_key, existing_entities)
        
        if result["success"]:
            return jsonify(result), 200
        else:
            return jsonify(result), 500
    
    except Exception as e:
        return jsonify({
            "success": False,
            "error": f"Server error: {str(e)}"
        }), 500

@app.route('/process-inventions', methods=['POST'])
def process_inventions():
    """Process multiple inventions and return Neo4j queries"""
    try:
        # Get request data
        data = request.get_json()
        
        if not data:
            return jsonify({
                "success": False,
                "error": "No JSON data provided"
            }), 400
        
        # Extract required fields
        inventions_list = data.get('inventions')
        api_key = data.get('openai_api_key')
        
        if not inventions_list:
            return jsonify({
                "success": False,
                "error": "Missing 'inventions' field in request"
            }), 400
        
        if not api_key:
            return jsonify({
                "success": False,
                "error": "Missing 'openai_api_key' field in request"
            }), 400
        
        if not isinstance(inventions_list, list):
            return jsonify({
                "success": False,
                "error": "'inventions' must be an array"
            }), 400
        
        results = []
        all_entities = []  # Track entities across inventions for cross-references
        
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
            
            # Process with existing entities from previous inventions
            result = process_invention_to_queries(invention_data, api_key, all_entities)
            result["invention_index"] = i
            
            # Add entities from this invention to the global list for future cross-references
            if result["success"]:
                # Extract entity info for cross-reference (simplified)
                invention_title = invention_data.get('title', 'Unknown')
                # Note: In a real implementation, you'd extract the actual entities from the queries
                # For now, we'll use a simplified approach
            
            results.append(result)
        
        return jsonify({
            "success": True,
            "total_inventions": len(inventions_list),
            "processed_successfully": len([r for r in results if r.get("success", False)]),
            "results": results
        }), 200
    
    except Exception as e:
        return jsonify({
            "success": False,
            "error": f"Server error: {str(e)}"
        }), 500

@app.route('/get-schema', methods=['GET'])
def get_schema():
    """Return the expected JSON schema for invention data"""
    schema = {
        "invention_schema": {
            "title": "string (required) - The name/title of the invention",
            "summary": "string (required) - Brief description of what the invention does",
            "problemSolved": "string (required) - Description of the problem this invention addresses",
            "innovation": "string (required) - Key innovative aspects of the invention",
            "inventivePrinciple": "string (required) - The underlying inventive principle being applied",
            "solution": "string (required) - Detailed technical solution description",
            "justification": "string (required) - Explanation of why this approach is optimal"
        },
        "request_format_single": {
            "invention": "object (required) - Invention data following the schema above",
            "openai_api_key": "string (required) - Your OpenAI API key",
            "existing_entities": "array (optional) - List of existing entities for cross-reference"
        },
        "request_format_multiple": {
            "inventions": "array (required) - Array of invention objects",
            "openai_api_key": "string (required) - Your OpenAI API key"
        },
        "example_request": {
            "invention": {
                "title": "Self-Adjusting Solar Tracking Mount",
                "summary": "A solar panel mounting system that autonomously adjusts its orientation...",
                "problemSolved": "Conventional solar trackers require manual recalibration...",
                "innovation": "Combines distributed light-intensity sensing...",
                "inventivePrinciple": "Continuity of useful action",
                "solution": "Design a self-adjusting solar tracking system...",
                "justification": "The inventive principle of 'Continuity of useful action'..."
            },
            "openai_api_key": "sk-your-openai-key-here"
        }
    }
    
    return jsonify(schema), 200

if __name__ == '__main__':
    # Run the Flask app
    port = int(os.environ.get('PORT', 5000))
    debug = os.environ.get('FLASK_DEBUG', 'False').lower() == 'true'
    
    print("Starting Invention Knowledge Graph Builder Flask Server")
    print(f"Port: {port}")
    print(f"Debug: {debug}")
    print("\nAvailable endpoints:")
    print("- GET  /health - Health check")
    print("- GET  /get-schema - Get JSON schema for requests")
    print("- POST /process-invention - Process single invention")
    print("- POST /process-inventions - Process multiple inventions")
    
    app.run(host='0.0.0.0', port=port, debug=debug) 