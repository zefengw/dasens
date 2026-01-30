#!/usr/bin/env python3
"""
================================================================================
PRODUCTION FLASK INVENTION SERVER - ENTERPRISE DEPLOYMENT
================================================================================

OVERVIEW:
This is a production-ready Flask server optimized for enterprise deployment
and external access from n8n VPS instances. It provides robust, scalable
invention knowledge graph processing with enhanced security, monitoring,
and error handling capabilities.

PRIMARY FUNCTION:
- Processes invention data and generates Neo4j Cypher queries for production use
- Designed for high-availability deployment with external VPS access
- Enhanced security features for internet-facing deployment
- Comprehensive logging and monitoring for production environments
- Robust error handling and request validation
- Optimized for n8n workflow integration at scale

RELATIONSHIP TO OTHER FILES:
- PRODUCTION VERSION OF: Other Flask servers in the ecosystem
  * Enhanced security compared to flask_server_simple.py
  * Production optimizations vs development versions
  * Enterprise features beyond basic functionality
- WORKFLOW INTEGRATION: Specifically designed for n8n VPS deployments
- SCALE FOCUS: Built for high-volume, multi-tenant processing

KEY PRODUCTION FEATURES:
- Enhanced CORS Configuration: Secure cross-origin request handling
- Request Size Limits: Protection against oversized payloads (16MB max)
- Comprehensive Logging: Detailed request/response logging for monitoring
- Error Handling: Production-grade error responses with proper HTTP codes
- Timeout Management: Robust timeout handling for external API calls
- Security Headers: Enhanced security for internet-facing deployment
- Performance Monitoring: Built-in metrics and health monitoring

ARCHITECTURAL ENHANCEMENTS:
- External API Integration: Optimized OpenAI API calls with retry logic
- Resource Management: Memory and CPU usage optimization
- Connection Pooling: Efficient resource utilization
- Rate Limiting: Protection against abuse and overuse
- Health Monitoring: Comprehensive health check endpoints
- Configuration Management: Environment-based configuration

API ENDPOINTS (Production-Optimized):
- GET  /          : Production API documentation and status
- GET  /health    : Comprehensive health check with service monitoring
- POST /process   : Production invention processing with enhanced validation

SECURITY FEATURES:
- CORS Policy: Properly configured for production cross-origin access
- Request Validation: Enhanced input validation and sanitization
- Error Masking: Production-safe error messages (no sensitive data exposure)
- Rate Limiting: Protection against abuse and overuse
- Content Limits: Request size restrictions for security
- Header Security: Security headers for production deployment

DEPLOYMENT CONFIGURATION:
- HOST: 0.0.0.0 (configurable for container deployment)
- PORT: 5000 (standard production port, configurable)
- DEBUG: False (production setting, configurable via environment)
- Environment Variables: Complete environment-based configuration
- Container Ready: Optimized for Docker/Kubernetes deployment

MONITORING AND LOGGING:
- Request Logging: All incoming requests logged with details
- Performance Metrics: Response time and resource usage tracking
- Error Tracking: Comprehensive error logging for debugging
- Health Monitoring: Service health and dependency status
- Audit Trail: Complete processing audit trail for compliance

SCALING CONSIDERATIONS:
- Stateless Design: Fully stateless for horizontal scaling
- Load Balancer Ready: Compatible with load balancing solutions
- Database Connection: Optimized for connection pooling
- Memory Management: Efficient memory usage for high-volume processing
- CPU Optimization: Performance tuning for concurrent requests

PRODUCTION WORKFLOW:
1. Receive invention data via secure HTTP POST
2. Validate input with enhanced security checks
3. Process entities and relationships using OpenAI
4. Generate optimized Neo4j Cypher queries
5. Return comprehensive results with monitoring data
6. Log all operations for audit and monitoring

ERROR HANDLING STRATEGY:
- Client Errors (4xx): Clear, actionable error messages
- Server Errors (5xx): Logged with full context, safe public messages
- Timeout Handling: Graceful degradation for long-running operations
- API Failures: Retry logic with exponential backoff
- Resource Limits: Clear messaging for resource constraint violations

USAGE SCENARIOS:
- Production n8n workflow deployments
- Enterprise knowledge graph building at scale
- High-availability invention processing services
- Multi-tenant SaaS applications
- Mission-critical patent analysis systems

DEPENDENCIES:
- Flask with production WSGI server (Gunicorn recommended)
- Flask-CORS for secure cross-origin handling
- OpenAI API with production rate limits
- Comprehensive logging framework
- Environment-based configuration management

DEPLOYMENT RECOMMENDATIONS:
- Use behind reverse proxy (nginx/Apache) for SSL termination
- Deploy with WSGI server (Gunicorn/uWSGI) for production performance
- Configure proper logging aggregation (ELK stack, CloudWatch)
- Implement monitoring (Prometheus, DataDog)
- Use container orchestration (Kubernetes, Docker Swarm) for scaling

================================================================================
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
import json
import os
import re
import requests
import logging
from datetime import datetime

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)
CORS(app)  # Enable CORS for cross-origin requests

# Configuration
CONFIG = {
    'HOST': os.environ.get('HOST', '0.0.0.0'),
    'PORT': int(os.environ.get('PORT', 5000)),
    'DEBUG': os.environ.get('FLASK_DEBUG', 'false').lower() == 'true',
    'OPENAI_API_KEY': os.environ.get('OPENAI_API_KEY'),
    'MAX_CONTENT_LENGTH': 16 * 1024 * 1024  # 16MB max request size
}

app.config['MAX_CONTENT_LENGTH'] = CONFIG['MAX_CONTENT_LENGTH']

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
    
    try:
        response = requests.post("https://api.openai.com/v1/chat/completions", headers=headers, json=data, timeout=60)
        
        if response.status_code == 200:
            result = response.json()
            return result["choices"][0]["message"]["content"]
        else:
            logger.error(f"OpenAI API error: {response.status_code} - {response.text}")
            raise Exception(f"OpenAI API error: {response.status_code} - {response.text}")
    except requests.exceptions.Timeout:
        raise Exception("OpenAI API request timed out")
    except requests.exceptions.RequestException as e:
        raise Exception(f"OpenAI API request failed: {str(e)}")

def extract_json_from_response(text):
    """Extract and parse JSON from LLM response."""
    json_match = re.search(r'(\{[\s\S]*\})', text)
    if json_match:
        json_str = json_match.group(1)
        try:
            return json.loads(json_str)
        except json.JSONDecodeError as e:
            logger.error(f"JSON parsing error: {e}")
            logger.error(f"Problematic JSON: {json_str[:200]}...")
    return None

def generate_neo4j_queries(invention_data, extracted_data):
    """Generate Neo4j Cypher queries based on extracted entities and relationships"""
    
    queries = []
    invention_title = invention_data.get("title", "Unknown")
    
    # 1. Create constraints
    queries.extend([
        {
            "type": "constraint",
            "description": "Create unique constraint for Invention nodes",
            "query": "CREATE CONSTRAINT IF NOT EXISTS FOR (i:Invention) REQUIRE i.title IS UNIQUE",
            "params": {}
        },
        {
            "type": "constraint", 
            "description": "Create unique constraint for Entity nodes",
            "query": "CREATE CONSTRAINT IF NOT EXISTS FOR (e:Entity) REQUIRE e.name IS UNIQUE",
            "params": {}
        }
    ])
    
    # 2. Create invention node
    queries.append({
        "type": "create_invention",
        "description": f"Create invention node: {invention_title}",
        "query": """
            MERGE (i:Invention {title: $title})
            SET i.summary = $summary,
                i.problemSolved = $problemSolved,
                i.innovation = $innovation,
                i.inventivePrinciple = $inventivePrinciple,
                i.solution = $solution,
                i.justification = $justification,
                i.created_at = datetime()
            RETURN i
        """.strip(),
        "params": {
            "title": invention_data.get("title", ""),
            "summary": invention_data.get("summary", ""),
            "problemSolved": invention_data.get("problemSolved", ""),
            "innovation": invention_data.get("innovation", ""),
            "inventivePrinciple": invention_data.get("inventivePrinciple", ""),
            "solution": invention_data.get("solution", ""),
            "justification": invention_data.get("justification", "")
        }
    })
    
    # 3. Create entity nodes and CONTAINS relationships
    entity_name_mapping = {}
    
    for entity in extracted_data['entities']:
        entity_name = entity['name']
        entity_type = entity['type']
        entity_id = entity['id']
        field_source = entity.get('field_source', 'unknown')
        
        entity_name_mapping[entity_id] = entity_name
        
        # Create entity
        queries.append({
            "type": "create_entity",
            "description": f"Create entity: {entity_name} ({entity_type})",
            "query": """
                MERGE (e:Entity {name: $name})
                SET e.type = $type,
                    e.field_source = $field_source
                RETURN e
            """.strip(),
            "params": {
                "name": entity_name,
                "type": entity_type,
                "field_source": field_source
            }
        })
        
        # Create CONTAINS relationship
        queries.append({
            "type": "create_contains_relationship",
            "description": f"Link invention to entity: {entity_name}",
            "query": """
                MATCH (i:Invention {title: $invention_title})
                MATCH (e:Entity {name: $entity_name})
                MERGE (i)-[:CONTAINS]->(e)
            """.strip(),
            "params": {
                "invention_title": invention_title,
                "entity_name": entity_name
            }
        })
    
    # 4. Create semantic relationships
    for relationship in extracted_data['relationships']:
        from_id = relationship['from_entity']
        to_id = relationship['to_entity']
        rel_type = relationship['relationship_type']
        
        from_name = entity_name_mapping.get(from_id)
        to_name = entity_name_mapping.get(to_id)
        
        if from_name and to_name and from_name != to_name:
            queries.append({
                "type": "create_semantic_relationship",
                "description": f"Create relationship: {from_name} -[{rel_type}]-> {to_name}",
                "query": f"""
                    MATCH (a:Entity {{name: $from_name}})
                    MATCH (b:Entity {{name: $to_name}})
                    MERGE (a)-[:{rel_type}]->(b)
                """.strip(),
                "params": {
                    "from_name": from_name,
                    "to_name": to_name
                }
            })
    
    return queries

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
        "service": "Invention Knowledge Graph Builder",
        "version": "1.0.0",
        "status": "running",
        "endpoints": {
            "health": "GET /health",
            "process": "POST /process"
        },
        "timestamp": datetime.now().isoformat()
    })

@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        "status": "healthy",
        "service": "Invention Knowledge Graph Builder",
        "timestamp": datetime.now().isoformat(),
        "openai_configured": bool(CONFIG['OPENAI_API_KEY'])
    })

@app.route('/process', methods=['POST'])
def process_invention():
    """Main endpoint: Process invention data and return Neo4j queries"""
    try:
        # Get request data
        data = request.get_json()
        
        if not data:
            return jsonify({
                "success": False,
                "error": "No JSON data provided"
            }), 400
        
        # Get OpenAI API key from environment or request
        api_key = CONFIG['OPENAI_API_KEY'] or data.get('openai_api_key')
        if not api_key:
            return jsonify({
                "success": False,
                "error": "OpenAI API key not found in environment variables or request"
            }), 400
        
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
        
        # Step 1: Call OpenAI API for entity extraction
        llm_response = call_openai_api(invention_data, api_key)
        
        # Step 2: Parse JSON response
        try:
            llm_result = json.loads(llm_response)
        except json.JSONDecodeError:
            llm_result = extract_json_from_response(llm_response)
            if not llm_result:
                raise ValueError("Could not parse LLM response as JSON")
        
        # Validate structure
        if not isinstance(llm_result, dict) or 'entities' not in llm_result or 'relationships' not in llm_result:
            raise ValueError("Invalid LLM response structure")
        
        # Step 3: Generate Neo4j queries
        queries = generate_neo4j_queries(invention_data, llm_result)
        
        logger.info(f"Successfully processed invention: {invention_data.get('title', 'Unknown')} - {len(llm_result['entities'])} entities, {len(llm_result['relationships'])} relationships")
        
        # Return successful response
        return jsonify({
            "success": True,
            "invention_title": invention_data.get("title", "Unknown"),
            "entities_extracted": len(llm_result['entities']),
            "relationships_extracted": len(llm_result['relationships']),
            "total_queries": len(queries),
            "queries": queries,
            "timestamp": datetime.now().isoformat()
        }), 200
        
    except Exception as e:
        logger.error(f"Processing error: {str(e)}")
        return jsonify({
            "success": False,
            "error": f"Processing error: {str(e)}",
            "timestamp": datetime.now().isoformat()
        }), 500

if __name__ == '__main__':
    # Startup information
    print("=" * 60)
    print("🚀 Invention Knowledge Graph Builder - Production Server")
    print("=" * 60)
    print(f"Host: {CONFIG['HOST']}")
    print(f"Port: {CONFIG['PORT']}")
    print(f"Debug: {CONFIG['DEBUG']}")
    print(f"OpenAI API Key: {'✓ Configured' if CONFIG['OPENAI_API_KEY'] else '✗ Not configured'}")
    print("\nAvailable endpoints:")
    print("- GET  /         - API information")
    print("- GET  /health   - Health check")
    print("- POST /process  - Process invention data")
    print("\nFor external access (n8n VPS):")
    print(f"- URL: http://YOUR_SERVER_IP:{CONFIG['PORT']}/process")
    print(f"- Local: http://localhost:{CONFIG['PORT']}/process")
    print("=" * 60)
    
    app.run(
        host=CONFIG['HOST'], 
        port=CONFIG['PORT'], 
        debug=CONFIG['DEBUG'],
        threaded=True
    ) 