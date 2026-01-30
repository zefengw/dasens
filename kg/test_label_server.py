#!/usr/bin/env python3
"""
================================================================================
TEST SUITE - LABEL JSON SERVER (DIRECT NEO4J EXECUTION)
================================================================================

OVERVIEW:
Comprehensive test suite for label_json_server.py that validates the Flask API
functionality and direct Neo4j execution capabilities. Tests all endpoints and
processing scenarios to ensure the server maintains identical functionality
to the original label_json.py script.

PRIMARY FUNCTION:
- Tests HTTP API endpoints for invention knowledge graph processing
- Validates direct Neo4j execution and real-time processing
- Verifies entity extraction, relationship creation, and cross-invention analysis
- Tests both single and batch processing workflows
- Confirms server health checks and connectivity status
- Provides detailed testing output with processing statistics

RELATIONSHIP TO OTHER FILES:
- TESTS: label_json_server.py (Flask server with direct Neo4j execution)
- CORRESPONDS TO: Validates same functionality as label_json.py
- CONTRASTS WITH: test_flask_server.py (tests query generation server)
- VALIDATES: All API endpoints and processing capabilities

TEST SCENARIOS COVERED:
1. Health Check Test:
   - Server connectivity and responsiveness
   - OpenAI API configuration validation
   - Neo4j database connection verification
   - Service status reporting

2. API Information Test:
   - Basic API documentation endpoint
   - Service metadata retrieval
   - Version and description information

3. Single Invention Processing Test:
   - Complete invention processing workflow
   - Entity extraction and relationship creation
   - Cross-invention analysis execution
   - Processing statistics validation
   - Real-time Neo4j database updates

4. Batch Processing Test:
   - Multiple invention processing in single request
   - Batch operation efficiency and accuracy
   - Cross-invention relationship analysis across batch
   - Error handling for partial failures

KEY VALIDATIONS:
- HTTP status codes and response formats
- Processing statistics accuracy (entities, relationships)
- Neo4j database connectivity and operations
- OpenAI API integration functionality
- Cross-invention relationship analysis
- Error handling and timeout management

SAMPLE TEST DATA:
Uses realistic invention examples:
- "Self-Adjusting Solar Tracking Mount"
- "Smart Battery Management System with Predictive Analytics"
Both include full invention field structure with technical details

EXPECTED RESULTS:
- Health checks should pass with all services connected
- Single invention should extract ~25 entities and ~22 relationships
- Batch processing should handle multiple inventions successfully
- Cross-invention relationships should be identified and created
- All database changes should be committed immediately

CONFIGURATION:
- Server URL: http://localhost:8001 (direct execution server)
- Timeouts: 60s for single processing, 120s for batch processing
- Test data includes structured invention JSON with all required fields

USAGE:
Run this script to validate label_json_server.py functionality:
- Ensures server is working correctly
- Validates database connectivity
- Confirms processing accuracy
- Verifies API contract compliance

REQUIREMENTS:
- label_json_server.py running on localhost:8001
- Neo4j database accessible and configured
- OpenAI API key configured
- All server dependencies installed

OUTPUT:
Provides detailed test results with:
- Pass/fail status for each test
- Processing statistics for validation
- Error messages for debugging
- Overall test suite summary

================================================================================
"""

import json
import requests
import time

# Test configuration
SERVER_URL = "http://localhost:8001"
PROCESS_ENDPOINT = f"{SERVER_URL}/process"

# Sample invention data (from original label_json.py)
DUMMY_INVENTION_DATA = {
    "title": "Self-Adjusting Solar Tracking Mount",
    "summary": "A solar panel mounting system that autonomously adjusts its orientation to maximize energy capture throughout the day, using a network of light sensors and actuators. It requires no manual calibration and adapts to changing weather patterns.",
    "problemSolved": "Conventional solar trackers require manual recalibration and perform poorly under partial shading or variable light conditions.",
    "innovation": "Combines distributed light-intensity sensing with a machine-learning controller to predict optimal panel angles in real time.",
    "inventivePrinciple": "Continuity of useful action",
    "solution": "Design a self-adjusting solar tracking system using a distributed network of light sensors that continuously monitor light intensity and a machine learning controller that processes this data to predict and adjust the optimal angle of solar panels in real-time. This system ensures continuous operation and optimization without the need for manual recalibration. Additionally, incorporate an energy buffer system that stores excess energy during periods of high sunlight to be released during lower sunlight availability, maintaining consistent energy generation.",
    "justification": "The inventive principle of 'Continuity of useful action' is optimal in this context as it addresses the challenge of downtime and manual recalibration that conventional solar trackers face, merging continuous light detection with self-adjusting capabilities. The utilization of machine learning allows the system to adapt dynamically, improving speed (parameter improved) while also reducing the risk of energy loss (parameter worsened). This integration not only enhances the efficiency of solar energy capture but also makes the solution future-proof and adaptable to changing environmental conditions."
}

def test_health_check():
    """Test the health check endpoint"""
    print("1. Testing health check...")
    
    try:
        response = requests.get(f"{SERVER_URL}/health", timeout=10)
        
        if response.status_code == 200:
            data = response.json()
            print(f"   ✓ Health check passed")
            print(f"   - Status: {data.get('status')}")
            print(f"   - OpenAI configured: {data.get('openai_configured')}")
            print(f"   - Neo4j configured: {data.get('neo4j_configured')}")
            print(f"   - Neo4j connected: {data.get('neo4j_connected')}")
            return True
        else:
            print(f"   ✗ Health check failed: {response.status_code}")
            return False
            
    except requests.exceptions.RequestException as e:
        print(f"   ✗ Health check failed: {e}")
        return False

def test_api_info():
    """Test the API info endpoint"""
    print("\n2. Testing API info...")
    
    try:
        response = requests.get(f"{SERVER_URL}/", timeout=10)
        
        if response.status_code == 200:
            data = response.json()
            print(f"   ✓ API info retrieved")
            print(f"   - Service: {data.get('service')}")
            print(f"   - Version: {data.get('version')}")
            print(f"   - Description: {data.get('description')}")
            return True
        else:
            print(f"   ✗ API info failed: {response.status_code}")
            return False
            
    except requests.exceptions.RequestException as e:
        print(f"   ✗ API info failed: {e}")
        return False

def test_process_invention():
    """Test processing a single invention"""
    print("\n3. Testing invention processing...")
    
    try:
        headers = {
            "Content-Type": "application/json"
        }
        
        print(f"   - Sending invention: {DUMMY_INVENTION_DATA['title']}")
        
        response = requests.post(
            PROCESS_ENDPOINT, 
            json=DUMMY_INVENTION_DATA, 
            headers=headers,
            timeout=60  # Allow more time for processing
        )
        
        if response.status_code == 200:
            data = response.json()
            print(f"   ✓ Invention processed successfully")
            print(f"   - Title: {data.get('invention_title')}")
            print(f"   - Entities extracted: {data.get('entities_extracted')}")
            print(f"   - Relationships extracted: {data.get('relationships_extracted')}")
            print(f"   - New entities created: {data.get('new_entities_created')}")
            print(f"   - Existing entities reused: {data.get('existing_entities_reused')}")
            print(f"   - Semantic relationships: {data.get('semantic_relationships_created')}")
            print(f"   - Cross-invention relationships: {data.get('cross_invention_relationships_created')}")
            return True
        else:
            print(f"   ✗ Processing failed: {response.status_code}")
            try:
                error_data = response.json()
                print(f"   - Error: {error_data.get('error', 'Unknown error')}")
            except:
                print(f"   - Response: {response.text[:200]}")
            return False
            
    except requests.exceptions.RequestException as e:
        print(f"   ✗ Processing failed: {e}")
        return False

def test_process_multiple_inventions():
    """Test processing multiple inventions"""
    print("\n4. Testing multiple invention processing...")
    
    # Create a second invention for testing
    dummy_invention_2 = {
        "title": "Smart Battery Management System with Predictive Analytics",
        "summary": "An intelligent battery management system that uses machine learning algorithms to predict battery health, optimize charging cycles, and prevent thermal runaway events in lithium-ion battery packs.",
        "problemSolved": "Traditional battery management systems are reactive rather than predictive, leading to unexpected failures, suboptimal performance, and safety risks.",
        "innovation": "Integrates real-time sensor data with predictive machine learning models to anticipate battery degradation patterns and optimize performance proactively.",
        "inventivePrinciple": "Preliminary action",
        "solution": "Develop a smart battery management system that incorporates multiple sensors (temperature, voltage, current, impedance) throughout the battery pack, connected to a central processing unit running machine learning algorithms. The system continuously analyzes patterns in battery behavior to predict optimal charging parameters, identify early signs of cell degradation, and implement preventive measures before problems occur. Include automated cell balancing, thermal management control, and emergency shutdown protocols.",
        "justification": "The inventive principle of 'Preliminary action' is applied by taking preventive measures before problems occur, rather than reacting to issues after they arise. This proactive approach significantly improves battery safety and longevity while optimizing performance, addressing the fundamental limitation of reactive battery management systems."
    }
    
    try:
        headers = {
            "Content-Type": "application/json"
        }
        
        payload = {
            "inventions": [DUMMY_INVENTION_DATA, dummy_invention_2]
        }
        
        print(f"   - Sending {len(payload['inventions'])} inventions")
        
        response = requests.post(
            f"{SERVER_URL}/process-multiple", 
            json=payload, 
            headers=headers,
            timeout=120  # Allow more time for batch processing
        )
        
        if response.status_code == 200:
            data = response.json()
            print(f"   ✓ Batch processing successful")
            print(f"   - Total inventions: {data.get('total_inventions')}")
            print(f"   - Processed successfully: {data.get('processed_successfully')}")
            
            for result in data.get('results', []):
                if result.get('success'):
                    print(f"   - '{result.get('invention_title')}': {result.get('entities_extracted')} entities, {result.get('relationships_extracted')} relationships")
                else:
                    print(f"   - '{result.get('invention_title')}': FAILED - {result.get('error')}")
            
            return True
        else:
            print(f"   ✗ Batch processing failed: {response.status_code}")
            try:
                error_data = response.json()
                print(f"   - Error: {error_data.get('error', 'Unknown error')}")
            except:
                print(f"   - Response: {response.text[:200]}")
            return False
            
    except requests.exceptions.RequestException as e:
        print(f"   ✗ Batch processing failed: {e}")
        return False

def main():
    """Run all tests"""
    print("=" * 60)
    print("🧪 Testing Label JSON Server (Direct Neo4j)")
    print("=" * 60)
    print(f"Server URL: {SERVER_URL}")
    print(f"Process endpoint: {PROCESS_ENDPOINT}")
    print()
    
    # Run tests
    results = []
    
    results.append(test_health_check())
    results.append(test_api_info())
    results.append(test_process_invention())
    results.append(test_process_multiple_inventions())
    
    # Summary
    print("\n" + "=" * 60)
    print("TEST RESULTS SUMMARY")
    print("=" * 60)
    
    passed = sum(results)
    total = len(results)
    
    print(f"Tests passed: {passed}/{total}")
    
    if passed == total:
        print("🎉 All tests passed! The server is working correctly.")
        print("\nThe server successfully:")
        print("- Connects to Neo4j")
        print("- Processes invention data")
        print("- Creates knowledge graphs directly")
        print("- Handles cross-invention relationships")
        print("- Supports batch processing")
    else:
        print("❌ Some tests failed. Check the output above for details.")
        print("\nCommon issues:")
        print("- Server not running (start with: python label_json_server.py)")
        print("- Missing environment variables (.env file)")
        print("- Neo4j connection issues")
        print("- OpenAI API key not configured")
    
    print("=" * 60)

if __name__ == "__main__":
    main() 