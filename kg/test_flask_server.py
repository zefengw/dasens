#!/usr/bin/env python3
"""
Test script for the Flask Invention Knowledge Graph Builder Server
Demonstrates how to send requests and receive Neo4j queries
"""

import requests
import json
from datetime import datetime

# Server configuration
SERVER_URL = "http://localhost:5000"

# Sample invention data
SAMPLE_INVENTION = {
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
    print("Testing health check endpoint...")
    try:
        response = requests.get(f"{SERVER_URL}/health")
        if response.status_code == 200:
            data = response.json()
            print(f"✓ Health check passed: {data['status']}")
            print(f"  Service: {data['service']}")
            print(f"  Timestamp: {data['timestamp']}")
        else:
            print(f"✗ Health check failed: {response.status_code}")
    except requests.exceptions.ConnectionError:
        print("✗ Could not connect to server. Is it running?")
        return False
    except Exception as e:
        print(f"✗ Health check error: {e}")
        return False
    return True

def test_get_schema():
    """Test the schema endpoint"""
    print("\nTesting schema endpoint...")
    try:
        response = requests.get(f"{SERVER_URL}/get-schema")
        if response.status_code == 200:
            data = response.json()
            print("✓ Schema retrieved successfully")
            print("  Required fields:", list(data['invention_schema'].keys()))
            return data
        else:
            print(f"✗ Schema request failed: {response.status_code}")
    except Exception as e:
        print(f"✗ Schema request error: {e}")
    return None

def test_process_single_invention(api_key):
    """Test processing a single invention"""
    print("\nTesting single invention processing...")
    
    request_data = {
        "invention": SAMPLE_INVENTION,
        "openai_api_key": api_key
    }
    
    try:
        response = requests.post(
            f"{SERVER_URL}/process-invention",
            json=request_data,
            headers={"Content-Type": "application/json"}
        )
        
        if response.status_code == 200:
            data = response.json()
            print("✓ Single invention processed successfully")
            print(f"  Invention: {data['invention_title']}")
            print(f"  Entities extracted: {data['entities_extracted']}")
            print(f"  Relationships extracted: {data['relationships_extracted']}")
            print(f"  Total queries generated: {len(data['queries'])}")
            print(f"  Constraint queries: {len(data['constraint_queries'])}")
            print(f"  Cross-invention queries: {len(data['cross_invention_queries'])}")
            
            # Show first few queries as examples
            print("\n  Sample queries:")
            for i, query in enumerate(data['queries'][:3]):
                print(f"    {i+1}. {query['type']}: {query['description']}")
                print(f"       Query: {query['query'][:100]}...")
            
            return data
        else:
            error_data = response.json()
            print(f"✗ Single invention processing failed: {response.status_code}")
            print(f"  Error: {error_data.get('error', 'Unknown error')}")
    except Exception as e:
        print(f"✗ Single invention processing error: {e}")
    return None

def test_process_multiple_inventions(api_key):
    """Test processing multiple inventions"""
    print("\nTesting multiple inventions processing...")
    
    # Create a second invention for testing
    invention2 = {
        "title": "Smart Battery Management System",
        "summary": "An intelligent battery management system that uses machine learning algorithms to predict battery health and optimize charging cycles.",
        "problemSolved": "Traditional battery management systems are reactive rather than predictive, leading to unexpected failures and suboptimal performance.",
        "innovation": "Integrates real-time sensor data with predictive machine learning models to anticipate battery degradation patterns.",
        "inventivePrinciple": "Preliminary action",
        "solution": "Develop a smart battery management system that incorporates multiple sensors throughout the battery pack, connected to a central processing unit running machine learning algorithms.",
        "justification": "The inventive principle of 'Preliminary action' is applied by taking preventive measures before problems occur, rather than reacting to issues after they arise."
    }
    
    request_data = {
        "inventions": [SAMPLE_INVENTION, invention2],
        "openai_api_key": api_key
    }
    
    try:
        response = requests.post(
            f"{SERVER_URL}/process-inventions",
            json=request_data,
            headers={"Content-Type": "application/json"}
        )
        
        if response.status_code == 200:
            data = response.json()
            print("✓ Multiple inventions processed successfully")
            print(f"  Total inventions: {data['total_inventions']}")
            print(f"  Processed successfully: {data['processed_successfully']}")
            
            for result in data['results']:
                if result['success']:
                    print(f"  ✓ {result['invention_title']}: {result['entities_extracted']} entities, {result['relationships_extracted']} relationships")
                else:
                    print(f"  ✗ {result['invention_title']}: {result['error']}")
            
            return data
        else:
            error_data = response.json()
            print(f"✗ Multiple inventions processing failed: {response.status_code}")
            print(f"  Error: {error_data.get('error', 'Unknown error')}")
    except Exception as e:
        print(f"✗ Multiple inventions processing error: {e}")
    return None

def save_queries_to_file(result_data, filename):
    """Save the generated queries to a file for manual execution"""
    if not result_data:
        return
    
    with open(filename, 'w') as f:
        f.write(f"// Neo4j Queries for: {result_data['invention_title']}\n")
        f.write(f"// Generated: {datetime.now().isoformat()}\n")
        f.write(f"// Entities: {result_data['entities_extracted']}, Relationships: {result_data['relationships_extracted']}\n\n")
        
        # Write constraint queries
        f.write("// CONSTRAINT QUERIES\n")
        for query in result_data['constraint_queries']:
            f.write(f"{query}\n")
        f.write("\n")
        
        # Write main queries
        f.write("// MAIN QUERIES\n")
        for i, query_obj in enumerate(result_data['queries']):
            f.write(f"// {i+1}. {query_obj['description']}\n")
            f.write(f"{query_obj['query']}\n")
            f.write(f"// Parameters: {json.dumps(query_obj['params'], indent=2)}\n\n")
        
        # Write cross-invention queries if any
        if result_data['cross_invention_queries']:
            f.write("// CROSS-INVENTION QUERIES\n")
            for i, query_obj in enumerate(result_data['cross_invention_queries']):
                f.write(f"// {i+1}. {query_obj['description']}\n")
                f.write(f"{query_obj['query']}\n")
                f.write(f"// Parameters: {json.dumps(query_obj['params'], indent=2)}\n\n")
    
    print(f"✓ Queries saved to {filename}")

def main():
    """Main test function"""
    print("Flask Invention Knowledge Graph Builder Server Test")
    print("=" * 60)
    
    # Test health check first
    if not test_health_check():
        print("\nServer is not running or not accessible.")
        print("Please start the server with: python flask_invention_server.py")
        return
    
    # Test schema endpoint
    schema = test_get_schema()
    
    # Get OpenAI API key
    api_key = input("\nEnter your OpenAI API key (or press Enter to skip processing tests): ").strip()
    
    if not api_key:
        print("Skipping processing tests (no API key provided)")
        return
    
    # Test single invention processing
    single_result = test_process_single_invention(api_key)
    if single_result:
        save_queries_to_file(single_result, "single_invention_queries.cypher")
    
    # Test multiple inventions processing
    multiple_result = test_process_multiple_inventions(api_key)
    
    print("\n" + "=" * 60)
    print("Testing complete!")
    print("\nTo use this in n8n:")
    print("1. Set up HTTP Request nodes to call the Flask server")
    print("2. Use the returned queries in Neo4j nodes")
    print("3. Pass the OpenAI API key securely in your requests")
    print("4. Use the /process-invention endpoint for single inventions")
    print("5. Use the /process-inventions endpoint for multiple inventions")

if __name__ == "__main__":
    main() 