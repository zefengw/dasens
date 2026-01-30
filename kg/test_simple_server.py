#!/usr/bin/env python3
"""
Test script for the simplified Flask server
"""

import requests
import json
import os

# Server configuration
SERVER_URL = "http://localhost:5000"

# Sample invention data
SAMPLE_INVENTION = {
    "title": "Self-Adjusting Solar Tracking Mount",
    "summary": "A solar panel mounting system that autonomously adjusts its orientation to maximize energy capture throughout the day, using a network of light sensors and actuators.",
    "problemSolved": "Conventional solar trackers require manual recalibration and perform poorly under partial shading or variable light conditions.",
    "innovation": "Combines distributed light-intensity sensing with a machine-learning controller to predict optimal panel angles in real time.",
    "inventivePrinciple": "Continuity of useful action",
    "solution": "Design a self-adjusting solar tracking system using a distributed network of light sensors that continuously monitor light intensity and a machine learning controller that processes this data to predict and adjust the optimal angle of solar panels in real-time.",
    "justification": "The inventive principle of 'Continuity of useful action' is optimal in this context as it addresses the challenge of downtime and manual recalibration that conventional solar trackers face."
}

def test_health():
    """Test health endpoint"""
    print("Testing health endpoint...")
    try:
        response = requests.get(f"{SERVER_URL}/health")
        if response.status_code == 200:
            data = response.json()
            print(f"✓ Health check passed: {data['status']}")
        else:
            print(f"✗ Health check failed: {response.status_code}")
            return False
    except requests.exceptions.ConnectionError:
        print("✗ Could not connect to server. Is it running?")
        return False
    return True

def test_process_invention():
    """Test the main processing endpoint"""
    print("\nTesting invention processing...")
    
    # Use API key from environment or provide test key
    api_key = os.getenv('OPENAI_API_KEY')
    if not api_key:
        api_key = input("Enter your OpenAI API key: ").strip()
        if not api_key:
            print("No API key provided, skipping test")
            return
    
    # Test data can be sent directly or nested
    test_data = SAMPLE_INVENTION.copy()
    test_data["openai_api_key"] = api_key
    
    try:
        response = requests.post(
            f"{SERVER_URL}/process",
            json=test_data,
            headers={"Content-Type": "application/json"}
        )
        
        if response.status_code == 200:
            data = response.json()
            print("✓ Invention processed successfully")
            print(f"  Title: {data['invention_title']}")
            print(f"  Entities: {data['entities_extracted']}")
            print(f"  Relationships: {data['relationships_extracted']}")
            print(f"  Total queries: {data['total_queries']}")
            
            # Show some example queries
            print("\n  Sample queries:")
            for i, query in enumerate(data['queries'][:5]):
                print(f"    {i+1}. {query['type']}: {query['description']}")
            
            # Save all queries to file
            with open('generated_queries.cypher', 'w') as f:
                f.write(f"-- Neo4j Queries for: {data['invention_title']}\n")
                f.write(f"-- Entities: {data['entities_extracted']}, Relationships: {data['relationships_extracted']}\n\n")
                
                for i, query in enumerate(data['queries']):
                    f.write(f"-- {i+1}. {query['description']}\n")
                    f.write(f"{query['query']};\n")
                    if query['params']:
                        f.write(f"-- Parameters: {json.dumps(query['params'], indent=2)}\n")
                    f.write("\n")
            
            print("✓ Queries saved to generated_queries.cypher")
            
        else:
            print(f"✗ Processing failed: {response.status_code}")
            try:
                error_data = response.json()
                print(f"  Error: {error_data.get('error', 'Unknown error')}")
            except:
                print(f"  Response: {response.text}")
    
    except Exception as e:
        print(f"✗ Test error: {e}")

def main():
    print("Simplified Flask Server Test")
    print("=" * 40)
    
    if not test_health():
        print("\nServer is not running. Start it with:")
        print("python flask_server_simple.py")
        return
    
    test_process_invention()
    
    print("\n" + "=" * 40)
    print("Test complete!")
    print("\nFor n8n integration:")
    print("1. Send POST requests to /process endpoint")
    print("2. Include invention data and optionally openai_api_key")
    print("3. Use returned queries in Neo4j nodes")

if __name__ == "__main__":
    main() 