#!/usr/bin/env python3
"""
Test script for the Invention Knowledge Graph Builder
Demonstrates how to process invention data in the new JSON format
"""

import json
import os
from dotenv import load_dotenv
from label_json import InventionKnowledgeGraphBuilder, process_single_invention_document

# Load environment variables
load_dotenv()

# Example invention data in your specified format
SAMPLE_INVENTION = {
    "title": "Self-Adjusting Solar Tracking Mount",
    "summary": "A solar panel mounting system that autonomously adjusts its orientation to maximize energy capture throughout the day, using a network of light sensors and actuators. It requires no manual calibration and adapts to changing weather patterns.",
    "problemSolved": "Conventional solar trackers require manual recalibration and perform poorly under partial shading or variable light conditions.",
    "innovation": "Combines distributed light-intensity sensing with a machine-learning controller to predict optimal panel angles in real time.",
    "inventivePrinciple": "Continuity of useful action",
    "solution": "Design a self-adjusting solar tracking system using a distributed network of light sensors that continuously monitor light intensity and a machine learning controller that processes this data to predict and adjust the optimal angle of solar panels in real-time. This system ensures continuous operation and optimization without the need for manual recalibration. Additionally, incorporate an energy buffer system that stores excess energy during periods of high sunlight to be released during lower sunlight availability, maintaining consistent energy generation.",
    "justification": "The inventive principle of 'Continuity of useful action' is optimal in this context as it addresses the challenge of downtime and manual recalibration that conventional solar trackers face, merging continuous light detection with self-adjusting capabilities. The utilization of machine learning allows the system to adapt dynamically, improving speed (parameter improved) while also reducing the risk of energy loss (parameter worsened). This integration not only enhances the efficiency of solar energy capture but also makes the solution future-proof and adaptable to changing environmental conditions."
}

def test_single_invention():
    """Test processing a single invention"""
    print("Testing single invention processing...")
    
    # Check environment variables
    required_vars = ["NEO4J_URI", "NEO4J_USERNAME", "NEO4J_PASSWORD", "OPENAI_API_KEY"]
    missing_vars = [var for var in required_vars if not os.getenv(var)]
    if missing_vars:
        print(f"Error: Missing environment variables: {', '.join(missing_vars)}")
        print("Please set these in your .env file")
        return
    
    try:
        # Initialize knowledge graph builder
        kg_builder = InventionKnowledgeGraphBuilder(
            os.getenv("NEO4J_URI"),
            os.getenv("NEO4J_USERNAME"),
            os.getenv("NEO4J_PASSWORD")
        )
        
        # Process the invention
        result = process_single_invention_document(SAMPLE_INVENTION, kg_builder)
        
        kg_builder.close()
        
        print(f"\nSuccess! Processed invention with:")
        print(f"- {len(result['entities'])} entities")
        print(f"- {len(result['relationships'])} relationships")
        
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()

def test_multiple_inventions():
    """Test processing multiple inventions from an array"""
    print("Testing multiple invention processing...")
    
    # Example array of inventions (your format)
    inventions_array = [
        {
            "title": "Self-Adjusting Solar Tracking Mount",
            "summary": "A solar panel mounting system that autonomously adjusts its orientation to maximize energy capture throughout the day, using a network of light sensors and actuators. It requires no manual calibration and adapts to changing weather patterns.",
            "problemSolved": "Conventional solar trackers require manual recalibration and perform poorly under partial shading or variable light conditions.",
            "innovation": "Combines distributed light-intensity sensing with a machine-learning controller to predict optimal panel angles in real time.",
            "inventivePrinciple": "Continuity of useful action",
            "solution": "Design a self-adjusting solar tracking system using a distributed network of light sensors that continuously monitor light intensity and a machine learning controller that processes this data to predict and adjust the optimal angle of solar panels in real-time. This system ensures continuous operation and optimization without the need for manual recalibration. Additionally, incorporate an energy buffer system that stores excess energy during periods of high sunlight to be released during lower sunlight availability, maintaining consistent energy generation.",
            "justification": "The inventive principle of 'Continuity of useful action' is optimal in this context as it addresses the challenge of downtime and manual recalibration that conventional solar trackers face, merging continuous light detection with self-adjusting capabilities. The utilization of machine learning allows the system to adapt dynamically, improving speed (parameter improved) while also reducing the risk of energy loss (parameter worsened). This integration not only enhances the efficiency of solar energy capture but also makes the solution future-proof and adaptable to changing environmental conditions."
        },
        {
            "title": "Adaptive Wind Turbine Blade System",
            "summary": "A wind turbine with adaptive blade angles that automatically adjust based on wind speed, direction, and turbulence patterns to maximize energy generation while minimizing structural stress.",
            "problemSolved": "Fixed-angle wind turbine blades operate inefficiently across varying wind conditions and suffer from excessive wear in turbulent conditions.",
            "innovation": "Real-time aerodynamic optimization using distributed pressure sensors and servo-controlled blade pitch adjustment with predictive wind modeling.",
            "inventivePrinciple": "Dynamics",
            "solution": "Implement a distributed sensor network along each turbine blade to monitor pressure differentials, wind speed, and direction. Connect these sensors to a central control system that uses machine learning algorithms to predict optimal blade angles for current and anticipated wind conditions. Include servo motors at the blade roots for real-time pitch adjustment, and implement stress monitoring to prevent structural damage during extreme weather events.",
            "justification": "The inventive principle of 'Dynamics' applies by making the turbine system adaptable and responsive to changing environmental conditions, optimizing performance across a wide range of operating scenarios while protecting the equipment from damage."
        }
    ]
    
    # Check environment variables
    required_vars = ["NEO4J_URI", "NEO4J_USERNAME", "NEO4J_PASSWORD", "OPENAI_API_KEY"]
    missing_vars = [var for var in required_vars if not os.getenv(var)]
    if missing_vars:
        print(f"Error: Missing environment variables: {', '.join(missing_vars)}")
        print("Please set these in your .env file")
        return
    
    try:
        # Initialize knowledge graph builder
        kg_builder = InventionKnowledgeGraphBuilder(
            os.getenv("NEO4J_URI"),
            os.getenv("NEO4J_USERNAME"),
            os.getenv("NEO4J_PASSWORD")
        )
        
        all_results = []
        
        # Process each invention
        for i, invention_data in enumerate(inventions_array):
            print(f"\n{'='*60}")
            print(f"Processing invention {i+1}/{len(inventions_array)}: {invention_data['title']}")
            print(f"{'='*60}")
            
            try:
                result = process_single_invention_document(invention_data, kg_builder)
                all_results.append({
                    'title': invention_data['title'],
                    'entities': len(result['entities']),
                    'relationships': len(result['relationships'])
                })
            except Exception as e:
                print(f"Error processing {invention_data['title']}: {e}")
                continue
        
        kg_builder.close()
        
        # Summary
        print(f"\n{'='*60}")
        print("PROCESSING COMPLETE")
        print(f"{'='*60}")
        print(f"Successfully processed {len(all_results)} inventions:")
        
        total_entities = 0
        total_relationships = 0
        
        for result in all_results:
            print(f"• {result['title']}: {result['entities']} entities, {result['relationships']} relationships")
            total_entities += result['entities']
            total_relationships += result['relationships']
        
        print(f"\nTotal: {total_entities} entities, {total_relationships} relationships")
        print("Cross-invention relationships have been automatically detected and created.")
        
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()

def load_from_json_file(file_path):
    """Load invention data from a JSON file"""
    print(f"Loading inventions from {file_path}...")
    
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        # Handle both single invention and array of inventions
        if isinstance(data, list):
            inventions = data
        else:
            inventions = [data]
        
        print(f"Loaded {len(inventions)} invention(s)")
        
        # Check environment variables
        required_vars = ["NEO4J_URI", "NEO4J_USERNAME", "NEO4J_PASSWORD", "OPENAI_API_KEY"]
        missing_vars = [var for var in required_vars if not os.getenv(var)]
        if missing_vars:
            print(f"Error: Missing environment variables: {', '.join(missing_vars)}")
            print("Please set these in your .env file")
            return
        
        # Initialize knowledge graph builder
        kg_builder = InventionKnowledgeGraphBuilder(
            os.getenv("NEO4J_URI"),
            os.getenv("NEO4J_USERNAME"),
            os.getenv("NEO4J_PASSWORD")
        )
        
        all_results = []
        
        # Process each invention
        for i, invention_data in enumerate(inventions):
            print(f"\n{'='*60}")
            print(f"Processing invention {i+1}/{len(inventions)}: {invention_data.get('title', 'Unknown')}")
            print(f"{'='*60}")
            
            try:
                result = process_single_invention_document(invention_data, kg_builder)
                all_results.append({
                    'title': invention_data.get('title', 'Unknown'),
                    'entities': len(result['entities']),
                    'relationships': len(result['relationships'])
                })
            except Exception as e:
                print(f"Error processing {invention_data.get('title', 'Unknown')}: {e}")
                continue
        
        kg_builder.close()
        
        # Summary
        print(f"\n{'='*60}")
        print("FILE PROCESSING COMPLETE")
        print(f"{'='*60}")
        print(f"Successfully processed {len(all_results)} inventions:")
        
        total_entities = 0
        total_relationships = 0
        
        for result in all_results:
            print(f"• {result['title']}: {result['entities']} entities, {result['relationships']} relationships")
            total_entities += result['entities']
            total_relationships += result['relationships']
        
        print(f"\nTotal: {total_entities} entities, {total_relationships} relationships")
        
    except FileNotFoundError:
        print(f"Error: File {file_path} not found")
    except json.JSONDecodeError as e:
        print(f"Error: Invalid JSON in file {file_path}: {e}")
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    print("Invention Knowledge Graph Builder Test")
    print("="*50)
    
    print("\n1. Testing single invention processing...")
    test_single_invention()
    
    print("\n\n2. Testing multiple inventions processing...")
    test_multiple_inventions()
    
    # Uncomment the line below to test loading from a JSON file
    # load_from_json_file("inventions.json") 