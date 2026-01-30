import os
import numpy as np
from pinecone import Pinecone
from dotenv import load_dotenv
import torch
import open_clip
from PIL import Image
import glob
import random

# Load environment variables
load_dotenv()

# Initialize Pinecone
pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
index_name = "demo-rag"  # Using the demo-rag index for USPTO data
index = pc.Index(index_name)

# Initialize CLIP model
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"🚀 Using device: {device}")

model, _, preprocess = open_clip.create_model_and_transforms(
    model_name="ViT-B-32",
    pretrained="openai",
    device=device
)
model = model.eval()

def encode_text(text: str) -> np.ndarray:
    """Encode text using CLIP"""
    text_tokens = open_clip.tokenize([text]).to(device)
    with torch.no_grad():
        text_features = model.encode_text(text_tokens)
        text_features /= text_features.norm(dim=-1, keepdim=True)
    return text_features.cpu().numpy().flatten()

def search_uspto_patents(query_text: str, top_k: int = 10):
    """Search USPTO patent data using text query"""
    print(f"\n{'='*60}")
    print(f"🔍 USPTO PATENT SEARCH: '{query_text}'")
    print(f"{'='*60}")
    print("📚 Searching through 2025 USPTO granted patent data")
    print("📏 Similarity scores: CLIP cosine similarity (-1 to +1, higher = more similar)")
    
    # Encode the query text
    query_vector = encode_text(query_text)
    
    # Search in Pinecone
    results = index.query(
        vector=query_vector.tolist(),
        top_k=top_k,
        include_metadata=True,
        filter={"type": "patent_text"}  # Only search patent text data
    )
    
    if not results.matches:
        print("❌ No USPTO patent results found!")
        return
    
    # Filter only USPTO patent results
    patent_results = [m for m in results.matches if m.metadata.get('type') == 'patent_text']
    
    print(f"\n📊 SEARCH RESULTS:")
    print(f"   📚 USPTO patents found: {len(patent_results)}")
    print(f"   🔗 Total results returned: {len(results.matches)}")
    print(f"   📊 Total records in index: {index.describe_index_stats().total_vector_count}")
    
    # Score analysis
    if patent_results:
        scores = [m.score for m in patent_results]
        print(f"   📈 Score range: {min(scores):.4f} to {max(scores):.4f}")
    
    print(f"\n📝 TOP {min(len(patent_results), top_k)} USPTO PATENT RESULTS:")
    print("-" * 70)
    
    for i, match in enumerate(patent_results[:top_k], 1):
        metadata = match.metadata
        print(f"{i}. Patent ID: {metadata.get('patent_id', 'unknown')}")
        print(f"   📏 Similarity Score: {match.score:.4f}")
        print(f"   📊 Content Length: {metadata.get('total_length', 'unknown')} characters")
        
        # Show what sections are available
        sections = []
        if metadata.get('has_brief_summary'):
            sections.append("Brief Summary")
        if metadata.get('has_detailed_desc'):
            sections.append("Detailed Description")
        if metadata.get('has_claims'):
            sections.append("Claims")
        if metadata.get('has_drawing_desc'):
            sections.append("Drawing Descriptions")
        
        print(f"   📄 Available Sections: {', '.join(sections) if sections else 'None'}")
        
        # Show claims content (only text we have in metadata now)
        claims_text = metadata.get('claims_text', '')
        if claims_text:
            # Clean up the claims display
            preview = claims_text.replace('\n\n', ' | ').replace('\n', ' ')[:300]
            print(f"   📋 Claims Preview: {preview}...")
            print(f"   📊 Claims Count: {metadata.get('claims_count', 'unknown')}")
            print(f"   📏 Claims Length: {metadata.get('claims_length', 'unknown')} characters")
        else:
            print(f"   📋 No claims text available")
        
        print(f"   🔗 Vector ID: {match.id}")
        print()

def search_by_patent_category(category_terms: list, top_k: int = 5):
    """Search for patents by category using multiple related terms"""
    print(f"\n{'='*60}")
    print(f"🔍 CATEGORY SEARCH: {', '.join(category_terms)}")
    print(f"{'='*60}")
    
    for term in category_terms:
        print(f"\n🔸 Searching for: '{term}'")
        search_uspto_patents(term, top_k=top_k)
        print("-" * 40)

def analyze_patent_coverage():
    """Analyze what types of patents are available in the index"""
    print(f"\n{'='*60}")
    print(f"📊 USPTO PATENT DATA ANALYSIS")
    print(f"{'='*60}")
    
    # Get index statistics
    stats = index.describe_index_stats()
    print(f"Index Name: {index_name}")
    print(f"Total Vectors: {stats.total_vector_count}")
    print(f"Dimension: {stats.dimension}")
    print(f"Source: USPTO Bulk Patent Data 2025")
    
    # Sample a few patents to show variety
    sample_results = index.query(
        vector=[0.0] * 512,  # Zero vector for random sampling
        top_k=5,
        include_metadata=True,
        filter={"type": "patent_text"}
    )
    
    print(f"\n📚 SAMPLE PATENTS IN INDEX:")
    print("-" * 50)
    
    for i, match in enumerate(sample_results.matches, 1):
        metadata = match.metadata
        print(f"{i}. Patent {metadata.get('patent_id', 'unknown')}")
        claims_text = metadata.get('claims_text', 'N/A')[:150]
        if claims_text != 'N/A' and claims_text:
            preview = claims_text.replace('\n', ' ')
            print(f"   📋 Claims: {preview}...")
            print(f"   📊 Total Claims: {metadata.get('claims_count', 'unknown')}")
        else:
            print(f"   📋 No claims available")
        print()

def search_patent_claims_only(query_text: str, top_k: int = 10):
    """Search specifically within individual patent claims"""
    print(f"\n{'='*60}")
    print(f"🔍 PATENT CLAIMS SEARCH: '{query_text}'")
    print(f"{'='*60}")
    print("📋 Searching ONLY within individual patent claims")
    print("📏 Similarity scores: CLIP cosine similarity (-1 to +1, higher = more similar)")
    
    # Encode the query text
    query_vector = encode_text(query_text)
    
    # Search specifically for patent claims
    results = index.query(
        vector=query_vector.tolist(),
        top_k=top_k,
        include_metadata=True,
        filter={"type": "patent_claim"}  # Only search individual claims
    )
    
    if not results.matches:
        print("❌ No patent claims found!")
        print("💡 Make sure you've run the individual claims embedding process")
        return
    
    print(f"\n📊 CLAIMS SEARCH RESULTS:")
    print(f"   📋 Individual claims found: {len(results.matches)}")
    print(f"   🔗 Total results returned: {len(results.matches)}")
    
    # Score analysis
    if results.matches:
        scores = [m.score for m in results.matches]
        print(f"   📈 Score range: {min(scores):.4f} to {max(scores):.4f}")
    
    print(f"\n📝 TOP {min(len(results.matches), top_k)} RELEVANT CLAIMS:")
    print("-" * 70)
    
    for i, match in enumerate(results.matches[:top_k], 1):
        metadata = match.metadata
        print(f"{i}. Patent {metadata.get('patent_id', 'unknown')} - Claim {metadata.get('claim_number', 'unknown')}")
        print(f"   📏 Similarity Score: {match.score:.4f}")
        print(f"   📊 Claim Length: {metadata.get('claim_length', 'unknown')} characters")
        print(f"   📄 Parent Patent has: {metadata.get('parent_total_claims', 'unknown')} total claims")
        
        # Show the actual claim text
        claim_text = metadata.get('claim_text', 'N/A')
        if claim_text and claim_text != 'N/A':
            # Clean up the claim display
            if len(claim_text) > 300:
                preview = claim_text[:300] + "..."
            else:
                preview = claim_text
            print(f"   📋 Claim Text: {preview}")
        
        print(f"   🔗 Vector ID: {match.id}")
        print()

def run_uspto_patent_tests():
    """Run comprehensive tests on USPTO patent data"""
    print(f"\n🧪 COMPREHENSIVE USPTO PATENT SEARCH TESTING")
    print(f"📚 Testing search capabilities on 2025 USPTO granted patent data")
    
    # Display index analysis first
    analyze_patent_coverage()
    
    # Test various patent-related search queries
    test_categories = {
        "Artificial Intelligence & Machine Learning": [
            "artificial intelligence machine learning",
            "neural network deep learning",
            "computer vision image recognition",
            "natural language processing",
            "AI model training algorithm"
        ],
        "Engineering & Manufacturing": [
            "manufacturing process system",
            "mechanical engineering device", 
            "industrial automation control",
            "3D printing additive manufacturing",
            "robotics automation system"
        ],
        "Medical & Biotechnology": [
            "medical device pharmaceutical",
            "biotechnology genetic engineering",
            "diagnostic medical imaging",
            "therapeutic treatment method",
            "biomedical sensor device"
        ],
        "Energy & Environment": [
            "renewable energy solar wind",
            "battery energy storage system",
            "environmental monitoring sensor",
            "sustainable technology method",
            "clean energy generation"
        ],
        "Communications & Computing": [
            "wireless communication network",
            "computer software application",
            "data processing system",
            "telecommunications protocol",
            "electronic circuit design"
        ]
    }
    
    print(f"\n🔍 TESTING {len(test_categories)} PATENT CATEGORIES")
    print("=" * 70)
    
    for category, terms in test_categories.items():
        print(f"\n📂 CATEGORY: {category}")
        print("=" * 50)
        
        # Test 2-3 representative terms from each category
        for term in terms[:3]:
            search_uspto_patents(term, top_k=3)
            print("🔹" * 50)
    
    # Test some specific technical terms
    print(f"\n🔬 SPECIFIC TECHNICAL TERM TESTS")
    print("=" * 70)
    
    specific_terms = [
        "hydrocarbon leak detection",
        "quantum computing qubit",
        "autonomous vehicle navigation",
        "blockchain cryptocurrency",
        "augmented reality AR",
        "Internet of Things IoT sensor"
    ]
    
    for term in specific_terms:
        search_uspto_patents(term, top_k=2)
        print("🔹" * 50)
    
    # Test individual claims search if available
    print(f"\n🔍 TESTING INDIVIDUAL CLAIMS SEARCH")
    print("=" * 70)
    
    claims_queries = [
        "method for machine learning",
        "system comprising neural network",
        "apparatus for processing data",
        "device for wireless communication"
    ]
    
    for query in claims_queries:
        search_patent_claims_only(query, top_k=3)
        print("🔹" * 50)
    
    print(f"\n✅ COMPREHENSIVE USPTO PATENT TESTING COMPLETE!")
    print(f"🎉 Successfully demonstrated patent search capabilities:")
    print(f"   • Text-based semantic search across patent content")
    print(f"   • Category-based patent discovery")
    print(f"   • Technical term matching and retrieval")
    print(f"   • Similarity score analysis and ranking")
    print(f"   • Multi-field patent content search (claims, descriptions, summaries)")
    print(f"   • Individual patent claims semantic search")
    print(f"{'='*70}")

if __name__ == "__main__":
    run_uspto_patent_tests() 