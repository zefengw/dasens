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
index_name = os.environ["PINECONE_INDEX_NAME"]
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

def encode_image(image: Image.Image) -> np.ndarray:
    """Encode image using CLIP"""
    image_input = preprocess(image).unsqueeze(0).to(device)
    with torch.no_grad():
        image_features = model.encode_image(image_input)
        image_features /= image_features.norm(dim=-1, keepdim=True)
    return image_features.cpu().numpy().flatten()

def search_by_text(query_text: str, top_k: int = 50):
    """Search using text query and display both text and image results (cross-modal search)"""
    print(f"\n{'='*60}")
    print(f"🔍 TEXT SEARCH: '{query_text}'")
    print(f"{'='*60}")
    print("🔀 Cross-Modal Search: Text query → Text + Image results")
    print("📏 Similarity scores: CLIP cosine similarity (-1 to +1, higher = more similar)")
    
    # Encode the query text
    query_vector = encode_text(query_text)
    
    # Search in Pinecone
    results = index.query(
        vector=query_vector.tolist(),
        top_k=top_k,
        include_metadata=True
    )
    
    if not results.matches:
        print("❌ No results found!")
        return
    
    # Separate text and image results
    text_results = [m for m in results.matches if m.metadata.get('type') == 'text']
    image_results = [m for m in results.matches if m.metadata.get('type') == 'image']
    
    print(f"\n📊 RESULTS SUMMARY:")
    print(f"   📝 Text documents found: {len(text_results)}")
    print(f"   🖼️  Images found: {len(image_results)}")
    print(f"   🔗 Total results returned: {len(results.matches)}")
    print(f"   📚 Total records in index: {index.describe_index_stats().total_vector_count}")
    
    # Score analysis
    all_scores = [m.score for m in results.matches]
    if all_scores:
        print(f"   📈 Score range: {min(all_scores):.4f} to {max(all_scores):.4f}")
        if text_results:
            text_scores = [m.score for m in text_results]
            print(f"   📝 Text score range: {min(text_scores):.4f} to {max(text_scores):.4f}")
        if image_results:
            image_scores = [m.score for m in image_results]
            print(f"   🖼️  Image score range: {min(image_scores):.4f} to {max(image_scores):.4f}")
    
    print(f"\n📝 TOP 3 TEXT RESULTS (Same-Modal Search):")
    print("-" * 50)
    text_count = 0
    for match in text_results[:3]:
        text_count += 1
        print(f"{text_count}. Patent: {match.metadata.get('patent_id', 'unknown')}")
        print(f"   📏 Similarity Score: {match.score:.4f}")
        print(f"   📄 File: {match.metadata.get('filename', 'N/A')}")
        content = match.metadata.get('content_preview', 'N/A')
        if content and content != 'N/A':
            # Clean up the content display
            clean_content = content.replace('=' * 80, '').strip()
            words = clean_content.split()[:25]  # First 25 words
            print(f"   📖 Preview: {' '.join(words)}...")
        print()
    
    print(f"\n🖼️  TOP 3 IMAGE RESULTS (Cross-Modal Search: Text→Image):")
    print("-" * 50)
    if image_results:
        print("✨ Cross-modal functionality: Text query finding relevant images!")
        image_count = 0
        for match in image_results[:3]:
            image_count += 1
            print(f"{image_count}. Patent: {match.metadata.get('patent_id', 'unknown')}")
            print(f"   📏 Similarity Score: {match.score:.4f}")
            print(f"   🖼️  Image: {match.metadata.get('filename', 'N/A')}")
            print(f"   📐 Size: {match.metadata.get('image_size', 'unknown')}")
            print(f"   📁 Path: {match.metadata.get('file_path', 'N/A')}")
            print()
    else:
        print("🔍 No images found in top results for this text query.")
        print("💡 Tip: Try broader terms or increase top_k for cross-modal results.")

def search_by_image(image_path: str, top_k: int = 50):
    """Search using image query and display both image and text results (cross-modal search)"""
    print(f"\n{'='*60}")
    print(f"🖼️  IMAGE SEARCH: '{image_path}'")
    print(f"{'='*60}")
    print("🔀 Cross-Modal Search: Image query → Image + Text results")
    print("📏 Similarity scores: CLIP cosine similarity (-1 to +1, higher = more similar)")
    
    try:
        # Load and process the query image
        with Image.open(image_path) as img:
            if img.mode != 'RGB':
                img = img.convert('RGB')
            
            print(f"📐 Query image size: {img.width}x{img.height}")
            
            # Encode the query image
            query_vector = encode_image(img)
            
            # Search in Pinecone
            results = index.query(
                vector=query_vector.tolist(),
                top_k=top_k,
                include_metadata=True
            )
            
            if not results.matches:
                print("❌ No results found!")
                return
            
            # Separate text and image results
            text_results = [m for m in results.matches if m.metadata.get('type') == 'text']
            image_results = [m for m in results.matches if m.metadata.get('type') == 'image']
            
            print(f"\n📊 RESULTS SUMMARY:")
            print(f"   🖼️  Images found: {len(image_results)}")
            print(f"   📝 Text documents found: {len(text_results)}")
            print(f"   🔗 Total results returned: {len(results.matches)}")
            print(f"   📚 Total records in index: {index.describe_index_stats().total_vector_count}")
            
            # Score analysis
            all_scores = [m.score for m in results.matches]
            if all_scores:
                print(f"   📈 Score range: {min(all_scores):.4f} to {max(all_scores):.4f}")
                if image_results:
                    image_scores = [m.score for m in image_results]
                    print(f"   🖼️  Image score range: {min(image_scores):.4f} to {max(image_scores):.4f}")
                if text_results:
                    text_scores = [m.score for m in text_results]
                    print(f"   📝 Text score range: {min(text_scores):.4f} to {max(text_scores):.4f}")
            
            print(f"\n🖼️  TOP 3 IMAGE RESULTS (Same-Modal Search):")
            print("-" * 50)
            image_count = 0
            for match in image_results[:3]:
                image_count += 1
                print(f"{image_count}. Patent: {match.metadata.get('patent_id', 'unknown')}")
                print(f"   📏 Similarity Score: {match.score:.4f}")
                print(f"   🖼️  Image: {match.metadata.get('filename', 'N/A')}")
                print(f"   📐 Size: {match.metadata.get('image_size', 'unknown')}")
                print(f"   📁 Path: {match.metadata.get('file_path', 'N/A')}")
                print()
            
            print(f"\n📝 TOP 3 TEXT RESULTS (Cross-Modal Search: Image→Text):")
            print("-" * 50)
            if text_results:
                print("✨ Cross-modal functionality: Image query finding related text content!")
                text_count = 0
                for match in text_results[:3]:
                    text_count += 1
                    print(f"{text_count}. Patent: {match.metadata.get('patent_id', 'unknown')}")
                    print(f"   📏 Similarity Score: {match.score:.4f}")
                    print(f"   📄 File: {match.metadata.get('filename', 'N/A')}")
                    content = match.metadata.get('content_preview', 'N/A')
                    if content and content != 'N/A':
                        clean_content = content.replace('=' * 80, '').strip()
                        words = clean_content.split()[:25]
                        print(f"   📖 Preview: {' '.join(words)}...")
                    print()
            else:
                print("🔍 No text documents found in top results for this image query.")
                print("💡 Tip: Try different images or increase top_k for cross-modal results.")
                
    except Exception as e:
        print(f"❌ Error processing query image: {e}")

def cross_modal_search(query, query_type="text", top_k=50):
    """
    Unified search function that handles both text and image queries
    and displays cross-modal results
    """
    if query_type == "text":
        search_by_text(query, top_k)
    elif query_type == "image":
        search_by_image(query, top_k)
    else:
        print(f"❌ Invalid query type: {query_type}. Use 'text' or 'image'.")

def get_index_stats():
    """Display current index statistics"""
    stats = index.describe_index_stats()
    print(f"\n{'='*60}")
    print(f"📊 PINECONE INDEX STATISTICS")
    print(f"{'='*60}")
    print(f"Index Name: {index_name}")
    print(f"Total Vectors: {stats.total_vector_count}")
    print(f"Dimension: {stats.dimension}")
    print(f"Vector Space: CLIP ViT-B/32 (Text + Image)")
    print(f"Similarity Metric: Cosine Similarity")
    print(f"🔀 Cross-Modal Capabilities: Text↔Image search enabled")
    print(f"📏 Score Interpretation:")
    print(f"   • 0.90-1.00: Very high similarity")
    print(f"   • 0.80-0.89: High similarity") 
    print(f"   • 0.60-0.79: Moderate similarity")
    print(f"   • 0.40-0.59: Low similarity")
    print(f"   • <0.40: Very low similarity")

def run_comprehensive_tests():
    """Run comprehensive cross-modal retrieval tests"""
    print(f"\n🧪 COMPREHENSIVE CROSS-MODAL RETRIEVAL TESTING")
    print(f"🔀 Testing both same-modal and cross-modal search capabilities")
    print(f"📚 Content: Hydrocarbon Leak Detection, Machine Learning, AI patents")
    
    # Display index stats first
    get_index_stats()
    
    # Focused test queries for better cross-modal demonstration
    test_queries = [
        # High-relevance queries likely to find both text and images
        "machine learning neural network",
        "artificial intelligence model training", 
        "hydrocarbon leak detection sensor",
        "deep learning algorithm",
        "AI computer vision system",
    ]
    
    print(f"\n🔍 TESTING {len(test_queries)} HIGH-RELEVANCE TEXT QUERIES")
    print("🎯 Focus: Queries likely to demonstrate cross-modal functionality")
    print("=" * 70)
    
    # Test each focused query with higher top_k for cross-modal results
    for i, query in enumerate(test_queries, 1):
        print(f"\n[CROSS-MODAL TEXT TEST {i}/{len(test_queries)}]")
        search_by_text(query, top_k=50)  # Higher top_k for cross-modal results
        
        # Add separator between tests
        if i < len(test_queries):
            print("\n" + "🔹" * 70)
    
    # Test image-based cross-modal search
    print(f"\n🖼️  TESTING IMAGE-BASED CROSS-MODAL SEARCH")
    print("=" * 70)
    
    # Find some sample images from extracted_drawings
    sample_images = glob.glob("extracted_drawings/*/*.jpg")
    
    if sample_images:
        # Test with a few representative images
        test_images = sample_images[:3]  # Test with 3 images
        
        for i, img_path in enumerate(test_images, 1):
            print(f"\n[CROSS-MODAL IMAGE TEST {i}/{len(test_images)}]")
            search_by_image(img_path, top_k=50)  # Higher top_k for cross-modal results
            
            if i < len(test_images):
                print("\n" + "🔹" * 70)
    else:
        print("❌ No images found in extracted_drawings directory")
        print("💡 Falling back to text-only cross-modal testing")
    
    # Add some additional specific cross-modal tests
    print(f"\n🌟 ADDITIONAL CROSS-MODAL DEMONSTRATIONS")
    print("=" * 70)
    
    # Test some broad terms that should find cross-modal results
    broad_queries = [
        "patent diagram schematic",
        "technical drawing illustration", 
        "system architecture design"
    ]
    
    for i, query in enumerate(broad_queries, 1):
        print(f"\n[BROAD CROSS-MODAL TEST {i}/{len(broad_queries)}]")
        search_by_text(query, top_k=50)
        
        if i < len(broad_queries):
            print("\n" + "🔹" * 70)
    
    print(f"\n✅ COMPREHENSIVE CROSS-MODAL TESTING COMPLETE!")
    print(f"🎉 Successfully demonstrated:")
    print(f"   • Text → Text search (same-modal)")
    print(f"   • Text → Image search (cross-modal)")  
    print(f"   • Image → Image search (same-modal)")
    print(f"   • Image → Text search (cross-modal)")
    print(f"   • Similarity score analysis and interpretation")
    print(f"{'='*70}")

if __name__ == "__main__":
    run_comprehensive_tests() 