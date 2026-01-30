import os
import numpy as np
from pinecone import Pinecone
from dotenv import load_dotenv
import torch
import open_clip
from PIL import Image
import requests
from io import BytesIO
import base64
import glob
from pathlib import Path
import time

# Load environment variables
load_dotenv()

# Initialize Pinecone
pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
index_name = os.environ["PINECONE_INDEX_NAME"]

# Create index if it doesn't exist
if index_name not in pc.list_indexes().names():
    pc.create_index(
        name=index_name,
        dimension=512,              # 512 for ViT-B/32
        metric="cosine",            # cosine or dot_product
        spec={
            'serverless': {
                'cloud': 'aws',
                'region': 'us-east-1'
            }
        }
    )

index = pc.Index(index_name)

# Initialize CLIP model
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

model, _, preprocess = open_clip.create_model_and_transforms(
    model_name="ViT-B-32",
    pretrained="openai",     # Use OpenAI weights for consistency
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

def upsert_to_pinecone(vector_id: str, vector: np.ndarray, metadata: dict):
    """Upsert vector to Pinecone"""
    try:
        index.upsert([(vector_id, vector.tolist(), metadata)])
        print(f"✅ Successfully upserted vector: {vector_id}")
        return True
    except Exception as e:
        print(f"❌ Error upserting {vector_id}: {e}")
        return False

def process_patent_texts():
    """Process all patent text documents from extracted_texts directory"""
    print("\n📝 Processing patent text documents...")
    
    text_dirs = glob.glob("extracted_texts/Patent_*")
    text_count = 0
    
    for text_dir in text_dirs:
        # Extract patent ID from directory name
        patent_id = os.path.basename(text_dir).replace("Patent_", "")
        
        # Find all text files in the directory
        text_files = glob.glob(f"{text_dir}/*.txt")
        
        for text_file in text_files:
            try:
                # Read the text content
                with open(text_file, 'r', encoding='utf-8') as f:
                    content = f.read()
                
                # Extract meaningful content (skip metadata at the top)
                lines = content.split('\n')
                # Skip the first few lines that contain extraction metadata
                content_start = 0
                for i, line in enumerate(lines):
                    if '=' * 50 in line or 'TECHNICAL FIELD' in line or 'BACKGROUND' in line:
                        content_start = i
                        break
                
                # Take a meaningful portion of the content for embedding
                meaningful_content = '\n'.join(lines[content_start:content_start+100])
                
                if len(meaningful_content.strip()) < 50:  # Skip very short content
                    continue
                
                # Create vector ID and metadata
                filename = os.path.basename(text_file)
                vector_id = f"text_{patent_id}_{filename.replace('.txt', '')}"
                
                # Encode the text
                vector = encode_text(meaningful_content)
                
                # Create metadata
                metadata = {
                    "type": "text",
                    "patent_id": patent_id,
                    "filename": filename,
                    "file_path": text_file,
                    "content_preview": meaningful_content[:500] + "..." if len(meaningful_content) > 500 else meaningful_content,
                    "dimension": len(vector)
                }
                
                # Upsert to Pinecone
                if upsert_to_pinecone(vector_id, vector, metadata):
                    text_count += 1
                
                # Add a small delay to avoid rate limiting
                time.sleep(0.1)
                
            except Exception as e:
                print(f"❌ Error processing text file {text_file}: {e}")
                continue
    
    print(f"📝 Successfully processed {text_count} patent text documents")
    return text_count

def process_patent_drawings():
    """Process all patent drawing images from extracted_drawings directory"""
    print("\n🖼️  Processing patent drawing images...")
    
    drawing_dirs = glob.glob("extracted_drawings/Patent_*")
    image_count = 0
    
    for drawing_dir in drawing_dirs:
        # Extract patent ID from directory name
        patent_id = os.path.basename(drawing_dir).replace("Patent_", "")
        
        # Find all jpg files in the directory
        image_files = glob.glob(f"{drawing_dir}/*.jpg")
        
        for image_file in image_files:
            try:
                # Load and process the image
                with Image.open(image_file) as img:
                    # Convert to RGB if necessary
                    if img.mode != 'RGB':
                        img = img.convert('RGB')
                    
                    # Encode the image
                    vector = encode_image(img)
                    
                    # Create vector ID and metadata
                    filename = os.path.basename(image_file)
                    vector_id = f"image_{patent_id}_{filename.replace('.jpg', '')}"
                    
                    # Create metadata
                    metadata = {
                        "type": "image",
                        "patent_id": patent_id,
                        "filename": filename,
                        "file_path": image_file,
                        "image_size": f"{img.width}x{img.height}",
                        "dimension": len(vector)
                    }
                    
                    # Upsert to Pinecone
                    if upsert_to_pinecone(vector_id, vector, metadata):
                        image_count += 1
                    
                    # Add a small delay to avoid rate limiting
                    time.sleep(0.1)
                
            except Exception as e:
                print(f"❌ Error processing image file {image_file}: {e}")
                continue
    
    print(f"🖼️  Successfully processed {image_count} patent drawing images")
    return image_count

def search_by_text(query_text: str, top_k: int = 10):
    """Search using text query"""
    print(f"\n🔍 Searching for: '{query_text}'")
    
    # Encode the query text
    query_vector = encode_text(query_text)
    
    # Search in Pinecone
    results = index.query(
        vector=query_vector.tolist(),
        top_k=top_k,
        include_metadata=True
    )
    
    print(f"\nFound {len(results.matches)} results:")
    for i, match in enumerate(results.matches):
        print(f"{i+1}. ID: {match.id}")
        print(f"   Score: {match.score:.4f}")
        print(f"   Type: {match.metadata.get('type', 'unknown')}")
        print(f"   Patent ID: {match.metadata.get('patent_id', 'unknown')}")
        if match.metadata.get('type') == 'text':
            print(f"   Content: {match.metadata.get('content_preview', 'N/A')[:200]}...")
        elif match.metadata.get('type') == 'image':
            print(f"   Image: {match.metadata.get('filename', 'N/A')} ({match.metadata.get('image_size', 'unknown')})")
        print()

def search_by_image(image_path: str, top_k: int = 10):
    """Search using image query"""
    print(f"\n🔍 Searching by image: '{image_path}'")
    
    try:
        # Load and process the query image
        with Image.open(image_path) as img:
            if img.mode != 'RGB':
                img = img.convert('RGB')
            
            # Encode the query image
            query_vector = encode_image(img)
            
            # Search in Pinecone
            results = index.query(
                vector=query_vector.tolist(),
                top_k=top_k,
                include_metadata=True
            )
            
            print(f"\nFound {len(results.matches)} results:")
            for i, match in enumerate(results.matches):
                print(f"{i+1}. ID: {match.id}")
                print(f"   Score: {match.score:.4f}")
                print(f"   Type: {match.metadata.get('type', 'unknown')}")
                print(f"   Patent ID: {match.metadata.get('patent_id', 'unknown')}")
                if match.metadata.get('type') == 'text':
                    print(f"   Content: {match.metadata.get('content_preview', 'N/A')[:200]}...")
                elif match.metadata.get('type') == 'image':
                    print(f"   Image: {match.metadata.get('filename', 'N/A')} ({match.metadata.get('image_size', 'unknown')})")
                print()
                
    except Exception as e:
        print(f"❌ Error processing query image: {e}")

def run_patent_processing():
    """Main function to process all patent data and test search functionality"""
    print("🚀 Starting patent data processing...")
    
    # Process all patent texts and drawings
    text_count = process_patent_texts()
    image_count = process_patent_drawings()
    
    print(f"\n📊 Processing Summary:")
    print(f"   📝 Text documents processed: {text_count}")
    print(f"   🖼️  Images processed: {image_count}")
    print(f"   📚 Total vectors in index: {text_count + image_count}")
    
    # Test search functionality with sample queries
    print("\n" + "="*60)
    print("🔍 TESTING SEARCH FUNCTIONALITY")
    print("="*60)
    
    # Example text searches
    sample_queries = [
        "artificial intelligence machine learning",
        "3D computer aided design CAD",
        "engineering manufacturing system",
        "method for training AI model"
    ]
    
    for query in sample_queries:
        search_by_text(query, top_k=5)
        print("-" * 40)
    
    # Example image search (using the first available image)
    sample_images = glob.glob("extracted_drawings/*/*.jpg")
    if sample_images:
        print(f"\n🖼️  Testing image-based search with: {sample_images[0]}")
        search_by_image(sample_images[0], top_k=5)

if __name__ == "__main__":
    run_patent_processing()
