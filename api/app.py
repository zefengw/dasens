from flask import Flask, request, jsonify
from flask_cors import CORS
import torch
import open_clip
from PIL import Image
import requests
from io import BytesIO
import base64
import numpy as np
from pinecone import Pinecone
import openai
import os
from typing import List, Dict, Any, Optional
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)
CORS(app)

class MultimodalRAG:
    def __init__(self):
        # Initialize CLIP model
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model, _, self.preprocess = open_clip.create_model_and_transforms('ViT-B-32', pretrained='openai', device=self.device)
        
        # Initialize Pinecone
        self.pc = Pinecone(api_key=os.getenv('PINECONE_API_KEY'))
        self.index_name = os.getenv('PINECONE_INDEX_NAME', 'sred-education')
        
        # Create index if it doesn't exist
        try:
            self.index = self.pc.Index(self.index_name)
        except Exception as e:
            logger.info(f"Creating new Pinecone index: {self.index_name}")
            self.pc.create_index(
                name=self.index_name,
                dimension=512,  # CLIP ViT-B/32 embedding dimension
                metric='cosine',
                spec={
                    'serverless': {
                        'cloud': 'aws',
                        'region': 'us-east-1'
                    }
                }
            )
            self.index = self.pc.Index(self.index_name)
        
        # Initialize OpenAI
        from openai import OpenAI
        self.openai_client = OpenAI(api_key=os.getenv('OPENAI_API_KEY'))
        
    def encode_text(self, text: str) -> np.ndarray:
        """Encode text using CLIP"""
        text_tokens = open_clip.tokenize([text]).to(self.device)
        with torch.no_grad():
            text_features = self.model.encode_text(text_tokens)
            text_features /= text_features.norm(dim=-1, keepdim=True)
        return text_features.cpu().numpy().flatten()
    
    def _pad_vector_to_1536(self, vector: np.ndarray) -> np.ndarray:
        """Pad 512-dimensional CLIP vector to 1536 dimensions for existing Pinecone index"""
        if len(vector) == 1536:
            return vector
        elif len(vector) == 512:
            # Pad with zeros to reach 1536 dimensions
            padded = np.zeros(1536)
            padded[:512] = vector
            # Normalize to maintain unit vector property
            return padded / np.linalg.norm(padded)
        else:
            raise ValueError(f"Unexpected vector dimension: {len(vector)}")
    
    def _extract_clip_vector(self, vector: np.ndarray) -> np.ndarray:
        """Extract CLIP vector from padded 1536-dimensional vector"""
        if len(vector) == 1536:
            # Extract first 512 dimensions and normalize
            clip_vector = vector[:512]
            return clip_vector / np.linalg.norm(clip_vector) if np.linalg.norm(clip_vector) > 0 else clip_vector
        else:
            return vector
    
    def encode_image(self, image: Image.Image) -> np.ndarray:
        """Encode image using CLIP"""
        image_input = self.preprocess(image).unsqueeze(0).to(self.device)
        with torch.no_grad():
            image_features = self.model.encode_image(image_input)
            image_features /= image_features.norm(dim=-1, keepdim=True)
        return image_features.cpu().numpy().flatten()
    
    def search_similar(self, query_vector: np.ndarray, top_k: int = 5) -> List[Dict]:
        """Search for similar vectors in Pinecone"""
        try:
            # Convert CLIP vector to 1536 dimensions for existing index
            padded_vector = self._pad_vector_to_1536(query_vector)
            results = self.index.query(
                vector=padded_vector.tolist(),
                top_k=top_k,
                include_metadata=True
            )
            return results.matches
        except Exception as e:
            logger.error(f"Error searching Pinecone: {e}")
            return []
    
    def upsert_vector(self, vector_id: str, vector: np.ndarray, metadata: Dict) -> bool:
        """Upsert vector to Pinecone"""
        try:
            # Convert CLIP vector to 1536 dimensions for existing index
            logger.info(f"Original vector dimension: {len(vector)}")
            padded_vector = self._pad_vector_to_1536(vector)
            logger.info(f"Padded vector dimension: {len(padded_vector)}")
            # Add metadata to indicate this is a CLIP vector
            metadata['vector_type'] = 'clip'
            metadata['original_dimension'] = len(vector)
            self.index.upsert([(vector_id, padded_vector.tolist(), metadata)])
            logger.info(f"Successfully upserted vector {vector_id}")
            return True
        except Exception as e:
            logger.error(f"Error upserting to Pinecone: {e}")
            import traceback
            logger.error(f"Traceback: {traceback.format_exc()}")
            return False
    
    def generate_response(self, query: str, context: str) -> str:
        """Generate response using OpenAI GPT"""
        try:
            response = self.openai_client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {
                        "role": "system",
                        "content": "You are a helpful assistant that answers questions based on the provided context. Use the context to provide accurate and relevant answers."
                    },
                    {
                        "role": "user",
                        "content": f"Context: {context}\n\nQuestion: {query}\n\nAnswer:"
                    }
                ],
                max_tokens=500,
                temperature=0.7
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            logger.error(f"Error generating response: {e}")
            return "I apologize, but I encountered an error while generating a response."

# Initialize the RAG system
rag_system = MultimodalRAG()

@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({"status": "healthy", "device": rag_system.device})

@app.route('/embed/text', methods=['POST'])
def embed_text():
    """Generate embeddings for text"""
    try:
        data = request.get_json()
        text = data.get('text', '')
        
        if not text:
            return jsonify({"error": "Text is required"}), 400
        
        embedding = rag_system.encode_text(text)
        
        return jsonify({
            "embedding": embedding.tolist(),
            "dimension": len(embedding),
            "text": text
        })
    
    except Exception as e:
        logger.error(f"Error in embed_text: {e}")
        return jsonify({"error": str(e)}), 500

@app.route('/embed/image', methods=['POST'])
def embed_image():
    """Generate embeddings for image"""
    try:
        # Handle both file upload and base64 image
        if 'image' in request.files:
            # File upload
            file = request.files['image']
            image = Image.open(file.stream).convert('RGB')
        elif request.json and 'image_base64' in request.json:
            # Base64 image
            image_data = base64.b64decode(request.json['image_base64'])
            image = Image.open(BytesIO(image_data)).convert('RGB')
        elif request.json and 'image_url' in request.json:
            # Image URL
            response = requests.get(request.json['image_url'])
            image = Image.open(BytesIO(response.content)).convert('RGB')
        else:
            return jsonify({"error": "Image is required (file, base64, or URL)"}), 400
        
        embedding = rag_system.encode_image(image)
        
        return jsonify({
            "embedding": embedding.tolist(),
            "dimension": len(embedding)
        })
    
    except Exception as e:
        logger.error(f"Error in embed_image: {e}")
        return jsonify({"error": str(e)}), 500

@app.route('/search', methods=['POST'])
def search():
    """Search for similar vectors"""
    try:
        data = request.get_json()
        
        # Get query vector
        if 'text' in data:
            query_vector = rag_system.encode_text(data['text'])
        elif 'image_base64' in data:
            image_data = base64.b64decode(data['image_base64'])
            image = Image.open(BytesIO(image_data)).convert('RGB')
            query_vector = rag_system.encode_image(image)
        elif 'embedding' in data:
            query_vector = np.array(data['embedding'])
        else:
            return jsonify({"error": "Query (text, image_base64, or embedding) is required"}), 400
        
        top_k = data.get('top_k', 5)
        results = rag_system.search_similar(query_vector, top_k)
        
        return jsonify({
            "results": [
                {
                    "id": match.id,
                    "score": match.score,
                    "metadata": match.metadata
                }
                for match in results
            ]
        })
    
    except Exception as e:
        logger.error(f"Error in search: {e}")
        return jsonify({"error": str(e)}), 500

@app.route('/upsert', methods=['POST'])
def upsert():
    """Add/update vectors in the index"""
    try:
        data = request.get_json()
        vector_id = data.get('id')
        metadata = data.get('metadata', {})
        
        if not vector_id:
            return jsonify({"error": "Vector ID is required"}), 400
        
        # Get vector
        if 'text' in data:
            vector = rag_system.encode_text(data['text'])
            metadata['type'] = 'text'
            metadata['content'] = data['text']
        elif 'image_base64' in data:
            image_data = base64.b64decode(data['image_base64'])
            image = Image.open(BytesIO(image_data)).convert('RGB')
            vector = rag_system.encode_image(image)
            metadata['type'] = 'image'
        elif 'embedding' in data:
            vector = np.array(data['embedding'])
        else:
            return jsonify({"error": "Content (text, image_base64, or embedding) is required"}), 400
        
        success = rag_system.upsert_vector(vector_id, vector, metadata)
        
        if success:
            return jsonify({"message": "Vector upserted successfully", "id": vector_id})
        else:
            return jsonify({"error": "Failed to upsert vector"}), 500
    
    except Exception as e:
        logger.error(f"Error in upsert: {e}")
        return jsonify({"error": str(e)}), 500

@app.route('/rag', methods=['POST'])
def multimodal_rag():
    """Complete multimodal RAG pipeline"""
    try:
        data = request.get_json()
        query = data.get('query', '')
        
        if not query:
            return jsonify({"error": "Query is required"}), 400
        
        # Generate query embedding
        if 'text' in data:
            query_vector = rag_system.encode_text(data['text'])
            query_text = data['text']
        elif 'image_base64' in data:
            image_data = base64.b64decode(data['image_base64'])
            image = Image.open(BytesIO(image_data)).convert('RGB')
            query_vector = rag_system.encode_image(image)
            query_text = query  # Use provided text query for LLM
        else:
            return jsonify({"error": "Query input (text or image_base64) is required"}), 400
        
        # Search for similar content
        top_k = data.get('top_k', 10)
        search_results = rag_system.search_similar(query_vector, top_k)
        
        # Build context from search results
        context_parts = []
        for match in search_results:
            metadata = match.metadata
            if metadata.get('type') == 'text' and 'content' in metadata:
                context_parts.append(f"Document (Score: {match.score:.3f}): {metadata['content']}")
            elif metadata.get('type') == 'image' and 'description' in metadata:
                context_parts.append(f"Image (Score: {match.score:.3f}): {metadata['description']}")
            elif 'content' in metadata:
                context_parts.append(f"Content (Score: {match.score:.3f}): {metadata['content']}")
        
        context = "\n\n".join(context_parts)
        
        # Generate response using LLM
        response = rag_system.generate_response(query_text, context)
        
        return jsonify({
            "query": query_text,
            "response": response,
            "context": context,
            "search_results": [
                {
                    "id": match.id,
                    "score": match.score,
                    "metadata": match.metadata
                }
                for match in search_results
            ]
        })
    
    except Exception as e:
        logger.error(f"Error in multimodal_rag: {e}")
        return jsonify({"error": str(e)}), 500

@app.route('/batch/upsert', methods=['POST'])
def batch_upsert():
    """Batch upsert multiple vectors"""
    try:
        data = request.get_json()
        items = data.get('items', [])
        
        if not items:
            return jsonify({"error": "Items array is required"}), 400
        
        vectors_to_upsert = []
        
        for item in items:
            vector_id = item.get('id')
            metadata = item.get('metadata', {})
            
            if not vector_id:
                continue
            
            # Get vector
            if 'text' in item:
                vector = rag_system.encode_text(item['text'])
                metadata['type'] = 'text'
                metadata['content'] = item['text']
            elif 'image_base64' in item:
                image_data = base64.b64decode(item['image_base64'])
                image = Image.open(BytesIO(image_data)).convert('RGB')
                vector = rag_system.encode_image(image)
                metadata['type'] = 'image'
            elif 'embedding' in item:
                vector = np.array(item['embedding'])
            else:
                continue
            
            # Convert CLIP vector to 1536 dimensions for existing index  
            padded_vector = rag_system._pad_vector_to_1536(vector)
            metadata['vector_type'] = 'clip'
            metadata['original_dimension'] = len(vector)
            vectors_to_upsert.append((vector_id, padded_vector.tolist(), metadata))
        
        # Batch upsert
        try:
            rag_system.index.upsert(vectors_to_upsert)
            return jsonify({
                "message": f"Successfully upserted {len(vectors_to_upsert)} vectors",
                "count": len(vectors_to_upsert)
            })
        except Exception as e:
            logger.error(f"Error in batch upsert: {e}")
            return jsonify({"error": "Failed to batch upsert vectors"}), 500
    
    except Exception as e:
        logger.error(f"Error in batch_upsert: {e}")
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    # Check required environment variables
    required_env_vars = ['PINECONE_API_KEY', 'OPENAI_API_KEY']
    missing_vars = [var for var in required_env_vars if not os.getenv(var)]
    
    if missing_vars:
        logger.error(f"Missing required environment variables: {missing_vars}")
        exit(1)
    
    port = int(os.getenv('PORT', 5001))
    app.run(host='0.0.0.0', port=port, debug=False) 