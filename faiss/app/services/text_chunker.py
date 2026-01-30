"""Text chunking utilities for handling long patent text fields."""

import logging
import re
from typing import List, Tuple

logger = logging.getLogger(__name__)


class TextChunker:
    """Handles chunking of long text fields for storage."""
    
    def __init__(self, chunk_size: int = 32000, overlap: int = 1000):
        """
        Initialize text chunker.
        
        Args:
            chunk_size: Maximum characters per chunk (SQLite TEXT limit is ~1B chars, but we use 32KB for performance)
            overlap: Number of characters to overlap between chunks for context preservation
        """
        self.chunk_size = chunk_size
        self.overlap = overlap
    
    def chunk_text(self, text: str, field_name: str) -> List[Tuple[str, int]]:
        """
        Chunk long text into manageable pieces.
        
        Args:
            text: The text to chunk
            field_name: Name of the field (for chunk IDs)
            
        Returns:
            List of (chunk_text, chunk_index) tuples
        """
        if not text or len(text) <= self.chunk_size:
            return [(text, 0)]
        
        chunks = []
        text = text.strip()
        
        # Try to split on sentence boundaries first
        chunks_raw = self._smart_split(text)
        
        # Now ensure each chunk is within size limits
        final_chunks = []
        for chunk in chunks_raw:
            if len(chunk) <= self.chunk_size:
                final_chunks.append(chunk)
            else:
                # Force split large chunks
                final_chunks.extend(self._force_split(chunk))
        
        # Add chunk indices
        numbered_chunks = [(chunk, i) for i, chunk in enumerate(final_chunks)]
        
        logger.debug(f"Chunked {field_name}: {len(text)} chars -> {len(numbered_chunks)} chunks")
        return numbered_chunks
    
    def _smart_split(self, text: str) -> List[str]:
        """Split text on sentence boundaries, respecting chunk size."""
        # Split on sentence endings, but keep the delimiter
        sentences = re.split(r'([.!?]+\s+)', text)
        
        chunks = []
        current_chunk = ""
        
        for i in range(0, len(sentences), 2):  # Step by 2 to get sentence + delimiter pairs
            sentence = sentences[i]
            delimiter = sentences[i + 1] if i + 1 < len(sentences) else ""
            full_sentence = sentence + delimiter
            
            # Check if adding this sentence would exceed chunk size
            if len(current_chunk) + len(full_sentence) > self.chunk_size and current_chunk:
                chunks.append(current_chunk.strip())
                # Start new chunk with overlap if possible
                current_chunk = self._get_overlap(current_chunk) + full_sentence
            else:
                current_chunk += full_sentence
        
        if current_chunk.strip():
            chunks.append(current_chunk.strip())
        
        return chunks if chunks else [text]
    
    def _force_split(self, text: str) -> List[str]:
        """Force split text that's too long even after smart splitting."""
        chunks = []
        start = 0
        
        while start < len(text):
            end = start + self.chunk_size
            
            if end >= len(text):
                chunks.append(text[start:])
                break
            
            # Try to find a good break point (space, newline, etc.)
            break_point = end
            for i in range(end - 100, start, -1):  # Look back up to 100 chars
                if text[i] in ' \n\t':
                    break_point = i
                    break
            
            chunks.append(text[start:break_point])
            start = break_point - self.overlap if break_point > self.overlap else break_point
        
        return chunks
    
    def _get_overlap(self, text: str) -> str:
        """Get overlap text from the end of a chunk."""
        if len(text) <= self.overlap:
            return text
        
        overlap_text = text[-self.overlap:]
        
        # Try to start overlap at a word boundary
        first_space = overlap_text.find(' ')
        if first_space > 0:
            overlap_text = overlap_text[first_space + 1:]
        
        return overlap_text
    
    def create_chunk_id(self, patent_id: str, field_name: str, chunk_index: int) -> str:
        """Create a unique ID for a text chunk."""
        if chunk_index == 0:
            return f"{patent_id}:{field_name}"
        else:
            return f"{patent_id}:{field_name}-{chunk_index:02d}"
    
    def get_chunk_text_type(self, field_name: str) -> str:
        """Map field names to text_type values."""
        field_mapping = {
            'summary_text': 'summary_chunk',
            'description_text': 'description_chunk', 
            'draw_desc_text': 'draw_desc_chunk',
            'rel_app_text': 'rel_app_chunk'
        }
        return field_mapping.get(field_name, f"{field_name}_chunk")


# Global chunker instance
text_chunker = TextChunker()
