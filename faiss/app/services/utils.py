"""Utility functions for the patentability checker backend."""

import hashlib
import time
import logging
import json
import re
from typing import List, Dict, Any, Optional, Tuple, Union
from pathlib import Path
from datetime import datetime


logger = logging.getLogger(__name__)


def compute_text_hash(text: str) -> str:
    """Compute SHA-1 hash of text for caching."""
    return hashlib.sha1(text.encode('utf-8')).hexdigest()


def normalize_patent_id(patent_id: str) -> str:
    """Normalize patent ID format."""
    if not patent_id:
        return ""
    
    # Remove spaces and convert to uppercase
    normalized = patent_id.strip().upper()
    
    # Check if it's a numeric patent ID (like from PatentsView)
    if re.match(r'^\d+$', normalized):
        # Convert numeric ID to US patent format (assuming US patents)
        normalized = f"US{normalized}A1"
    
    # Basic validation - ensure it looks like a patent ID
    # Handle different patent formats:
    # - Standard: US12345A1, EP12345B1, etc.
    # - Reissue: RE12345
    # - Plant: PP12345
    # - Design: D12345
    standard_pattern = r'^[A-Z]{2}\d+[A-Z]\d*$'  # US12345A1
    reissue_pattern = r'^RE\d+$'                 # RE12345
    plant_pattern = r'^PP\d+$'                   # PP12345  
    design_pattern = r'^D\d+$'                   # D12345
    
    if not (re.match(standard_pattern, normalized) or 
            re.match(reissue_pattern, normalized) or
            re.match(plant_pattern, normalized) or
            re.match(design_pattern, normalized)):
        logger.warning(f"Patent ID may not be in standard format: {normalized}")
    
    return normalized


def split_claims(claim_text: str, delimiter: str = '\n\n') -> List[str]:
    """Split claim text into individual claims."""
    if not claim_text:
        return []
    
    # Split on delimiter and clean up
    claims = [claim.strip() for claim in claim_text.split(delimiter) if claim.strip()]
    
    # Filter out very short claims (likely artifacts)
    claims = [claim for claim in claims if len(claim) > 20]
    
    return claims


def classify_claim_type(claim_text: str) -> str:
    """Classify if a claim is independent or dependent."""
    if not claim_text:
        return "unknown"
    
    # Simple heuristic: dependent claims usually reference other claims
    claim_lower = claim_text.lower()
    
    # Common patterns for dependent claims
    dependent_patterns = [
        r'\bof claim\s+\d+',
        r'\baccording to claim\s+\d+',
        r'\bas claimed in claim\s+\d+',
        r'\bof any of claims\s+\d+',
        r'\bof claims\s+\d+',
        r'\bas defined in claim\s+\d+',
        r'\bwherein claim\s+\d+',
    ]
    
    for pattern in dependent_patterns:
        if re.search(pattern, claim_lower):
            return "dependent_claim"
    
    return "independent_claim"


def extract_jurisdiction_from_patent_id(patent_id: str) -> str:
    """Extract jurisdiction from patent ID."""
    normalized = normalize_patent_id(patent_id)
    
    # Extract first two letters as jurisdiction
    if len(normalized) >= 2:
        return normalized[:2]
    
    return "UNKNOWN"


def extract_year_from_date(date_str: Optional[str]) -> Optional[int]:
    """Extract year from date string."""
    if not date_str:
        return None
    
    try:
        # Try common date formats
        for fmt in ['%Y-%m-%d', '%Y/%m/%d', '%Y%m%d']:
            try:
                date_obj = datetime.strptime(date_str, fmt)
                return date_obj.year
            except ValueError:
                continue
        
        # If parsing fails, try to extract 4-digit year
        year_match = re.search(r'\b(19|20)\d{2}\b', date_str)
        if year_match:
            return int(year_match.group())
        
    except Exception as e:
        logger.warning(f"Failed to extract year from date '{date_str}': {e}")
    
    return None


def generate_shard_id(jurisdiction: str, year: Optional[int], cpc_section: Optional[str] = None) -> str:
    """Generate shard ID based on jurisdiction, year, and optionally CPC section."""
    shard_parts = [jurisdiction.upper()]
    
    if year:
        shard_parts.append(str(year))
    else:
        shard_parts.append("UNKNOWN")
    
    if cpc_section:
        shard_parts.append(cpc_section.upper())
    else:
        shard_parts.append("ALL")
    
    return "_".join(shard_parts)


def extract_cpc_section(cpc_groups: Optional[List[str]]) -> Optional[str]:
    """Extract CPC section from CPC groups list."""
    if not cpc_groups:
        return None
    
    for group in cpc_groups:
        if group and len(group) > 0:
            # CPC section is the first letter
            return group[0].upper()
    
    return None


class Timer:
    """Context manager for timing operations."""
    
    def __init__(self, description: str = "Operation"):
        self.description = description
        self.start_time = None
        self.end_time = None
    
    def __enter__(self):
        self.start_time = time.time()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.end_time = time.time()
        duration = self.elapsed_time
        logger.info(f"{self.description} completed in {duration:.3f}s")
    
    @property
    def elapsed_time(self) -> float:
        """Get elapsed time in seconds."""
        if self.start_time is None:
            return 0.0
        
        end = self.end_time if self.end_time is not None else time.time()
        return end - self.start_time


def safe_json_loads(json_str: Optional[str], default: Any = None) -> Any:
    """Safely load JSON string with fallback."""
    if not json_str or json_str.strip() == '':
        return default
    
    # Handle common non-JSON cases
    json_str = json_str.strip()
    if json_str.lower() in ('null', 'none', 'n/a', 'na'):
        return default
    
    try:
        return json.loads(json_str)
    except (json.JSONDecodeError, TypeError) as e:
        # Only log warnings for non-empty, non-null strings that look like they should be JSON
        if json_str and not json_str.isspace() and len(json_str) > 2:
            logger.debug(f"Failed to parse JSON '{json_str[:50]}...': {e}")
        return default


def safe_json_dumps(obj: Any, default: str = "null") -> str:
    """Safely dump object to JSON string with fallback."""
    try:
        return json.dumps(obj, ensure_ascii=False)
    except (TypeError, ValueError) as e:
        logger.warning(f"Failed to serialize to JSON: {e}")
        return default


def batch_items(items: List[Any], batch_size: int) -> List[List[Any]]:
    """Split items into batches of specified size."""
    batches = []
    for i in range(0, len(items), batch_size):
        batches.append(items[i:i + batch_size])
    return batches


def validate_date_format(date_str: str) -> bool:
    """Validate if date string is in YYYY-MM-DD format."""
    try:
        datetime.strptime(date_str, '%Y-%m-%d')
        return True
    except ValueError:
        return False


def sanitize_filename(filename: str) -> str:
    """Sanitize filename for safe filesystem use."""
    # Remove or replace dangerous characters
    sanitized = re.sub(r'[<>:"/\\|?*]', '_', filename)
    
    # Remove leading/trailing spaces and dots
    sanitized = sanitized.strip(' .')
    
    # Limit length
    if len(sanitized) > 200:
        sanitized = sanitized[:200]
    
    return sanitized


def ensure_file_extension(filepath: Union[str, Path], extension: str) -> Path:
    """Ensure file has the correct extension."""
    path = Path(filepath)
    
    if not extension.startswith('.'):
        extension = '.' + extension
    
    if path.suffix.lower() != extension.lower():
        path = path.with_suffix(extension)
    
    return path


def get_file_size_mb(filepath: Union[str, Path]) -> float:
    """Get file size in megabytes."""
    try:
        size_bytes = Path(filepath).stat().st_size
        return size_bytes / (1024 * 1024)
    except (OSError, FileNotFoundError):
        return 0.0


def truncate_text(text: str, max_length: int = 1000, suffix: str = "...") -> str:
    """Truncate text to maximum length."""
    if len(text) <= max_length:
        return text
    
    return text[:max_length - len(suffix)] + suffix
