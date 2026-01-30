"""Shard routing logic for jurisdiction/time-based partitioning."""

import logging
from typing import List, Dict, Any, Optional, Set
from typing import Union
from app.schemas.models import QueryFilters, DocumentIn, DocumentOut
from app.services.utils import extract_jurisdiction_from_patent_id, extract_year_from_date, generate_shard_id, extract_cpc_section


logger = logging.getLogger(__name__)


class ShardRouter:
    """Routes documents and queries to appropriate shards."""
    
    def __init__(self):
        """Initialize shard router."""
        self.available_shards: Set[str] = set()
    
    def register_shard(self, shard_id: str) -> None:
        """Register an available shard."""
        self.available_shards.add(shard_id)
        logger.debug(f"Registered shard: {shard_id}")
    
    def unregister_shard(self, shard_id: str) -> None:
        """Unregister a shard."""
        self.available_shards.discard(shard_id)
        logger.debug(f"Unregistered shard: {shard_id}")
    
    def get_available_shards(self) -> List[str]:
        """Get list of available shard IDs."""
        return sorted(list(self.available_shards))
    
    def determine_shard_for_document(self, document: Union[DocumentIn, DocumentOut]) -> str:
        """Determine which shard a document should go to."""
        # Extract jurisdiction from patent_id if not provided
        jurisdiction = document.jurisdiction
        if not jurisdiction:
            jurisdiction = extract_jurisdiction_from_patent_id(document.patent_id)
        
        # Extract year from patent_date or filing_date
        year = None
        if document.patent_date:
            year = extract_year_from_date(document.patent_date)
        elif document.filing_date:
            year = extract_year_from_date(document.filing_date)
        
        # For MVP, use simple jurisdiction + year + ALL pattern
        # Later can add CPC section splitting
        shard_id = generate_shard_id(jurisdiction, year, cpc_section=None)
        
        logger.debug(f"Document {document.id} routed to shard {shard_id}")
        return shard_id
    
    def determine_shards_for_query(self, filters: Optional[QueryFilters] = None, 
                                 requested_shards: Optional[List[str]] = None) -> List[str]:
        """Determine which shards to search for a query."""
        
        # If specific shards are requested, use them (if available)
        if requested_shards:
            valid_shards = [s for s in requested_shards if s in self.available_shards]
            if not valid_shards:
                logger.warning(f"None of requested shards {requested_shards} are available")
                return []
            return valid_shards
        
        # If no filters, search all available shards
        if not filters:
            return self.get_available_shards()
        
        # Filter shards based on query filters
        candidate_shards = set()
        
        # Generate candidate shard patterns
        jurisdictions = filters.jurisdiction or ['US', 'EP', 'JP', 'CN', 'WO']  # Common jurisdictions
        years = self._get_years_from_date_filters(filters)
        
        for jurisdiction in jurisdictions:
            if years:
                for year in years:
                    shard_id = generate_shard_id(jurisdiction, year, cpc_section=None)
                    candidate_shards.add(shard_id)
            else:
                # No date filter - include all years for this jurisdiction
                for shard_id in self.available_shards:
                    if shard_id.startswith(f"{jurisdiction}_"):
                        candidate_shards.add(shard_id)
        
        # Filter to only available shards
        valid_shards = [s for s in candidate_shards if s in self.available_shards]
        
        logger.debug(f"Query filters {filters} resolved to shards: {valid_shards}")
        return sorted(valid_shards)
    
    def _get_years_from_date_filters(self, filters: QueryFilters) -> Optional[List[int]]:
        """Extract year range from date filters."""
        if not filters.date_after and not filters.date_before:
            return None
        
        start_year = 1990  # Default start
        end_year = 2030    # Default end
        
        if filters.date_after:
            year = extract_year_from_date(filters.date_after)
            if year:
                start_year = year
        
        if filters.date_before:
            year = extract_year_from_date(filters.date_before)
            if year:
                end_year = year
        
        # Generate year range (limit to reasonable range)
        years = list(range(max(start_year, 1990), min(end_year + 1, 2030)))
        
        return years if years else None
    
    def get_shard_info(self) -> Dict[str, Dict[str, Any]]:
        """Get information about all available shards."""
        shard_info = {}
        
        for shard_id in self.available_shards:
            parts = shard_id.split('_')
            
            if len(parts) >= 3:
                jurisdiction = parts[0]
                year_str = parts[1]
                section = parts[2]
                
                try:
                    year = int(year_str) if year_str != 'UNKNOWN' else None
                except ValueError:
                    year = None
                
                shard_info[shard_id] = {
                    'jurisdiction': jurisdiction,
                    'year': year,
                    'section': section,
                    'shard_pattern': f"{jurisdiction}_{year_str}_{section}"
                }
            else:
                # Handle non-standard shard names
                shard_info[shard_id] = {
                    'jurisdiction': 'UNKNOWN',
                    'year': None,
                    'section': 'UNKNOWN',
                    'shard_pattern': shard_id
                }
        
        return shard_info
    
    def validate_shard_coverage(self, documents: List[Union[DocumentIn, DocumentOut]]) -> Dict[str, Any]:
        """Validate that shards exist for all documents."""
        shard_mapping = {}
        missing_shards = set()
        
        for doc in documents:
            shard_id = self.determine_shard_for_document(doc)
            
            if shard_id not in shard_mapping:
                shard_mapping[shard_id] = []
            shard_mapping[shard_id].append(doc.id)
            
            if shard_id not in self.available_shards:
                missing_shards.add(shard_id)
        
        return {
            'shard_mapping': shard_mapping,
            'missing_shards': list(missing_shards),
            'total_shards_needed': len(shard_mapping),
            'documents_per_shard': {k: len(v) for k, v in shard_mapping.items()}
        }
    
    def suggest_shard_creation(self, documents: List[Union[DocumentIn, DocumentOut]]) -> List[Dict[str, Any]]:
        """Suggest which shards should be created for a set of documents."""
        coverage = self.validate_shard_coverage(documents)
        suggestions = []
        
        for shard_id in coverage['missing_shards']:
            # Parse shard ID to get parameters
            parts = shard_id.split('_')
            
            if len(parts) >= 3:
                jurisdiction = parts[0]
                year_str = parts[1]
                section = parts[2]
                
                try:
                    year = int(year_str) if year_str != 'UNKNOWN' else None
                except ValueError:
                    year = None
                
                suggestion = {
                    'shard_id': shard_id,
                    'jurisdiction': jurisdiction,
                    'year': year,
                    'section': section,
                    'document_count': coverage['documents_per_shard'].get(shard_id, 0),
                    'priority': 'high' if coverage['documents_per_shard'].get(shard_id, 0) > 1000 else 'normal'
                }
                
                suggestions.append(suggestion)
        
        # Sort by document count (descending)
        suggestions.sort(key=lambda x: x['document_count'], reverse=True)
        
        return suggestions
    
    def get_routing_stats(self) -> Dict[str, Any]:
        """Get routing statistics."""
        return {
            'available_shards': len(self.available_shards),
            'shard_list': self.get_available_shards(),
            'shard_info': self.get_shard_info()
        }


# Global shard router instance
_shard_router: Optional[ShardRouter] = None


def get_shard_router() -> ShardRouter:
    """Get global shard router instance."""
    global _shard_router
    
    if _shard_router is None:
        _shard_router = ShardRouter()
    
    return _shard_router
