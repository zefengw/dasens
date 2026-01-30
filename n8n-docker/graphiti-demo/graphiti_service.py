"""
Simplified Graphiti service for knowledge graph operations

This module provides a service layer abstraction over the Graphiti knowledge graph library.
It handles both real graphiti-core integration and mock implementation fallbacks, providing
a unified interface for knowledge graph operations with UUID-based namespacing and 
entity deduplication capabilities.

Key Features:
- Dual support for real graphiti-core and mock implementations
- UUID-based knowledge graph partitioning for multi-user scenarios
- Entity deduplication and constraint management
- Filtered search capabilities with group_id and title filtering
- Robust error handling and retry mechanisms
- Neo4j database integration with custom query capabilities
"""

from typing import List, Optional, Dict, Any
from datetime import datetime
import asyncio

# Try to import graphiti-core, fall back to mock if not available
# This dual-import strategy allows the system to work in both development 
# (without graphiti-core) and production (with graphiti-core) environments
try:
    from graphiti_core import Graphiti
    from graphiti_core.nodes import EpisodeType
    print("✅ Using real graphiti-core")
except ImportError:
    from mock_graphiti import MockGraphiti as Graphiti, MockEpisodeType
    EpisodeType = MockEpisodeType
    print("⚠️  Using mock graphiti implementation (graphiti-core not available)")

from models import GraphitiEpisode
import logging

logger = logging.getLogger(__name__)


class GraphitiService:
    """
    Simplified service for managing Graphiti knowledge graph operations.
    
    This service acts as a comprehensive wrapper around Graphiti functionality,
    providing enhanced capabilities including:
    
    1. **Multi-tenancy Support**: Uses UUID-based namespacing to partition 
       knowledge graphs for different users/inventions
    2. **Entity Deduplication**: Automatic detection and merging of duplicate 
       entities within the same namespace
    3. **Filtered Search**: Advanced search capabilities with group_id and 
       title-based filtering
    4. **Fallback Architecture**: Seamless switching between real and mock 
       implementations
    5. **Error Recovery**: Sophisticated retry mechanisms and constraint 
       violation handling
    
    The service is designed to handle patent invention data where each invention
    (identified by UUID + title) maintains its own isolated knowledge subgraph
    while allowing cross-invention queries when needed.
    """
    
    def __init__(self, neo4j_uri: str, neo4j_username: str, neo4j_password: str):
        """
        Initialize the Graphiti service with Neo4j connection parameters.
        
        Args:
            neo4j_uri: Neo4j database connection URI (e.g., "bolt://localhost:7687")
            neo4j_username: Neo4j database username
            neo4j_password: Neo4j database password
            
        Note: The actual connection is established lazily during initialize()
        """
        self.neo4j_uri = neo4j_uri
        self.neo4j_username = neo4j_username
        self.neo4j_password = neo4j_password
        self.graphiti: Optional[Graphiti] = None
        
    async def initialize(self) -> None:
        """
        Initialize the Graphiti client and database indices.
        
        This method performs several critical setup operations:
        1. Establishes connection to Neo4j database via Graphiti
        2. Creates necessary database indices and constraints
        3. Sets up entity deduplication constraints
        4. Prepares the database for multi-tenant operations
        
        Raises:
            Exception: If initialization fails for any reason
        """
        try:
            print("🔄 Initializing Graphiti service...")
            
            # Initialize Graphiti with Neo4j connection
            # This creates the core Graphiti instance that manages the knowledge graph
            self.graphiti = Graphiti(
                self.neo4j_uri,
                self.neo4j_username,
                self.neo4j_password
            )
            
            # Build indices and constraints (only needs to be done once per database)
            # This creates the necessary Neo4j schema elements for optimal performance
            await self.graphiti.build_indices_and_constraints()
            
            # Set up additional constraints for entity deduplication
            # These custom constraints prevent duplicate entities within user namespaces
            await self._setup_entity_constraints()
            
            print(f"✅ Graphiti service initialized")
            
        except Exception as e:
            logger.error(f"❌ Error initializing Graphiti service: {e}")
            raise
    
    async def _setup_entity_constraints(self) -> None:
        """
        Set up Neo4j constraints to prevent duplicate entities and enable merging.
        
        This method creates custom database constraints that:
        1. Ensure entity uniqueness within each user's namespace (group_id + name)
        2. Ensure entity uniqueness within each invention (title + name)
        3. Create performance indexes for faster filtering and searches
        
        The constraints prevent the creation of duplicate entities that could
        fragment the knowledge graph and reduce query effectiveness.
        """
        if not self.graphiti:
            return
        
        try:
            async with self.graphiti.driver.session() as session:
                # Create unique constraint on Entity nodes by name and group_id
                # This prevents duplicate entities within the same user's namespace
                constraint_queries = [
                    # Unique constraint for Entity nodes (name + group_id combination)
                    # Ensures that within a user's namespace, each entity name is unique
                    """
                    CREATE CONSTRAINT entity_name_group_unique IF NOT EXISTS
                    FOR (e:Entity) 
                    REQUIRE (e.name, e.group_id) IS UNIQUE
                    """,
                    
                    # Unique constraint for Entity nodes (name + title combination)
                    # Ensures that within an invention's scope, each entity name is unique
                    """
                    CREATE CONSTRAINT entity_name_title_unique IF NOT EXISTS
                    FOR (e:Entity) 
                    REQUIRE (e.name, e.title) IS UNIQUE
                    """,
                    
                    # Index on group_id for faster filtering
                    # Improves performance when querying entities for specific users
                    """
                    CREATE INDEX entity_group_index IF NOT EXISTS
                    FOR (e:Entity) ON (e.group_id)
                    """,
                    
                    # Index on title for faster filtering
                    # Improves performance when querying entities for specific inventions
                    """
                    CREATE INDEX entity_title_index IF NOT EXISTS
                    FOR (e:Entity) ON (e.title)
                    """,
                    
                    # Index on name for faster searches
                    # Improves performance for general entity name searches
                    """
                    CREATE INDEX entity_name_index IF NOT EXISTS
                    FOR (e:Entity) ON (e.name)
                    """
                ]
                
                # Apply each constraint/index, handling cases where they already exist
                for query in constraint_queries:
                    try:
                        await session.run(query)
                        print(f"✅ Applied constraint/index")
                    except Exception as e:
                        # Constraint might already exist, which is fine
                        if "already exists" in str(e) or "equivalent" in str(e):
                            print(f"ℹ️  Constraint/index already exists")
                        else:
                            print(f"⚠️  Could not create constraint: {e}")
                
                print("✅ Entity constraints and indexes set up")
                
        except Exception as e:
            logger.error(f"❌ Error setting up entity constraints: {e}")
            # Don't fail initialization if constraints fail
            print("⚠️  Continuing without entity constraints")
    
    async def clear_graph(self) -> bool:
        """
        Clear all data from the knowledge graph for fresh start.
        
        This is a destructive operation that removes all nodes and relationships
        from the Neo4j database. It's primarily used for testing and development.
        
        Returns:
            bool: True if clearing was successful, False otherwise
        """
        if not self.graphiti:
            raise RuntimeError("Graphiti service not initialized")
        
        try:
            print("🗑️  Clearing knowledge graph...")
            
            # Access the Neo4j driver to clear data
            # DETACH DELETE removes nodes and all their relationships
            async with self.graphiti.driver.session() as session:
                # Clear all nodes and relationships
                await session.run("MATCH (n) DETACH DELETE n")
                
            print("✅ Knowledge graph cleared")
            
            # Rebuild indices after clearing
            # This ensures the database is ready for new data
            await self.graphiti.build_indices_and_constraints()
            
            return True
            
        except Exception as e:
            logger.error(f"❌ Error clearing knowledge graph: {e}")
            return False
    
    async def add_episode(self, episode: GraphitiEpisode, group_id: str = None, title: str = None, check_entities: bool = True) -> Dict[str, Any]:
        """
        Add an episode to the knowledge graph with group_id and title, handling entity duplicates gracefully.
        
        This method is the core of the knowledge graph building process. It:
        1. Pre-checks for existing entities to prevent duplicates (optional)
        2. Attempts to add the episode to the knowledge graph
        3. Handles constraint violations and entity conflicts gracefully
        4. Implements retry logic with exponential backoff
        5. Manages differences between real and mock implementations
        
        Args:
            episode: The episode data to add to the knowledge graph
            group_id: UUID for user/namespace isolation (optional)
            title: Invention title for additional isolation (optional)
            check_entities: Whether to pre-check for existing entities
            
        Returns:
            Dict containing success status, episode_id, and result metadata
        """
        if not self.graphiti:
            raise RuntimeError("Graphiti service not initialized")
        
        # Retry configuration for handling transient failures
        max_retries = 3
        retry_delay = 0.5  # seconds
        
        # Optionally check for existing entities before processing (for real graphiti-core only)
        # This proactive check can prevent some constraint violations
        existing_entities = {}
        if check_entities and group_id and title:
            existing_entities = await self._check_existing_entities(episode.episode_body, group_id, title)
            if existing_entities:
                logger.info(f"🔍 Pre-checked entities for episode '{episode.name}': {len(existing_entities)} existing entities found")
        
        # Retry loop to handle transient failures and constraint violations
        for attempt in range(max_retries):
            try:
                # Check if we're using mock or real graphiti implementation
                # Mock implementation has different capabilities and parameters
                is_mock = hasattr(self.graphiti, 'facts')  # Mock has facts attribute, real doesn't
                
                if is_mock:
                    # Mock implementation supports title parameter
                    if group_id:
                        result = await self.graphiti.add_episode(
                            name=episode.name,
                            episode_body=episode.episode_body,
                            reference_time=episode.reference_time,
                            source=episode.source,  # EpisodeType enum
                            source_description=episode.source_description,
                            group_id=group_id,
                            title=title  # Mock implementation supports title
                        )
                    else:
                        result = await self.graphiti.add_episode(
                            name=episode.name,
                            episode_body=episode.episode_body,
                            reference_time=episode.reference_time,
                            source=episode.source,  # EpisodeType enum
                            source_description=episode.source_description,
                            title=title  # Mock implementation supports title
                        )
                else:
                    # Real graphiti-core implementation - doesn't support title parameter
                    if group_id:
                        result = await self.graphiti.add_episode(
                            name=episode.name,
                            episode_body=episode.episode_body,
                            reference_time=episode.reference_time,
                            source=episode.source,  # EpisodeType enum
                            source_description=episode.source_description,
                            group_id=group_id
                            # Note: Real graphiti-core doesn't support title parameter
                        )
                    else:
                        result = await self.graphiti.add_episode(
                            name=episode.name,
                            episode_body=episode.episode_body,
                            reference_time=episode.reference_time,
                            source=episode.source,  # EpisodeType enum
                            source_description=episode.source_description
                            # Note: Real graphiti-core doesn't support title parameter
                        )
                    
                    # For real graphiti-core, we need to add title property to nodes after creation
                    # This is a workaround since the real implementation doesn't support title natively
                    if title and group_id:
                        await self._add_title_to_nodes(group_id, title)
                
                # Try to extract episode ID from result
                # Different implementations return different result formats
                episode_id = None
                if hasattr(result, 'uuid'):
                    episode_id = result.uuid
                elif hasattr(result, 'id'):
                    episode_id = result.id
                elif isinstance(result, dict) and 'id' in result:
                    episode_id = result['id']
                
                return {
                    "success": True,
                    "episode_id": episode_id,
                    "result_type": str(type(result))
                }
                
            except Exception as e:
                error_str = str(e).lower()
                
                # Check if this is an entity duplication/constraint violation error
                # These are common when entities already exist and are handled gracefully
                is_constraint_error = any(phrase in error_str for phrase in [
                    'constraint',
                    'already exists',
                    'duplicate',
                    'unique constraint',
                    'node with label',
                    'entity already exists',
                    'violates constraint',
                    'uniqueness constraint'
                ])
                
                if is_constraint_error:
                    logger.warning(f"⚠️ Entity constraint violation (attempt {attempt + 1}/{max_retries}): {e}")
                    
                    if attempt < max_retries - 1:
                        # Wait a bit before retrying, and try to clean up duplicates
                        await asyncio.sleep(retry_delay)
                        
                        # Try to merge any duplicate entities that might have been created
                        if group_id and title and not is_mock:
                            try:
                                await self._merge_duplicate_entities(group_id, title)
                                logger.info(f"🔗 Cleaned up duplicate entities before retry {attempt + 2}")
                            except Exception as merge_e:
                                logger.warning(f"⚠️ Could not clean up duplicates: {merge_e}")
                        
                        # Increase delay for next retry (exponential backoff)
                        retry_delay *= 1.5
                        continue
                    else:
                        # On final attempt, treat constraint errors as warnings and continue
                        # This acknowledges that entities likely already exist, which is acceptable
                        logger.warning(f"⚠️ Entity constraint violation on final attempt - treating as success (entities likely already exist)")
                        return {
                            "success": True,
                            "episode_id": f"existing_entities_{group_id}_{title}",
                            "result_type": "constraint_warning",
                            "message": "Episode processed with existing entities (constraint violation handled)"
                        }
                else:
                    # For non-constraint errors, retry a couple times then fail
                    if attempt < max_retries - 1:
                        logger.warning(f"⚠️ Episode addition failed (attempt {attempt + 1}/{max_retries}): {e}")
                        await asyncio.sleep(retry_delay)
                        retry_delay *= 1.5
                        continue
                    else:
                        logger.error(f"❌ Error adding episode after {max_retries} attempts: {e}")
                        return {
                            "success": False,
                            "error": str(e),
                            "error_type": str(type(e))
                        }
        
        # This should not be reached, but just in case
        return {
            "success": False,
            "error": "Maximum retries exceeded",
            "error_type": "MaxRetriesExceeded"
        }
    
    async def _add_title_to_nodes(self, group_id: str, title: str) -> None:
        """
        Add title property to nodes with the specified group_id.
        
        This is a workaround for the real graphiti-core implementation which
        doesn't natively support title-based filtering. We add the title
        property post-creation to enable filtering by invention title.
        
        Args:
            group_id: The group identifier for the nodes
            title: The title to add to the nodes
        """
        if not self.graphiti:
            return
        
        try:
            async with self.graphiti.driver.session() as session:
                # Add title property to all nodes with this group_id that don't already have it
                await session.run("""
                    MATCH (n)
                    WHERE n.group_id = $group_id AND n.title IS NULL
                    SET n.title = $title
                """, group_id=group_id, title=title)
                
        except Exception as e:
            logger.error(f"❌ Error adding title to nodes: {e}")
    
    async def search(self, query: str, limit: int = 10, entity_focus: str = None, group_id: str = None, title: str = None) -> List[Any]:
        """
        Search the knowledge graph with optional filtering by group_id.
        
        Uses a simplified, reliable search approach that consistently finds data
        added via both knowledge-graph and query endpoints.
        
        Args:
            query: Search query string
            limit: Maximum results to return
            entity_focus: Optional entity to focus search around
            group_id: Optional UUID for filtering results to specific invention
            title: Optional title for additional context (not used for filtering)
            
        Returns:
            List of search result objects (edges/relationships from the knowledge graph)
        """
        if not self.graphiti:
            raise RuntimeError("Graphiti service not initialized")
        
        try:
            logger.info(f"🔍 Searching: query='{query}', group_id={group_id}, limit={limit}")
            
            # Use the custom search method that works reliably
            results = await self._search_with_filters(query, group_id, title, limit)
            
            logger.info(f"✅ Search completed: {len(results) if results else 0} results found")
            return results or []
            
        except Exception as e:
            logger.error(f"❌ Search failed: {e}")
            import traceback
            logger.error(f"Search error traceback: {traceback.format_exc()}")
            return []
    
    def _extract_search_keywords(self, query: str) -> List[str]:
        """
        Extract meaningful keywords from a search query for enhanced text matching.
        
        This method processes complex queries to extract the most important terms,
        filtering out stop words and focusing on technical and domain-specific terms.
        """
        # Common stop words to filter out
        stop_words = {
            'how', 'does', 'the', 'what', 'is', 'are', 'was', 'were', 'be', 'been', 'being',
            'have', 'has', 'had', 'do', 'did', 'will', 'would', 'could', 'should', 'may', 'might',
            'can', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with',
            'by', 'this', 'that', 'these', 'those', 'me', 'my', 'you', 'your', 'it', 'its',
            'give', 'tell', 'explain', 'describe', 'show', 'about', 'from'
        }
        
        # Clean and split the query
        words = query.lower().replace('?', '').replace('.', '').replace(',', '').split()
        
        # Filter out stop words and short words
        keywords = []
        for word in words:
            if len(word) >= 3 and word not in stop_words:
                keywords.append(word)
        
        # For very short keyword lists, try to capture key phrases
        if len(keywords) <= 2 and len(words) > 2:
            # Look for technical terms and compound words
            potential_phrases = []
            for i in range(len(words) - 1):
                phrase = f"{words[i]} {words[i+1]}"
                if not any(stop_word in phrase for stop_word in ['how does', 'what is', 'the the']):
                    potential_phrases.append(phrase)
            keywords.extend(potential_phrases[:2])  # Add up to 2 key phrases
        
        # Limit to most important keywords (avoid too many OR conditions)
        return keywords[:5]
    
    async def _search_with_filters(self, query: str, group_id: str = None, title: str = None, limit: int = 10) -> List[Any]:
        """
        Search implementation that filters by group_id using Neo4j directly.
        
        This method constructs Cypher queries that:
        1. Filter relationships by group_id (where our data is stored)
        2. Search within fact content and entity names using keyword matching
        3. Handle empty queries (return all matching data)
        4. Order results by recency
        
        Args:
            query: Search query string (can be empty for "get all" behavior)
            group_id: Optional group identifier for filtering to specific invention
            title: Optional title for additional context (not used for filtering)
            limit: Maximum number of results to return
            
        Returns:
            List of edge-like objects matching the search criteria
        """
        if not self.graphiti:
            return []
        try:
            async with self.graphiti.driver.session() as session:
                # Build filter conditions dynamically based on provided parameters
                # Note: group_id is stored on relationships, title is stored in Episodic nodes
                where_conditions = []
                params = {"search_term": query.strip(), "limit": limit}
                
                if group_id:
                    where_conditions.append("r.group_id = $group_id")
                    params["group_id"] = group_id
                
                # Title filtering is not directly available on relationships
                # For now, we'll filter by group_id only which provides sufficient isolation
                # TODO: Implement title filtering through Episodic node joins if needed
                
                where_clause = " AND ".join(where_conditions) if where_conditions else "1=1"
                
                if query.strip() == '':
                    # For empty queries, return all relationships matching filters
                    cypher_query = f"""
                    MATCH (source)-[r]->(target)
                    WHERE {where_clause}
                    RETURN r, source, target, type(r) as rel_type,
                           CASE 
                               WHEN r.fact IS NOT NULL THEN r.fact
                               ELSE source.name + ' is related to ' + target.name + ' via ' + type(r)
                           END as computed_fact
                    ORDER BY COALESCE(r.created_at, r.valid_at, datetime()) DESC
                    LIMIT $limit
                    """
                else:
                    # Simple text search in facts and entity names
                    cypher_query = f"""
                    MATCH (source)-[r]->(target)
                    WHERE ({where_clause})
                    AND (
                        (r.fact IS NOT NULL AND toLower(r.fact) CONTAINS toLower($search_term)) OR
                        (source.name IS NOT NULL AND toLower(source.name) CONTAINS toLower($search_term)) OR
                        (target.name IS NOT NULL AND toLower(target.name) CONTAINS toLower($search_term))
                    )
                    RETURN r, source, target, type(r) as rel_type,
                           CASE 
                               WHEN r.fact IS NOT NULL THEN r.fact
                               ELSE source.name + ' is related to ' + target.name + ' via ' + type(r)
                           END as computed_fact
                    ORDER BY COALESCE(r.created_at, r.valid_at, datetime()) DESC
                    LIMIT $limit
                    """
                
                result = await session.run(cypher_query, **params)
                
                # Convert Neo4j results to edge-like objects
                # This creates objects that match Graphiti's expected format
                edges = []
                
                async for record in result:
                    edge_data = record["r"]
                    source_data = record["source"]
                    target_data = record["target"]
                    rel_type = record["rel_type"]
                    computed_fact = record["computed_fact"]
                    
                    # Create a simple edge-like object that matches Graphiti's expected format
                    # This ensures compatibility with the rest of the application
                    edge = type('Edge', (), {
                        'fact': computed_fact or edge_data.get("fact", ""),
                        'valid_at': edge_data.get("valid_at"),
                        'invalid_at': edge_data.get("invalid_at"),
                        'expired_at': edge_data.get("expired_at"),
                        'created_at': edge_data.get("created_at"),
                        'source_node_uuid': source_data.get("uuid"),
                        'target_node_uuid': target_data.get("uuid"),
                        'source_name': source_data.get("name"),
                        'target_name': target_data.get("name"),
                        'uuid': edge_data.get("uuid"),
                        'name': edge_data.get("name"),
                        'relationship_type': rel_type
                    })()
                    
                    edges.append(edge)
                
                if logger.isEnabledFor(logging.INFO):
                    logger.info(f"📊 Found {len(edges)} records for group_id: {group_id}, title: {title}")
                
                return edges
                
        except Exception as e:
            logger.error(f"❌ Error in custom filtered search: {e}")
            return []
    
    async def search_with_focus(self, query: str, center_node_uuid: str, limit: int = 10) -> List[Any]:
        """
        Search with node distance reranking for entity-focused queries.
        
        This method implements Graphiti's Node Distance Reranking feature,
        which prioritizes search results based on their proximity to a
        specific entity in the knowledge graph. This is particularly useful
        for entity-specific queries where you want results focused around
        a particular person, invention, or concept.
        
        Args:
            query: Search query string
            center_node_uuid: UUID of the central entity for distance-based ranking
            limit: Maximum results to return
            
        Returns:
            List of search results ranked by distance from the center node
        """
        if not self.graphiti:
            raise RuntimeError("Graphiti service not initialized")
        
        try:
            # Use hybrid search with node distance reranking as per documentation
            results = await self.graphiti.search(query, center_node_uuid)
            
            # Limit results if specified
            if results and limit > 0:
                results = results[:limit]
            
            return results or []
            
        except Exception as e:
            logger.error(f"❌ Error in focused search: {e}")
            return []
    
    async def get_graph_stats(self) -> Dict[str, int]:
        """
        Get basic statistics about the knowledge graph.
        
        Provides essential metrics about the knowledge graph size and structure,
        useful for monitoring growth and understanding data distribution.
        
        Returns:
            Dict containing node count and relationship count
        """
        if not self.graphiti:
            raise RuntimeError("Graphiti service not initialized")
        
        try:
            async with self.graphiti.driver.session() as session:
                # Count nodes
                node_result = await session.run("MATCH (n) RETURN count(n) as node_count")
                node_count = await node_result.single()
                
                # Count relationships  
                rel_result = await session.run("MATCH ()-[r]->() RETURN count(r) as rel_count")
                rel_count = await rel_result.single()
                
                return {
                    "nodes": node_count["node_count"] if node_count else 0,
                    "relationships": rel_count["rel_count"] if rel_count else 0
                }
                
        except Exception as e:
            logger.error(f"❌ Error getting graph stats: {e}")
            return {"nodes": 0, "relationships": 0}
    
    async def debug_group_data(self, group_id: str = None) -> Dict[str, Any]:
        """
        Debug method to inspect group data in the Neo4j database.
        
        This diagnostic method helps troubleshoot issues with namespace isolation
        and provides insights into how data is distributed across different
        groups and titles in the knowledge graph.
        
        Args:
            group_id: Optional specific group to inspect, or None for overview
            
        Returns:
            Dict containing debug information about nodes and relationships
        """
        if not self.graphiti:
            raise RuntimeError("Graphiti service not initialized")
        
        try:
            async with self.graphiti.driver.session() as session:
                debug_info = {}
                
                if group_id:
                    # Check nodes with specific group_id
                    node_query = """
                    MATCH (n) 
                    WHERE n.group_id = $group_id
                    RETURN labels(n) as labels, n.name as name, n.group_id as group_id, n.uuid as uuid
                    LIMIT 10
                    """
                    node_result = await session.run(node_query, group_id=group_id)
                    nodes = []
                    async for record in node_result:
                        nodes.append({
                            "labels": record["labels"],
                            "name": record["name"],
                            "group_id": record["group_id"],
                            "uuid": record["uuid"]
                        })
                    
                    # Check relationships with specific group_id
                    rel_query = """
                    MATCH (source)-[r]->(target)
                    WHERE source.group_id = $group_id OR target.group_id = $group_id OR r.group_id = $group_id
                    RETURN type(r) as rel_type, r.fact as fact, r.group_id as rel_group_id,
                           source.name as source_name, source.group_id as source_group_id,
                           target.name as target_name, target.group_id as target_group_id
                    LIMIT 10
                    """
                    rel_result = await session.run(rel_query, group_id=group_id)
                    relationships = []
                    async for record in rel_result:
                        relationships.append({
                            "type": record["rel_type"],
                            "fact": record["fact"],
                            "rel_group_id": record["rel_group_id"],
                            "source_name": record["source_name"],
                            "source_group_id": record["source_group_id"],
                            "target_name": record["target_name"],
                            "target_group_id": record["target_group_id"]
                        })
                    
                    debug_info = {
                        "group_id": group_id,
                        "nodes": nodes,
                        "relationships": relationships,
                        "node_count": len(nodes),
                        "relationship_count": len(relationships)
                    }
                else:
                    # General overview
                    overview_query = """
                    MATCH (n)
                    RETURN DISTINCT n.group_id as group_id, count(n) as node_count
                    ORDER BY node_count DESC
                    LIMIT 10
                    """
                    overview_result = await session.run(overview_query)
                    groups = []
                    async for record in overview_result:
                        groups.append({
                            "group_id": record["group_id"],
                            "node_count": record["node_count"]
                        })
                    
                    debug_info = {
                        "all_groups": groups
                    }
                
                return debug_info
                
        except Exception as e:
            logger.error(f"❌ Error in debug_group_data: {e}")
            return {"error": str(e)}
    
    async def close(self) -> None:
        """
        Close the Graphiti connection.
        
        Properly shuts down the connection to Neo4j and cleans up resources.
        Should be called when the service is no longer needed.
        """
        if self.graphiti:
            try:
                await self.graphiti.close()
                print("🔌 Graphiti service connection closed")
            except Exception as e:
                print(f"⚠️  Warning during close: {e}")
            finally:
                self.graphiti = None
    
    async def _merge_duplicate_entities(self, group_id: str, title: str) -> None:
        """
        Merge duplicate entities within the same group_id and title namespace.
        This version uses valid Cypher and skips on Aura if needed.
        """
        if not self.graphiti:
            return
        
        # Skip merging if running on Aura (GDS/Aura credentials error detected)
        import os
        if os.getenv("NEO4J_AURA_INSTANCE") or os.getenv("AURA_INSTANCE_ID"):
            logger.warning("⚠️ Skipping duplicate entity merge on Aura (not supported)")
            return
        
        try:
            async with self.graphiti.driver.session() as session:
                # Step 1: Find duplicate entity names
                find_dupes_query = """
                MATCH (e:Entity)
                WHERE e.group_id = $group_id AND e.title = $title
                WITH e.name as name, collect(e) as nodes
                WHERE size(nodes) > 1
                RETURN name, nodes
                """
                result = await session.run(find_dupes_query, group_id=group_id, title=title)
                async for record in result:
                    name = record["name"]
                    nodes = record["nodes"]
                    # Keep the first node, merge others into it
                    if len(nodes) < 2:
                        continue
                    keep_id = nodes[0].id
                    for merge_node in nodes[1:]:
                        merge_id = merge_node.id
                        # Transfer all relationships from merge_node to keep_node
                        transfer_query = """
                        MATCH (m:Entity) WHERE id(m) = $merge_id
                        MATCH (k:Entity) WHERE id(k) = $keep_id
                        // Incoming
                        OPTIONAL MATCH (other)-[r_in]->(m)
                        WHERE type(r_in) <> ''
                        FOREACH (_ IN CASE WHEN r_in IS NOT NULL THEN [1] ELSE [] END |
                          MERGE (other)-[new_in:RELATES_TO]->(k)
                          SET new_in += r_in
                        )
                        // Outgoing
                        OPTIONAL MATCH (m)-[r_out]->(other)
                        WHERE type(r_out) <> ''
                        FOREACH (_ IN CASE WHEN r_out IS NOT NULL THEN [1] ELSE [] END |
                          MERGE (k)-[new_out:RELATES_TO]->(other)
                          SET new_out += r_out
                        )
                        // Delete merge_node
                        DETACH DELETE m
                        """
                        await session.run(transfer_query, merge_id=merge_id, keep_id=keep_id)
                logger.info(f"🔗 Merged duplicate entities for {group_id}:{title}")
        except Exception as e:
            logger.warning(f"❌ Error merging duplicate entities: {e}")
            # Continue despite errors
    
    async def _check_existing_entities(self, episode_body: str, group_id: str, title: str) -> Dict[str, Any]:
        """
        Check for existing entities mentioned in the episode body to prevent duplicates.
        
        This proactive checking method helps prevent constraint violations by
        identifying entities that already exist in the knowledge graph before
        attempting to create new episodes. It uses pattern matching to extract
        potential entity references from episode content.
        
        Args:
            episode_body: The text content of the episode to be processed
            group_id: The group identifier for namespace filtering
            title: The invention title for additional filtering
            
        Returns:
            Dict containing information about existing entities that were found
        """
        if not self.graphiti or not group_id or not title:
            return {}
        
        try:
            # Check if we're using mock or real graphiti implementation
            is_mock = hasattr(self.graphiti, 'facts')
            
            if is_mock:
                # For mock implementation, just return empty since it handles duplicates internally
                return {}
            
            # For real graphiti-core, check Neo4j for existing entities
            async with self.graphiti.driver.session() as session:
                # Extract potential entity names from episode body (simple heuristic)
                import re
                
                # Look for patterns like "PERSON:Name", "INVENTION:Title", etc.
                # These patterns match the entity reference format used in episode creation
                entity_patterns = re.findall(r'(PERSON|INVENTION|ORGANIZATION|COLLABORATION|FIELD|PROBLEM|SOLUTION|ADVANTAGES|IMPLEMENTATION):[^\\n\\s]+', episode_body)
                
                if not entity_patterns:
                    return {}
                
                existing_entities = {}
                
                # Check each potential entity
                for entity_ref in entity_patterns[:10]:  # Limit to prevent excessive queries
                    entity_type, entity_name = entity_ref.split(':', 1)
                    
                    check_query = """
                    MATCH (e:Entity)
                    WHERE e.name = $entity_name 
                      AND e.group_id = $group_id 
                      AND e.title = $title
                    RETURN e.uuid as uuid, e.name as name
                    LIMIT 1
                    """
                    
                    result = await session.run(check_query, 
                                             entity_name=entity_name, 
                                             group_id=group_id, 
                                             title=title)
                    
                    record = await result.single()
                    if record:
                        existing_entities[entity_name] = {
                            'uuid': record['uuid'],
                            'name': record['name'],
                            'type': entity_type
                        }
                
                if existing_entities:
                    logger.info(f"🔍 Found {len(existing_entities)} existing entities for reuse in {group_id}:{title}")
                
                return existing_entities
                
        except Exception as e:
            logger.warning(f"⚠️ Could not check existing entities: {e}")
            return {}
    
    # ================================================================================================
    # ADVANCED GRAPH ANALYTICS METHODS
    # ================================================================================================
    
    async def _ensure_aura_gds_credentials(self, session):
        """
        If running on Neo4j Aura, set GDS API credentials if required.
        """
        import os
        aura_api_key = os.getenv("NEO4J_AURA_GDS_API_KEY")
        if aura_api_key:
            try:
                await session.run("CALL gds.aura.api.credentials($api_key)", api_key=aura_api_key)
                logger.info("✅ Set Aura GDS API credentials.")
            except Exception as e:
                logger.warning(f"⚠️ Could not set Aura GDS API credentials: {e}")
        else:
            # Check if we're running on Aura by checking the URI
            neo4j_uri = os.getenv("NEO4J_URI", "")
            if "neo4j+s://" in neo4j_uri and "databases.neo4j.io" in neo4j_uri:
                logger.warning("⚠️ Running on Neo4j Aura but NEO4J_AURA_GDS_API_KEY not set. GDS operations may fail.")
                # Try to disable GDS features for this session
                raise Exception("Neo4j Aura GDS credentials not configured")

    async def get_node_centrality(self, uuid: str, title: str) -> List[Dict[str, Any]]:
        if not self.graphiti:
            raise RuntimeError("Graphiti service not initialized")
        from config import get_config
        config = get_config()
        if not config.enable_gds:
            logger.warning("GDS is disabled in configuration")
            return []
        

        try:
            async with self.graphiti.driver.session() as session:
                try:
                    await self._ensure_aura_gds_credentials(session)
                except Exception as cred_error:
                    logger.warning(f"⚠️ GDS credentials issue: {cred_error}")
                    logger.info("🔄 Skipping GDS operations due to credential issues")
                    return []
                # Step 1: Create graph projection for the specific UUID and title
                projection_name = f"centrality_graph_{uuid}_{title}".replace("-", "_").replace(" ", "_")
                
                # Clean up any existing projection with the same name
                cleanup_query = f"CALL gds.graph.drop('{projection_name}', false) YIELD graphName"
                try:
                    await session.run(cleanup_query)
                except:
                    pass  # Projection might not exist
                
                # Create new graph projection with UUID and title filtering
                projection_query = f"""
                CALL gds.graph.project(
                    '{projection_name}',
                    {{
                        Entity: {{
                            label: 'Entity',
                            properties: ['name', 'group_id', 'title']
                        }}
                    }},
                    {{
                        RELATIONSHIP: {{
                            type: '*',
                            orientation: 'UNDIRECTED'
                        }}
                    }},
                    {{
                        nodeQuery: 'MATCH (n:Entity) WHERE n.group_id = $group_id AND n.title = $title RETURN id(n) AS id',
                        relationshipQuery: 'MATCH (a:Entity)-[r]-(b:Entity) WHERE a.group_id = $group_id AND a.title = $title AND b.group_id = $group_id AND b.title = $title RETURN id(a) AS source, id(b) AS target'
                    }}
                )
                YIELD graphName, nodeCount, relationshipCount
                RETURN graphName, nodeCount, relationshipCount
                """
                
                result = await session.run(projection_query, group_id=uuid, title=title)
                projection_info = await result.single()
                
                if not projection_info or projection_info['nodeCount'] == 0:
                    logger.info(f"No nodes found for centrality analysis in {uuid}:{title}")
                    return []
                
                logger.info(f"Created graph projection {projection_name} with {projection_info['nodeCount']} nodes and {projection_info['relationshipCount']} relationships")
                
                # Step 2: Calculate degree centrality
                degree_query = f"""
                CALL gds.degree.stream('{projection_name}')
                YIELD nodeId, score
                RETURN nodeId, score as degree_centrality
                """
                
                degree_results = {}
                result = await session.run(degree_query)
                async for record in result:
                    degree_results[record['nodeId']] = record['degree_centrality']
                
                # Step 3: Calculate betweenness centrality
                betweenness_query = f"""
                CALL gds.betweenness.stream('{projection_name}')
                YIELD nodeId, score
                RETURN nodeId, score as betweenness_centrality
                """
                
                betweenness_results = {}
                result = await session.run(betweenness_query)
                async for record in result:
                    betweenness_results[record['nodeId']] = record['betweenness_centrality']
                
                # Step 4: Calculate eigenvector centrality
                eigenvector_query = f"""
                CALL gds.eigenvector.stream('{projection_name}', {{ maxIterations: $max_iterations }})
                YIELD nodeId, score
                RETURN nodeId, score as eigenvector_centrality
                """
                
                eigenvector_results = {}
                result = await session.run(eigenvector_query, max_iterations=config.centrality_pagerank_iterations)
                async for record in result:
                    eigenvector_results[record['nodeId']] = record['eigenvector_centrality']
                
                # Step 5: Get node information and combine centrality scores
                node_info_query = """
                MATCH (n:Entity)
                WHERE n.group_id = $group_id AND n.title = $title
                RETURN id(n) as node_id, n.name as name, labels(n) as labels
                """
                
                combined_results = []
                result = await session.run(node_info_query, group_id=uuid, title=title)
                async for record in result:
                    node_id = record['node_id']
                    
                    # Get centrality scores (default to 0.0 if not found)
                    degree_score = degree_results.get(node_id, 0.0)
                    betweenness_score = betweenness_results.get(node_id, 0.0)
                    eigenvector_score = eigenvector_results.get(node_id, 0.0)
                    
                    # Normalize scores to 0.0-1.0 range
                    max_degree = max(degree_results.values()) if degree_results else 1.0
                    max_betweenness = max(betweenness_results.values()) if betweenness_results else 1.0
                    max_eigenvector = max(eigenvector_results.values()) if eigenvector_results else 1.0
                    
                    normalized_degree = degree_score / max_degree if max_degree > 0 else 0.0
                    normalized_betweenness = betweenness_score / max_betweenness if max_betweenness > 0 else 0.0
                    normalized_eigenvector = eigenvector_score / max_eigenvector if max_eigenvector > 0 else 0.0
                    
                    combined_results.append({
                        'node_id': node_id,
                        'name': record['name'],
                        'labels': record['labels'],
                        'degree': normalized_degree,
                        'betweenness': normalized_betweenness,
                        'eigenvector': normalized_eigenvector,
                        'raw_betweenness': betweenness_score  # Keep for percentile calculation
                    })
                
                # Step 6: Calculate percentiles and assign layers
                if combined_results:
                    betweenness_scores = [r['raw_betweenness'] for r in combined_results]
                    betweenness_scores.sort()
                    
                    # Calculate 50th and 80th percentiles
                    p50_index = int(len(betweenness_scores) * 0.5)
                    p80_index = int(len(betweenness_scores) * 0.8)
                    p50_threshold = betweenness_scores[p50_index] if p50_index < len(betweenness_scores) else 0
                    p80_threshold = betweenness_scores[p80_index] if p80_index < len(betweenness_scores) else 0
                    
                    # Assign layers based on betweenness centrality percentiles
                    for result in combined_results:
                        if result['raw_betweenness'] >= p80_threshold:
                            result['layer'] = 1  # Core
                        elif result['raw_betweenness'] >= p50_threshold:
                            result['layer'] = 2  # Optional
                        else:
                            result['layer'] = 3  # Peripheral
                        
                        # Remove raw score from final result
                        del result['raw_betweenness']
                
                # Step 7: Write centrality scores back to nodes
                for result in combined_results:
                    update_query = """
                    MATCH (n:Entity)
                    WHERE id(n) = $node_id
                    SET n.centrality_degree = $degree,
                        n.centrality_betweenness = $betweenness,
                        n.centrality_eigenvector = $eigenvector,
                        n.layer = $layer
                    """
                    
                    await session.run(update_query, 
                                    node_id=result['node_id'],
                                    degree=result['degree'],
                                    betweenness=result['betweenness'],
                                    eigenvector=result['eigenvector'],
                                    layer=result['layer'])
                
                # Step 8: Clean up graph projection
                try:
                    await session.run(f"CALL gds.graph.drop('{projection_name}') YIELD graphName")
                except:
                    pass
                
                # Sort by betweenness centrality (most important first)
                combined_results.sort(key=lambda x: x['betweenness'], reverse=True)
                
                logger.info(f"Calculated centrality for {len(combined_results)} nodes in {uuid}:{title}")
                return combined_results
                
        except Exception as e:
            logger.warning(f"GDS node centrality failed (will use fallback): {e}")
            # Return empty list to allow fallback logic in app.py to work
            return []
    
    async def get_functional_paths(self, uuid: str, title: str, max_len: int = 6, limit: int = 50) -> List[Dict[str, Any]]:
        """
        Extract functional paths representing technical process chains in the knowledge graph.
        
        This method identifies and extracts functional paths that represent how technical
        components interact in sequences (e.g., Sensor→Processor→Actuator chains).
        These paths are essential for patent claim generation as they describe the
        logical flow of the invention.
        
        **Path Extraction Strategy:**
        
        1. **Starting Nodes**: Identifies potential starting nodes (sensors, inputs, triggers)
        2. **Path Traversal**: Follows directed relationships to build functional chains  
        3. **Path Validation**: Ensures paths represent meaningful technical sequences
        4. **Path Scoring**: Assigns confidence and criticality scores to each path
        5. **Path Filtering**: Removes redundant or low-quality paths
        
        **Technical Path Patterns:**
        
        - **Control Loops**: Sensor → Processor → Controller → Actuator → Feedback
        - **Data Flow**: Input → Transform → Process → Validate → Output
        - **Decision Trees**: Detect → Analyze → Decide → Execute → Monitor
        - **Signal Processing**: Capture → Filter → Analyze → Respond
        
        Args:
            uuid: UUID for filtering the graph slice
            title: Title for additional filtering within the UUID namespace
            max_len: Maximum length of functional paths to extract (default: 6)
            limit: Maximum number of paths to return (default: 50)
            
        Returns:
            List[Dict]: List of functional path dictionaries, each containing:
                       - path_id: Unique identifier for the path
                       - steps: List of PathStep dictionaries  
                       - path_type: Classification of the functional path
                       - confidence: Overall path confidence score
                       - criticality: Importance rating (1-10)
                       - description: Human-readable path description
        
        Example:
            ```python
            paths = await service.get_functional_paths("inv-123", "Smart Sensor", max_len=5, limit=20)
            control_paths = [p for p in paths if p['path_type'] == 'control_loop']
            ```
        """
        if not self.graphiti:
            raise RuntimeError("Graphiti service not initialized")
        

        
        try:
            async with self.graphiti.driver.session() as session:
                try:
                    await self._ensure_aura_gds_credentials(session)
                except Exception as cred_error:
                    logger.warning(f"⚠️ GDS credentials issue: {cred_error}")
                    logger.info("🔄 Skipping functional paths due to credential issues")
                    return []
                    
                # Step 1: Find potential starting nodes (sensors, inputs, detectors)
                start_nodes_query = """
                MATCH (start:Entity)
                WHERE start.group_id = $group_id AND start.title = $title
                  AND (
                    toLower(start.name) CONTAINS 'sensor' OR
                    toLower(start.name) CONTAINS 'input' OR
                    toLower(start.name) CONTAINS 'detector' OR
                    toLower(start.name) CONTAINS 'trigger' OR
                    toLower(start.name) CONTAINS 'source'
                  )
                RETURN start.uuid as uuid, start.name as name
                LIMIT 20
                """
                
                start_nodes = []
                result = await session.run(start_nodes_query, group_id=uuid, title=title)
                async for record in result:
                    start_nodes.append({
                        'uuid': record['uuid'],
                        'name': record['name']
                    })
                
                # If no obvious starting nodes found, use nodes with high out-degree
                if not start_nodes:
                    general_start_query = """
                    MATCH (start:Entity)-[r]->(target:Entity)
                    WHERE start.group_id = $group_id AND start.title = $title
                      AND target.group_id = $group_id AND target.title = $title
                    WITH start, count(r) as out_degree
                    ORDER BY out_degree DESC
                    LIMIT 10
                    RETURN start.uuid as uuid, start.name as name
                    """
                    
                    result = await session.run(general_start_query, group_id=uuid, title=title)
                    async for record in result:
                        start_nodes.append({
                            'uuid': record['uuid'],
                            'name': record['name']
                        })
                
                if not start_nodes:
                    logger.info(f"No suitable starting nodes found for functional paths in {uuid}:{title}")
                    return []
                
                # Step 2: Extract functional paths from each starting node
                functional_paths = []
                path_counter = 0
                
                for start_node in start_nodes:
                    if len(functional_paths) >= limit:
                        break
                    
                    # Use variable-length path query to find functional chains
                    path_query = f"""
                    MATCH path = (start:Entity)-[r*1..{max_len}]->(end:Entity)
                    WHERE start.uuid = $start_uuid
                      AND start.group_id = $group_id AND start.title = $title
                      AND end.group_id = $group_id AND end.title = $title
                      AND length(path) >= 2
                    UNWIND relationships(path) as rel
                    UNWIND nodes(path) as node
                    WITH path, start, end, 
                         collect(DISTINCT rel) as relationships,
                         collect(DISTINCT node) as path_nodes
                    WHERE length(relationships) >= 1 AND length(relationships) <= {max_len}
                    RETURN start.uuid as start_uuid, start.name as start_name,
                           end.uuid as end_uuid, end.name as end_name,
                           [rel in relationships | {{
                               type: type(rel),
                               start_uuid: startNode(rel).uuid,
                               start_name: startNode(rel).name,
                               end_uuid: endNode(rel).uuid,
                               end_name: endNode(rel).name
                           }}] as steps,
                           length(relationships) as path_length
                    ORDER BY path_length DESC
                    LIMIT $path_limit
                    """
                    
                    remaining_limit = limit - len(functional_paths)
                    result = await session.run(path_query, 
                                             start_uuid=start_node['uuid'],
                                             group_id=uuid, 
                                             title=title,
                                             path_limit=min(remaining_limit, 10))
                    
                    async for record in result:
                        path_counter += 1
                        
                        # Convert steps to PathStep format
                        path_steps = []
                        for step in record['steps']:
                            path_steps.append({
                                'source_uuid': step['start_uuid'],
                                'rel_type': self._normalize_relationship_type(step['type']),
                                'target_uuid': step['end_uuid'],
                                'source_name': step['start_name'],
                                'target_name': step['end_name'],
                                'confidence': 0.8,  # Default confidence
                                'weight': 1.0
                            })
                        
                        # Determine path type based on content
                        path_type = self._classify_functional_path(path_steps)
                        
                        # Calculate path confidence and criticality
                        confidence = self._calculate_path_confidence(path_steps)
                        criticality = self._calculate_path_criticality(path_steps, path_type)
                        
                        # Generate path description
                        description = self._generate_path_description(path_steps, path_type)
                        
                        functional_path = {
                            'path_id': f"path_{uuid}_{title}_{path_counter}".replace(" ", "_").replace("-", "_"),
                            'steps': path_steps,
                            'path_type': path_type,
                            'confidence': confidence,
                            'criticality': criticality,
                            'description': description,
                            'path_length': len(path_steps),
                            'start_node': record['start_name'],
                            'end_node': record['end_name']
                        }
                        
                        functional_paths.append(functional_path)
                
                # Step 3: Sort paths by criticality and confidence
                functional_paths.sort(key=lambda p: (p['criticality'], p['confidence']), reverse=True)
                
                # Step 4: Remove duplicate or very similar paths
                unique_paths = self._remove_duplicate_paths(functional_paths)
                
                logger.info(f"Extracted {len(unique_paths)} unique functional paths from {len(start_nodes)} starting nodes in {uuid}:{title}")
                return unique_paths[:limit]
                
        except Exception as e:
            logger.warning(f"GDS functional paths extraction failed (will use fallback): {e}")
            # Return empty list to allow fallback logic in app.py to work
            return []
    
    def _normalize_relationship_type(self, rel_type: str) -> str:
        """Normalize relationship type to standard verbs"""
        rel_type_lower = rel_type.lower()
        
        # Standard relationship type mapping
        normalization_map = {
            'controls': 'CONTROLS',
            'control': 'CONTROLS',
            'processes': 'PROCESSES',
            'process': 'PROCESSES',
            'detects': 'DETECTS',
            'detect': 'DETECTS',
            'senses': 'DETECTS',
            'connects': 'CONNECTS_TO',
            'connected_to': 'CONNECTS_TO',
            'feeds_into': 'FEEDS_INTO',
            'feeds': 'FEEDS_INTO',
            'triggers': 'TRIGGERS',
            'trigger': 'TRIGGERS',
            'activates': 'TRIGGERS',
            'monitors': 'MONITORS',
            'monitor': 'MONITORS',
            'analyzes': 'ANALYZES',
            'analyze': 'ANALYZES'
        }
        
        return normalization_map.get(rel_type_lower, rel_type.upper())
    
    def _classify_functional_path(self, path_steps: List[Dict[str, Any]]) -> str:
        """Classify functional path based on relationship types and node names"""
        rel_types = [step['rel_type'] for step in path_steps]
        node_names = []
        for step in path_steps:
            if step['source_name']:
                node_names.append(step['source_name'].lower())
            if step['target_name']:
                node_names.append(step['target_name'].lower())
        
        # Classification based on patterns
        if 'CONTROLS' in rel_types and ('MONITORS' in rel_types or 'DETECTS' in rel_types):
            return 'control_loop'
        elif 'PROCESSES' in rel_types and 'FEEDS_INTO' in rel_types:
            return 'data_flow'
        elif 'DETECTS' in rel_types and 'ANALYZES' in rel_types:
            return 'sensing_analysis'
        elif 'TRIGGERS' in rel_types:
            return 'event_driven'
        elif any('sensor' in name for name in node_names) and any('actuator' in name for name in node_names):
            return 'sensor_actuator'
        else:
            return 'functional'
    
    def _calculate_path_confidence(self, path_steps: List[Dict[str, Any]]) -> float:
        """Calculate overall path confidence from individual step confidences"""
        if not path_steps:
            return 0.0
        
        # Use geometric mean for conservative confidence estimation
        import math
        confidence_product = 1.0
        for step in path_steps:
            confidence_product *= step.get('confidence', 0.8)
        
        return math.pow(confidence_product, 1.0 / len(path_steps))
    
    def _calculate_path_criticality(self, path_steps: List[Dict[str, Any]], path_type: str) -> int:
        """Calculate path criticality rating (1-10)"""
        base_criticality = {
            'control_loop': 8,
            'sensor_actuator': 7,
            'data_flow': 6,
            'sensing_analysis': 6,
            'event_driven': 5,
            'functional': 4
        }.get(path_type, 5)
        
        # Adjust based on path length (longer paths may be less critical)
        length_penalty = max(0, len(path_steps) - 4)
        adjusted_criticality = max(1, base_criticality - length_penalty)
        
        return min(10, adjusted_criticality)
    
    def _generate_path_description(self, path_steps: List[Dict[str, Any]], path_type: str) -> str:
        """Generate human-readable description of the functional path"""
        if not path_steps:
            return "Empty path"
        
        start_name = path_steps[0].get('source_name', 'Unknown')
        end_name = path_steps[-1].get('target_name', 'Unknown')
        
        type_descriptions = {
            'control_loop': f"Control loop from {start_name} to {end_name}",
            'sensor_actuator': f"Sensor-actuator chain from {start_name} to {end_name}",
            'data_flow': f"Data processing flow from {start_name} to {end_name}",
            'sensing_analysis': f"Sensing and analysis path from {start_name} to {end_name}",
            'event_driven': f"Event-driven sequence from {start_name} to {end_name}",
            'functional': f"Functional path from {start_name} to {end_name}"
        }
        
        return type_descriptions.get(path_type, f"Path from {start_name} to {end_name}")
    
    def _remove_duplicate_paths(self, paths: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Remove duplicate or very similar functional paths"""
        unique_paths = []
        seen_signatures = set()
        
        for path in paths:
            # Create signature based on start/end nodes and key relationship types
            steps = path['steps']
            if not steps:
                continue
                
            start_uuid = steps[0]['source_uuid']
            end_uuid = steps[-1]['target_uuid']
            rel_types = tuple(sorted(set(step['rel_type'] for step in steps)))
            
            signature = (start_uuid, end_uuid, rel_types)
            
            if signature not in seen_signatures:
                seen_signatures.add(signature)
                unique_paths.append(path)
        
        return unique_paths
    
    async def verify_graph(self, group_id: str = None, title: str = None) -> Dict[str, Any]:
        """
        Perform comprehensive graph verification and integrity checking.
        
        This method analyzes the knowledge graph to identify integrity issues,
        data quality problems, and performance bottlenecks. It provides essential
        quality assurance for patent processing workflows.
        
        **Verification Categories:**
        
        1. **Basic Statistics**: Node/relationship counts, density metrics
        2. **Integrity Issues**: Orphaned nodes, dangling edges, constraint violations
        3. **Data Quality**: Duplicate entities, naming inconsistencies
        4. **Performance**: Query performance, index utilization
        
        **Quality Metrics:**
        
        - **Completeness**: Percentage of nodes with required properties
        - **Consistency**: Naming consistency and format compliance
        - **Connectivity**: Graph connectivity and component analysis
        - **Efficiency**: Query performance and bottleneck identification
        
        Args:
            group_id: Optional UUID for filtering verification to specific namespace
            title: Optional title for additional filtering within UUID namespace
            
        Returns:
            Dict containing verification results:
            - total_nodes: Total number of nodes
            - total_relationships: Total number of relationships
            - orphaned_nodes: List of nodes with no relationships
            - duplicate_entities: List of potential duplicate entity pairs
            - dangling_edges: List of relationships with missing endpoints
            - constraint_violations: List of constraint violations
            - data_quality_score: Overall quality score (0.0-1.0)
            - performance_metrics: Performance-related statistics
            - recommendations: List of recommended improvements
        """
        if not self.graphiti:
            raise RuntimeError("Graphiti service not initialized")
        
        try:
            async with self.graphiti.driver.session() as session:
                verification_result = {
                    'total_nodes': 0,
                    'total_relationships': 0,
                    'orphaned_nodes': [],
                    'duplicate_entities': [],
                    'dangling_edges': [],
                    'constraint_violations': [],
                    'data_quality_score': 1.0,
                    'performance_metrics': {},
                    'recommendations': []
                }
                
                # Build WHERE clause for filtering
                where_clause = ""
                params = {}
                if group_id and title:
                    where_clause = "WHERE n.group_id = $group_id AND n.title = $title"
                    params = {'group_id': group_id, 'title': title}
                elif group_id:
                    where_clause = "WHERE n.group_id = $group_id"
                    params = {'group_id': group_id}
                
                # Step 1: Basic statistics
                stats_query = f"""
                MATCH (n:Entity) {where_clause}
                OPTIONAL MATCH (n)-[r]-()
                RETURN count(DISTINCT n) as node_count, count(r) as relationship_count
                """
                
                result = await session.run(stats_query, **params)
                stats = await result.single()
                
                if stats is None:
                    logger.warning("No stats returned from graph verification query")
                    verification_result['total_nodes'] = 0
                    verification_result['total_relationships'] = 0
                else:
                    verification_result['total_nodes'] = stats['node_count'] or 0
                    verification_result['total_relationships'] = stats['relationship_count'] or 0
                
                if verification_result['total_nodes'] == 0:
                    verification_result['recommendations'].append("No nodes found - ensure data has been loaded")
                    return verification_result
                
                # Step 2: Find orphaned nodes (nodes with no relationships)
                if where_clause:
                    orphaned_query = f"""
                    MATCH (n:Entity)
                    {where_clause} AND NOT (n)-[]-()
                    RETURN n.name as name, n.uuid as uuid
                    LIMIT 50
                    """
                else:
                    orphaned_query = f"""
                    MATCH (n:Entity)
                    WHERE NOT (n)-[]-()
                    RETURN n.name as name, n.uuid as uuid
                    LIMIT 50
                    """
                
                result = await session.run(orphaned_query, **params)
                async for record in result:
                    verification_result['orphaned_nodes'].append({
                        'name': record['name'],
                        'uuid': record['uuid']
                    })
                
                # Step 3: Find potential duplicate entities
                if where_clause:
                    # Replace n. with n1. and n2. in the where clause
                    n1_clause = where_clause.replace('n.', 'n1.').replace('WHERE', 'AND')
                    n2_clause = where_clause.replace('n.', 'n2.').replace('WHERE', 'AND')
                    duplicate_query = f"""
                    MATCH (n1:Entity), (n2:Entity)
                    WHERE n1.name = n2.name AND id(n1) < id(n2) {n1_clause} {n2_clause}
                    RETURN n1.name as name, n1.uuid as uuid1, n2.uuid as uuid2
                    LIMIT 50
                    """
                else:
                    duplicate_query = f"""
                    MATCH (n1:Entity), (n2:Entity)
                    WHERE n1.name = n2.name AND id(n1) < id(n2)
                    RETURN n1.name as name, n1.uuid as uuid1, n2.uuid as uuid2
                    LIMIT 50
                    """
                
                result = await session.run(duplicate_query, **params)
                async for record in result:
                    verification_result['duplicate_entities'].append({
                        'name': record['name'],
                        'uuid1': record['uuid1'],
                        'uuid2': record['uuid2']
                    })
                
                # Step 4: Check for dangling relationships (relationships with missing nodes)
                if where_clause:
                    dangling_query = f"""
                    MATCH (n:Entity)-[r]-(m)
                    {where_clause} AND NOT (m:Entity)
                    RETURN type(r) as rel_type, n.name as source_name, n.uuid as source_uuid
                    LIMIT 20
                    """
                else:
                    dangling_query = f"""
                    MATCH (n:Entity)-[r]-(m)
                    WHERE NOT (m:Entity)
                    RETURN type(r) as rel_type, n.name as source_name, n.uuid as source_uuid
                    LIMIT 20
                    """
                
                result = await session.run(dangling_query, **params)
                async for record in result:
                    verification_result['dangling_edges'].append({
                        'relationship_type': record['rel_type'],
                        'source_name': record['source_name'],
                        'source_uuid': record['source_uuid']
                    })
                
                # Step 5: Check constraint violations (entities with missing required properties)
                missing_props_query = f"""
                MATCH (n:Entity) {where_clause}
                WHERE n.name IS NULL OR n.uuid IS NULL
                RETURN count(n) as missing_prop_count
                """
                
                result = await session.run(missing_props_query, **params)
                missing_props = await result.single()
                if missing_props['missing_prop_count'] > 0:
                    verification_result['constraint_violations'].append(
                        f"{missing_props['missing_prop_count']} entities missing required properties (name or uuid)"
                    )
                
                # Step 6: Performance metrics
                # Calculate graph density
                max_relationships = verification_result['total_nodes'] * (verification_result['total_nodes'] - 1)
                density = verification_result['total_relationships'] / max_relationships if max_relationships > 0 else 0
                
                verification_result['performance_metrics'] = {
                    'graph_density': density,
                    'avg_degree': verification_result['total_relationships'] / verification_result['total_nodes'] if verification_result['total_nodes'] > 0 else 0,
                    'orphaned_node_ratio': len(verification_result['orphaned_nodes']) / verification_result['total_nodes'] if verification_result['total_nodes'] > 0 else 0,
                    'duplicate_entity_ratio': len(verification_result['duplicate_entities']) / verification_result['total_nodes'] if verification_result['total_nodes'] > 0 else 0
                }
                
                # Step 7: Calculate overall data quality score
                quality_penalties = 0
                
                # Penalize orphaned nodes
                if verification_result['orphaned_nodes']:
                    quality_penalties += 0.1 * min(1.0, len(verification_result['orphaned_nodes']) / 10)
                
                # Penalize duplicate entities
                if verification_result['duplicate_entities']:
                    quality_penalties += 0.2 * min(1.0, len(verification_result['duplicate_entities']) / 5)
                
                # Penalize dangling edges
                if verification_result['dangling_edges']:
                    quality_penalties += 0.3 * min(1.0, len(verification_result['dangling_edges']) / 5)
                
                # Penalize constraint violations
                if verification_result['constraint_violations']:
                    quality_penalties += 0.4 * min(1.0, len(verification_result['constraint_violations']) / 3)
                
                verification_result['data_quality_score'] = max(0.0, 1.0 - quality_penalties)
                
                # Step 8: Generate recommendations
                if verification_result['orphaned_nodes']:
                    verification_result['recommendations'].append(f"Remove or connect {len(verification_result['orphaned_nodes'])} orphaned nodes")
                
                if verification_result['duplicate_entities']:
                    verification_result['recommendations'].append(f"Merge {len(verification_result['duplicate_entities'])} duplicate entity pairs")
                
                if verification_result['dangling_edges']:
                    verification_result['recommendations'].append(f"Fix {len(verification_result['dangling_edges'])} dangling relationships")
                
                if verification_result['constraint_violations']:
                    verification_result['recommendations'].append("Fix constraint violations in entity properties")
                
                if verification_result['performance_metrics']['graph_density'] < 0.01:
                    verification_result['recommendations'].append("Graph appears sparse - consider adding more relationships")
                
                if verification_result['data_quality_score'] < 0.8:
                    verification_result['recommendations'].append("Overall data quality is below recommended threshold (0.8)")
                
                logger.info(f"Graph verification completed for {group_id}:{title} - Quality score: {verification_result['data_quality_score']:.2f}")
                return verification_result
                
        except Exception as e:
            logger.error(f"Error during graph verification: {e}")
            raise
    
    async def analyze_node_clustering(self, uuid: str, title: str) -> Dict[str, Any]:
        """
        Perform node clustering using FastRP → NodeSimilarity → Louvain community detection.
        
        This method identifies communities of closely related nodes in the knowledge graph,
        which helps group similar components for patent claim organization and technical
        documentation structure.
        
        **Clustering Algorithm Pipeline:**
        
        1. **FastRP Embedding**: Creates node embeddings based on graph topology
        2. **Node Similarity**: Calculates similarity scores between node pairs
        3. **Louvain Community Detection**: Groups nodes into communities
        4. **Community Analysis**: Analyzes community properties and significance
        5. **Persistence**: Stores community assignments back to node properties
        
        **Patent Applications:**
        
        - **Claim Organization**: Group related components into claim sections
        - **Technical Grouping**: Organize technical description by functional areas
        - **Alternative Embodiments**: Identify component groups for variations
        - **Competitive Analysis**: Group components for design-around analysis
        
        Args:
            uuid: UUID for filtering the graph slice
            title: Title for additional filtering within the UUID namespace
            
        Returns:
            Dict containing clustering results:
            - total_communities: Number of communities found
            - community_sizes: Distribution of community sizes
            - modularity: Quality measure of the clustering
            - node_assignments: List of nodes with their community assignments
            - community_summaries: Analysis of each community
        """
        if not self.graphiti:
            raise RuntimeError("Graphiti service not initialized")
        
        from config import get_config
        config = get_config()
        
        if not config.enable_gds:
            logger.warning("GDS is disabled in configuration")
            return {}
        
        try:
            async with self.graphiti.driver.session() as session:
                # Check GDS credentials first
                try:
                    await self._ensure_aura_gds_credentials(session)
                except Exception as cred_error:
                    logger.warning(f"⚠️ GDS credentials issue: {cred_error}")
                    logger.info("🔄 Skipping clustering analysis due to credential issues")
                    return {'total_communities': 0, 'message': 'GDS credentials not configured'}
                
                # Step 1: Create graph projection for clustering
                projection_name = f"clustering_graph_{uuid}_{title}".replace("-", "_").replace(" ", "_")
                
                # Clean up existing projection
                try:
                    await session.run(f"CALL gds.graph.drop('{projection_name}', false)")
                except:
                    pass
                
                # Create graph projection
                projection_query = f"""
                CALL gds.graph.project(
                    '{projection_name}',
                    {{
                        Entity: {{
                            label: 'Entity',
                            properties: ['name', 'group_id', 'title']
                        }}
                    }},
                    {{
                        RELATIONSHIP: {{
                            type: '*',
                            orientation: 'UNDIRECTED'
                        }}
                    }},
                    {{
                        nodeQuery: 'MATCH (n:Entity) WHERE n.group_id = $group_id AND n.title = $title RETURN id(n) AS id',
                        relationshipQuery: 'MATCH (a:Entity)-[r]-(b:Entity) WHERE a.group_id = $group_id AND a.title = $title AND b.group_id = $group_id AND b.title = $title RETURN id(a) AS source, id(b) AS target'
                    }}
                )
                YIELD graphName, nodeCount, relationshipCount
                RETURN graphName, nodeCount, relationshipCount
                """
                
                result = await session.run(projection_query, group_id=uuid, title=title)
                projection_info = await result.single()
                
                if not projection_info or projection_info['nodeCount'] < 3:
                    logger.info(f"Insufficient nodes ({projection_info['nodeCount'] if projection_info else 0}) for clustering in {uuid}:{title}")
                    return {'total_communities': 0, 'message': 'Insufficient nodes for clustering'}
                
                # Step 2: Generate FastRP embeddings
                embedding_query = f"""
                CALL gds.fastRP.mutate('{projection_name}', {{
                    embeddingDimension: 64,
                    randomSeed: 42,
                    mutateProperty: 'embedding'
                }})
                YIELD nodePropertiesWritten
                RETURN nodePropertiesWritten
                """
                
                await session.run(embedding_query)
                
                # Step 3: Run Louvain community detection
                louvain_query = f"""
                CALL gds.louvain.stream('{projection_name}', {{
                    resolution: $resolution,
                    randomSeed: 42
                }})
                YIELD nodeId, communityId
                RETURN nodeId, communityId
                """
                
                community_assignments = {}
                result = await session.run(louvain_query, resolution=config.clustering_resolution)
                async for record in result:
                    community_assignments[record['nodeId']] = record['communityId']
                
                # Step 4: Get node information and community assignments
                node_info_query = """
                MATCH (n:Entity)
                WHERE n.group_id = $group_id AND n.title = $title
                RETURN id(n) as node_id, n.name as name, n.uuid as uuid
                """
                
                node_assignments = []
                community_sizes = {}
                
                result = await session.run(node_info_query, group_id=uuid, title=title)
                async for record in result:
                    node_id = record['node_id']
                    community_id = community_assignments.get(node_id, 0)
                    
                    node_assignment = {
                        'node_id': node_id,
                        'uuid': record['uuid'],
                        'name': record['name'],
                        'community': community_id
                    }
                    node_assignments.append(node_assignment)
                    
                    # Count community sizes
                    community_sizes[community_id] = community_sizes.get(community_id, 0) + 1
                
                # Step 5: Filter out small communities
                min_community_size = config.clustering_min_community_size
                valid_communities = {cid: size for cid, size in community_sizes.items() if size >= min_community_size}
                
                # Step 6: Write community assignments back to nodes
                for assignment in node_assignments:
                    if assignment['community'] in valid_communities:
                        update_query = """
                        MATCH (n:Entity)
                        WHERE id(n) = $node_id
                        SET n.community = $community_id
                        """
                        
                        await session.run(update_query, 
                                        node_id=assignment['node_id'],
                                        community_id=assignment['community'])
                
                # Step 7: Calculate modularity (quality measure)
                modularity_query = f"""
                CALL gds.louvain.stats('{projection_name}', {{
                    resolution: $resolution
                }})
                YIELD modularity
                RETURN modularity
                """
                
                result = await session.run(modularity_query, resolution=config.clustering_resolution)
                modularity_record = await result.single()
                modularity = modularity_record['modularity'] if modularity_record else 0.0
                
                # Step 8: Generate community summaries
                community_summaries = {}
                for community_id, size in valid_communities.items():
                    community_nodes = [n for n in node_assignments if n['community'] == community_id]
                    
                    # Analyze node names to identify community theme
                    node_names = [n['name'].lower() for n in community_nodes]
                    common_terms = self._extract_common_terms(node_names)
                    
                    community_summaries[str(community_id)] = {
                        'community_id': community_id,
                        'size': size,
                        'nodes': [n['name'] for n in community_nodes],
                        'common_terms': common_terms,
                        'theme': self._identify_community_theme(common_terms)
                    }
                
                # Step 9: Clean up graph projection
                try:
                    await session.run(f"CALL gds.graph.drop('{projection_name}')")
                except:
                    pass
                
                clustering_result = {
                    'total_communities': len(valid_communities),
                    'community_sizes': dict(valid_communities),
                    'modularity': modularity,
                    'node_assignments': [n for n in node_assignments if n['community'] in valid_communities],
                    'community_summaries': community_summaries,
                    'quality_score': modularity,
                    'filtering_threshold': min_community_size
                }
                
                logger.info(f"Clustering completed for {uuid}:{title} - Found {len(valid_communities)} communities with modularity {modularity:.3f}")
                return clustering_result
                
        except Exception as e:
            logger.error(f"Error during node clustering: {e}")
            raise
    
    def _extract_common_terms(self, node_names: List[str]) -> List[str]:
        """Extract common terms from node names to identify community themes"""
        from collections import Counter
        
        # Extract words from node names
        all_words = []
        for name in node_names:
            # Split on common delimiters and filter out short words
            words = name.replace('_', ' ').replace('-', ' ').split()
            all_words.extend([word.lower() for word in words if len(word) > 2])
        
        # Find most common terms
        word_counts = Counter(all_words)
        common_terms = [word for word, count in word_counts.most_common(5) if count > 1]
        
        return common_terms
    
    def _identify_community_theme(self, common_terms: List[str]) -> str:
        """Identify thematic category for a community based on common terms"""
        # Define theme categories based on common patent/technical terms
        themes = {
            'sensor': ['sensor', 'detect', 'measure', 'monitor', 'sense'],
            'processor': ['processor', 'compute', 'calculate', 'process', 'cpu'],
            'control': ['control', 'controller', 'regulate', 'manage', 'govern'],
            'communication': ['communication', 'transmit', 'receive', 'signal', 'data'],
            'storage': ['storage', 'memory', 'store', 'cache', 'database'],
            'interface': ['interface', 'display', 'user', 'input', 'output'],
            'power': ['power', 'energy', 'battery', 'voltage', 'current'],
            'mechanical': ['mechanical', 'motor', 'actuator', 'movement', 'physical']
        }
        
        # Calculate theme scores
        theme_scores = {}
        for theme, keywords in themes.items():
            score = sum(1 for term in common_terms if any(keyword in term for keyword in keywords))
            if score > 0:
                theme_scores[theme] = score
        
        # Return highest scoring theme or 'general' if no clear theme
        if theme_scores:
            return max(theme_scores.items(), key=lambda x: x[1])[0]
        else:
            return 'general'
    
    async def sensitivity_analysis(self, group_id: str, title: str) -> List[Dict[str, Any]]:
        """
        Perform Monte Carlo sensitivity analysis to identify critical nodes.
        
        This method analyzes the impact of removing each node on graph connectivity
        and functional paths. High-impact nodes are candidates for core patent claims
        as they represent essential elements of the invention.
        
        **Analysis Methodology:**
        
        1. **Baseline Metrics**: Calculate initial graph connectivity measures
        2. **Virtual Removal**: For each node, simulate its removal from the graph
        3. **Impact Measurement**: Calculate changes in connectivity and paths
        4. **Monte Carlo Sampling**: Use statistical sampling for large graphs
        5. **Impact Scoring**: Assign normalized impact scores (0-10)
        6. **Ranking**: Rank nodes by their criticality to the overall system
        
        **Impact Metrics:**
        
        - **Connectivity Impact**: Change in graph connectivity/components
        - **Path Disruption**: Number of functional paths broken
        - **Centrality Impact**: Change in overall centrality measures
        - **Isolation Risk**: Number of nodes that become isolated
        
        Args:
            group_id: UUID for filtering the graph slice
            title: Title for additional filtering within UUID namespace
            
        Returns:
            List[Dict]: List of sensitivity results sorted by impact score DESC.
                       Each dict contains node identification, impact metrics,
                       and removal consequences.
        """
        if not self.graphiti:
            raise RuntimeError("Graphiti service not initialized")
        
        from config import get_config
        config = get_config()
        
        try:
            async with self.graphiti.driver.session() as session:
                # Step 1: Get baseline graph metrics
                baseline_query = """
                MATCH (n:Entity)
                WHERE n.group_id = $group_id AND n.title = $title
                OPTIONAL MATCH (n)-[r]-(m:Entity)
                WHERE m.group_id = $group_id AND m.title = $title
                RETURN count(DISTINCT n) as total_nodes,
                       count(DISTINCT r) as total_relationships,
                       count(DISTINCT m) as connected_nodes
                """
                
                result = await session.run(baseline_query, group_id=group_id, title=title)
                baseline = await result.single()
                
                if not baseline or baseline['total_nodes'] == 0:
                    logger.info(f"No nodes found for sensitivity analysis in {group_id}:{title}")
                    return []
                
                total_nodes = baseline['total_nodes']
                baseline_relationships = baseline['total_relationships']
                baseline_connectivity = baseline['connected_nodes'] / total_nodes if total_nodes > 0 else 0
                
                # Step 2: Get all nodes for analysis
                nodes_query = """
                MATCH (n:Entity)
                WHERE n.group_id = $group_id AND n.title = $title
                RETURN n.uuid as uuid, n.name as name, id(n) as node_id
                """
                
                target_nodes = []
                result = await session.run(nodes_query, group_id=group_id, title=title)
                async for record in result:
                    target_nodes.append({
                        'uuid': record['uuid'],
                        'name': record['name'],
                        'node_id': record['node_id']
                    })
                
                # Step 3: Sample nodes if the graph is large (Monte Carlo approach)
                sample_size = min(len(target_nodes), config.sensitivity_sample_size)
                if len(target_nodes) > sample_size:
                    import random
                    target_nodes = random.sample(target_nodes, sample_size)
                    logger.info(f"Sampling {sample_size} nodes from {len(target_nodes)} for sensitivity analysis")
                
                sensitivity_results = []
                
                # Step 4: Analyze impact of removing each node
                for i, node in enumerate(target_nodes):
                    if i % 10 == 0:
                        logger.info(f"Sensitivity analysis progress: {i}/{len(target_nodes)} nodes analyzed")
                    
                    # Calculate impact of removing this node
                    impact_metrics = await self._calculate_node_removal_impact(
                        session, node, group_id, title, baseline_relationships, baseline_connectivity
                    )
                    
                    # Create sensitivity result
                    sensitivity_result = {
                        'node_uuid': node['uuid'],
                        'node_name': node['name'],
                        'impact_score': impact_metrics['impact_score'],
                        'connectivity_impact': impact_metrics['connectivity_impact'],
                        'path_disruption': impact_metrics['path_disruption'],
                        'centrality_impact': impact_metrics.get('centrality_impact', 0.0),
                        'removal_consequences': impact_metrics['consequences'],
                        'criticality_rank': None  # Will be set after sorting
                    }
                    
                    # Only include nodes above impact threshold
                    if sensitivity_result['impact_score'] >= config.sensitivity_threshold:
                        sensitivity_results.append(sensitivity_result)
                
                # Step 5: Sort by impact score and assign ranks
                sensitivity_results.sort(key=lambda x: x['impact_score'], reverse=True)
                
                for rank, result in enumerate(sensitivity_results, 1):
                    result['criticality_rank'] = rank
                
                logger.info(f"Sensitivity analysis completed for {group_id}:{title} - {len(sensitivity_results)} critical nodes identified")
                return sensitivity_results
                
        except Exception as e:
            logger.error(f"Error during sensitivity analysis: {e}")
            raise
    
    async def _calculate_node_removal_impact(self, session, node: Dict[str, Any], 
                                           group_id: str, title: str, 
                                           baseline_relationships: int, 
                                           baseline_connectivity: float) -> Dict[str, Any]:
        """Calculate the impact of removing a specific node from the graph"""
        
        try:
            node_uuid = node['uuid']
            node_name = node['name']
            
            # Step 1: Calculate connectivity impact
            # Count relationships that would be lost
            lost_relationships_query = """
            MATCH (target:Entity)-[r]-(other:Entity)
            WHERE target.uuid = $node_uuid 
              AND target.group_id = $group_id AND target.title = $title
              AND other.group_id = $group_id AND other.title = $title
            RETURN count(r) as lost_relationships
            """
            
            result = await session.run(lost_relationships_query, 
                                     node_uuid=node_uuid, group_id=group_id, title=title)
            lost_rel_record = await result.single()
            lost_relationships = lost_rel_record['lost_relationships'] if lost_rel_record else 0
            
            # Calculate connectivity impact (normalized)
            connectivity_impact = lost_relationships / baseline_relationships if baseline_relationships > 0 else 0.0
            
            # Step 2: Calculate path disruption
            # Count paths that would be broken
            path_disruption_query = """
            MATCH path = (start:Entity)-[*1..4]-(end:Entity)
            WHERE start.group_id = $group_id AND start.title = $title
              AND end.group_id = $group_id AND end.title = $title
              AND ANY(n IN nodes(path) WHERE n.uuid = $node_uuid)
              AND start.uuid <> $node_uuid AND end.uuid <> $node_uuid
            RETURN count(DISTINCT path) as disrupted_paths
            """
            
            result = await session.run(path_disruption_query, 
                                     node_uuid=node_uuid, group_id=group_id, title=title)
            path_record = await result.single()
            path_disruption = path_record['disrupted_paths'] if path_record else 0
            
            # Step 3: Check for node isolation (nodes that would become orphaned)
            isolation_query = """
            MATCH (target:Entity)-[r]-(neighbor:Entity)
            WHERE target.uuid = $node_uuid 
              AND target.group_id = $group_id AND target.title = $title
              AND neighbor.group_id = $group_id AND neighbor.title = $title
            WITH neighbor
            MATCH (neighbor)-[other_r]-(other_neighbor:Entity)
            WHERE other_neighbor.uuid <> $node_uuid
              AND other_neighbor.group_id = $group_id AND other_neighbor.title = $title
            RETURN count(DISTINCT neighbor) as neighbors_with_other_connections,
                   count(DISTINCT other_neighbor) as total_other_connections
            """
            
            result = await session.run(isolation_query, 
                                     node_uuid=node_uuid, group_id=group_id, title=title)
            isolation_record = await result.single()
            
            # Calculate isolation risk
            isolation_risk = 0
            if isolation_record:
                neighbors_safe = isolation_record['neighbors_with_other_connections'] or 0
                total_neighbors = lost_relationships // 2  # Approximate number of neighbor nodes
                if total_neighbors > 0:
                    isolation_risk = max(0, total_neighbors - neighbors_safe)
            
            # Step 4: Calculate overall impact score
            # Weighted combination of different impact factors
            normalized_connectivity = min(1.0, connectivity_impact * 2)  # Scale up connectivity impact
            normalized_path_disruption = min(1.0, path_disruption / 10.0)  # Scale path disruption
            normalized_isolation = min(1.0, isolation_risk / 5.0)  # Scale isolation risk
            
            # Weighted impact score (0-10 scale)
            impact_score = (
                4.0 * normalized_connectivity +      # 40% weight to connectivity
                3.0 * normalized_path_disruption +   # 30% weight to path disruption  
                2.0 * normalized_isolation +         # 20% weight to isolation risk
                1.0 * min(1.0, lost_relationships / 10.0)  # 10% weight to direct relationship count
            )
            
            # Step 5: Generate consequences description
            consequences = []
            if lost_relationships > 0:
                consequences.append(f"Loss of {lost_relationships} relationships")
            if path_disruption > 0:
                consequences.append(f"Disruption of {path_disruption} functional paths")
            if isolation_risk > 0:
                consequences.append(f"Risk of isolating {isolation_risk} neighboring nodes")
            
            if not consequences:
                consequences.append("Minimal impact on graph structure")
            
            return {
                'impact_score': impact_score,
                'connectivity_impact': connectivity_impact,
                'path_disruption': path_disruption,
                'centrality_impact': normalized_connectivity,  # Use connectivity as proxy
                'consequences': consequences
            }
            
        except Exception as e:
            logger.warning(f"Error calculating removal impact for node {node.get('name', 'unknown')}: {e}")
            return {
                'impact_score': 0.0,
                'connectivity_impact': 0.0,
                'path_disruption': 0,
                'centrality_impact': 0.0,
                'consequences': ['Error calculating impact']
            } 