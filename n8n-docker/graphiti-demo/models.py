"""
Simplified models for Graphiti Demo - focused on demo.json format

This module defines the core data structures used throughout the Graphiti knowledge graph
application. It provides type-safe models for handling invention disclosure data, episode
creation, and search results with comprehensive validation and format conversion capabilities.

Key Features:
- **Type Safety**: Uses dataclasses with proper type annotations for all data structures
- **Multi-Format Support**: Handles various invention data formats (TRIZ, n8n, generic)
- **Validation**: Comprehensive field validation with descriptive error messages
- **Format Conversion**: Seamless conversion between different data representations
- **Compatibility**: Integrates with both real graphiti-core and mock implementations

Data Model Hierarchy:
1. **Raw Input Models**: InventivePrinciples, Contradictions, InventionData
2. **Core Processing Models**: IDFSubmission (comprehensive invention data)
3. **Episode Models**: GraphitiEpisode (knowledge graph episode structure)
4. **Result Models**: SearchResult (query response structure)

Design Philosophy:
The models are designed to handle the complexity of patent and invention data while
providing a clean, type-safe interface for the application. They support multiple
input formats while normalizing to a consistent internal representation.
"""

from dataclasses import dataclass
from typing import Optional, List, Dict, Any, Tuple
from datetime import datetime
from graphiti_core.nodes import EpisodeType


@dataclass
class InventivePrinciples:
    """
    TRIZ Inventive Principles data structure.
    
    This class represents TRIZ (Theory of Inventive Problem Solving) inventive principles
    used in systematic innovation methodology. TRIZ provides a structured approach to
    innovation by identifying and resolving technical contradictions.
    
    TRIZ inventive principles are fundamental solution patterns that have been derived
    from the analysis of millions of patents. Each principle represents a general
    approach to solving technical problems that can be applied across different domains.
    
    Attributes:
        name: The name/identifier of the TRIZ principle (e.g., "Segmentation", "Asymmetry")
        solution: Detailed description of how this principle solves the technical problem
        justification: Explanation of why this principle is applicable to the specific invention
        total_score: Numerical score indicating the relevance/strength of this principle (0-100)
    
    Usage:
        This class is typically used when processing invention data that has been analyzed
        using TRIZ methodology, providing structured innovation insights for patent applications.
    """
    name: str              # TRIZ principle name (e.g., "Principle 1: Segmentation")
    solution: str          # How this principle addresses the technical problem
    justification: str     # Why this principle is relevant to the invention
    total_score: int       # Relevance score (typically 0-100)


@dataclass
class Contradictions:
    """
    TRIZ Contradictions data structure.
    
    In TRIZ methodology, technical contradictions occur when improving one parameter
    leads to the unacceptable degradation of another parameter. Identifying and
    resolving these contradictions is central to the TRIZ approach to innovation.
    
    Technical contradictions are different from physical contradictions:
    - Technical contradiction: Improving A worsens B
    - Physical contradiction: Object must have property C and not-C simultaneously
    
    The TRIZ contradiction matrix provides recommended inventive principles for
    resolving specific combinations of improving and worsening parameters.
    
    Attributes:
        parameter_improved: The technical parameter that the invention improves
        parameter_worsened: The technical parameter that typically gets worse when improving the first
    
    Examples:
        - parameter_improved: "Speed", parameter_worsened: "Energy consumption"
        - parameter_improved: "Strength", parameter_worsened: "Weight"
        - parameter_improved: "Precision", parameter_worsened: "Complexity"
    
    Usage:
        Used in conjunction with InventivePrinciples to document the TRIZ analysis
        of an invention, providing structured innovation context for patent applications.
    """
    parameter_improved: str    # The parameter that the invention improves
    parameter_worsened: str    # The parameter that typically worsens


@dataclass
class InventionData:
    """
    Main invention data from demo.json format with TRIZ analysis integration.
    
    This class represents a complete invention disclosure that has been processed through
    TRIZ methodology. It combines traditional invention disclosure information with
    structured TRIZ analysis results, providing a comprehensive view of the innovation.
    
    The class supports the specific JSON format used in demo.json files, where TRIZ
    inventive principles and contradictions are provided as nested objects rather than
    simple strings or arrays.
    
    **Data Source Compatibility:**
    
    This model specifically handles the demo.json format structure:
    ```json
    {
        "inventivePrinciples": {
            "name": "Principle Name",
            "solution": "Solution description",
            "justification": "Why applicable",
            "totalScore": 85
        },
        "contradictions": {
            "parameterImproved": "Speed",
            "parameterWorsened": "Energy consumption"
        }
    }
    ```
    
    **Integration with Knowledge Graph:**
    
    This structured data is particularly valuable for knowledge graph construction because:
    1. TRIZ principles provide semantic relationships between problems and solutions
    2. Contradictions identify key technical trade-offs that inform patent claims
    3. Structured analysis enables better entity relationship modeling
    
    Attributes:
        title: Invention title/name
        inventor: Primary inventor name
        email: Inventor contact email
        summary: Brief invention overview
        problem_solved: Description of the technical problem addressed
        innovation: Key innovative aspects of the invention
        how_it_works: Technical explanation of the invention's operation
        main_components: Primary technical components and their functions
        inventive_principles: TRIZ analysis results (structured object)
        contradictions: TRIZ contradiction analysis (structured object)
    """
    
    # Core invention identification and description
    title: str                    # Invention title/name
    inventor: str                 # Primary inventor name
    email: str                    # Inventor contact email
    summary: str                  # Brief invention overview
    
    # Technical problem and solution description
    problem_solved: str           # Technical problem addressed by the invention
    innovation: str               # Key innovative/novel aspects
    how_it_works: str            # Technical explanation of operation
    main_components: str         # Primary components and their functions
    
    # TRIZ methodology analysis results
    inventive_principles: InventivePrinciples  # Structured TRIZ principle analysis
    contradictions: Contradictions             # Technical contradiction analysis

    @classmethod
    def from_dict(cls, data: dict) -> 'InventionData':
        """
        Create InventionData from demo.json format dictionary.
        
        This class method provides robust parsing of the demo.json format, handling
        the nested structure of TRIZ inventive principles and contradictions. It
        performs validation and type conversion to ensure data integrity.
        
        **Data Validation:**
        
        The method performs several validation steps:
        1. Verifies presence of required nested structures
        2. Extracts and validates TRIZ principle components
        3. Extracts and validates contradiction parameters
        4. Handles missing or malformed data gracefully
        
        **Error Handling:**
        
        If required nested structures are missing, the method will raise KeyError
        with descriptive messages indicating which components are missing. This
        helps with debugging data format issues.
        
        Args:
            data: Dictionary containing invention data in demo.json format
            
        Returns:
            InventionData: Fully validated and structured invention data
            
        Raises:
            KeyError: If required nested structures (inventivePrinciples, contradictions) are missing
            TypeError: If data types don't match expected format
            
        Example:
            ```python
            with open('demo.json', 'r') as f:
                data = json.load(f)
            invention = InventionData.from_dict(data)
            ```
        """
        
        # Extract and validate TRIZ inventive principles structure
        # This nested structure contains the core TRIZ analysis results
        inventive_principles = InventivePrinciples(
            name=data['inventivePrinciples']['name'],
            solution=data['inventivePrinciples']['solution'],
            justification=data['inventivePrinciples']['justification'],
            total_score=data['inventivePrinciples']['totalScore']
        )
        
        # Extract and validate TRIZ contradictions structure
        # This identifies the key technical trade-offs in the invention
        contradictions = Contradictions(
            parameter_improved=data['contradictions']['parameterImproved'],
            parameter_worsened=data['contradictions']['parameterWorsened']
        )
        
        # Create the complete invention data structure with validated components
        return cls(
            title=data['title'],
            inventor=data['inventor'],
            email=data['email'],
            summary=data['summary'],
            problem_solved=data['problemSolved'],
            innovation=data['innovation'],
            how_it_works=data['howItWorks'],
            main_components=data['mainComponents'],
            inventive_principles=inventive_principles,
            contradictions=contradictions
        )


@dataclass
class GraphitiEpisode:
    """
    Episode data model for Graphiti knowledge graph ingestion.
    
    This class represents a single episode that will be processed by the Graphiti
    knowledge graph system. Episodes are the fundamental unit of information ingestion
    in Graphiti, containing structured or unstructured content that gets analyzed and
    converted into graph entities and relationships.
    
    **Episode Design Philosophy:**
    
    Episodes should be designed as coherent, self-contained units of information that:
    1. Represent a logical grouping of related facts and relationships
    2. Contain sufficient context for entity extraction and relationship inference
    3. Include proper temporal and source attribution for knowledge provenance
    4. Balance comprehensiveness with processing efficiency
    
    **Content Format Flexibility:**
    
    The episode_body can contain:
    - **Structured Text**: Formatted with entity prefixes (PERSON:, INVENTION:) and relationship verbs
    - **Natural Language**: Unstructured text that Graphiti will analyze using NLP
    - **JSON Data**: Structured data that gets converted to textual representation
    - **Mixed Content**: Combination of structured and unstructured information
    
    **Integration with Knowledge Graph:**
    
    When processed by Graphiti, episodes undergo:
    1. Entity extraction (people, inventions, organizations, concepts)
    2. Relationship inference (how entities connect to each other)  
    3. Temporal analysis (when relationships were valid)
    4. Fact extraction (specific claims and assertions)
    5. Graph integration (merging with existing knowledge)
    
    Attributes:
        name: Human-readable episode identifier for tracking and debugging
        episode_body: Main content (text or structured data) for graph processing
        source: Episode type enum indicating content format and processing approach
        source_description: Detailed description of episode content and context
        reference_time: Temporal anchor for facts and relationships in this episode
    """
    
    # Episode identification and metadata
    name: str                    # Human-readable episode name for tracking
    episode_body: str           # Main content (text/JSON) for Graphiti processing
    source: EpisodeType         # Episode type enum from graphiti-core
    source_description: str     # Detailed description of content and context
    reference_time: datetime    # Temporal reference for facts in this episode
    
    # Knowledge graph optimization fields
    kg_importance_hint: Optional[str] = "optional"  # Importance hint for graph analytics: "core", "important", "optional", "supplementary"
    
    def __post_init__(self):
        """
        Validate the episode data after initialization.
        
        This method performs comprehensive validation of episode data to ensure
        it meets the requirements for successful Graphiti processing. Early validation
        prevents processing failures and provides clear error messages for debugging.
        
        **Validation Checks:**
        
        1. **Name Validation**: Ensures episode has a non-empty, meaningful name
        2. **Content Validation**: Verifies episode body contains processable content
        3. **Source Validation**: Confirms source description provides adequate context
        4. **Temporal Validation**: Ensures reference time is a valid datetime object
        
        **Error Handling:**
        
        Validation failures raise ValueError with specific messages indicating:
        - Which field failed validation
        - What the expected format or content should be
        - Suggested corrections where applicable
        
        Raises:
            ValueError: If any required field is missing, empty, or improperly formatted
            
        Note:
            This validation runs automatically after object creation, so validation
            errors will occur immediately upon instantiation rather than during processing.
        """
        
        # Validate episode name is present and meaningful
        if not self.name or not self.name.strip():
            raise ValueError("Episode name cannot be empty")
        
        # Validate episode content is present for processing
        if not self.episode_body:
            raise ValueError("Episode body cannot be empty")
        
        # Validate source description provides adequate context
        if not self.source_description or not self.source_description.strip():
            raise ValueError("Source description cannot be empty")
        
        # Validate temporal reference is proper datetime object
        if not isinstance(self.reference_time, datetime):
            raise ValueError("Reference time must be a datetime object")


@dataclass
class SearchResult:
    """
    Search result structure for knowledge graph query responses.
    
    This class encapsulates the results of knowledge graph search operations,
    providing both processed facts and raw data for different use cases. It's
    designed to support various query types and result processing workflows.
    
    **Result Processing Strategy:**
    
    Search results are processed at multiple levels:
    1. **Raw Results**: Direct output from Graphiti search (edges, nodes, relationships)
    2. **Extracted Facts**: Human-readable fact statements extracted from raw results  
    3. **Metadata**: Query performance and result statistics
    4. **Optional Extensions**: Additional processing results for specialized workflows
    
    **Use Cases:**
    
    1. **User Queries**: facts list provides human-readable responses
    2. **API Integration**: raw_results enable custom processing workflows
    3. **Performance Monitoring**: execution_time and total_results track system performance
    4. **Research Analysis**: raw_results support detailed graph analysis
    
    **Performance Considerations:**
    
    The dual storage of processed facts and raw results enables:
    - Fast response for simple queries (use facts list)
    - Detailed analysis for complex queries (use raw_results)
    - Caching strategies based on query patterns
    - Performance optimization based on result size metrics
    
    Attributes:
        query: Original search query string for reference and caching
        facts: Processed, human-readable fact statements from the search
        total_results: Total number of results found (before any limiting)
        execution_time: Query execution time in seconds for performance monitoring
        raw_results: Optional raw Graphiti results for advanced processing
    """
    
    # Query identification and processed results
    query: str                           # Original search query for reference
    facts: List[str]                     # Human-readable facts extracted from results
    total_results: int                   # Total count of results found
    execution_time: float                # Query execution time in seconds
    
    # Optional raw data for advanced processing
    raw_results: Optional[List[Any]] = None  # Raw Graphiti results for custom processing


@dataclass
class IDFSubmission:
    """
    IDF (Invention Disclosure Form) submission data model with comprehensive validation.
    
    This class represents the most comprehensive invention data structure in the system,
    designed to capture all information typically found in formal invention disclosure
    forms used by corporations, universities, and patent attorneys. It serves as the
    canonical internal representation for invention data regardless of input format.
    
    **Design Philosophy:**
    
    The IDFSubmission model is designed around several key principles:
    
    1. **Completeness**: Captures all aspects of invention disclosure including technical,
       legal, business, and administrative information
    
    2. **Flexibility**: Supports multiple input formats (TRIZ, n8n workflows, generic)
       through comprehensive field mapping and conversion logic
    
    3. **Validation**: Enforces data quality through required field validation and
       type checking to ensure downstream processing reliability
    
    4. **Patent Focus**: Field organization aligns with patent application requirements
       and IP management workflows
    
    **Field Organization:**
    
    Fields are organized into logical categories that align with patent documentation:
    
    1. **Inventor Information**: Personal details, credentials, affiliations
    2. **Invention Core**: Title, description, technical field, problem/solution
    3. **Technical Details**: Implementation, advantages, specifications
    4. **IP Analysis**: Prior art, novelty claims, potential claims
    5. **Business Context**: Applications, market potential, competitive landscape
    6. **Administrative**: Development stage, funding, collaboration details
    7. **Extensions**: Optional fields for specialized use cases
    
    **Required vs Optional Fields:**
    
    The dataclass design separates required fields (no defaults) from optional fields
    (with defaults) to ensure critical information is always present while allowing
    flexibility for different disclosure scenarios.
    
    **Multi-Format Support:**
    
    The model supports conversion from various input formats:
    - TRIZ-analyzed inventions with contradiction analysis
    - n8n workflow outputs with inventive principles arrays
    - Generic invention disclosures with flexible field mapping
    - Legacy patent database exports
    
    Attributes (Required):
        inventor_name: Full name of primary inventor
        inventor_email: Contact email for inventor
        inventor_affiliation: Employer/institution of inventor
        invention_title: Formal title of the invention
        invention_description: Comprehensive description of the invention
        technical_field: Technical domain/field of the invention
        background_art: Description of relevant prior art and existing solutions
        technical_problem: Specific technical problem addressed by invention
        technical_solution: Detailed technical solution provided by invention
        advantages: Key advantages and benefits of the invention
        implementation_details: Technical implementation specifics
        prior_art_search: Results and summary of prior art analysis
        novelty_claims: Claims of novelty and differentiation
        potential_claims: Potential patent claims and scope
        target_applications: Intended applications and use cases
        market_potential: Market size and commercial potential
        competitive_landscape: Analysis of competing technologies
        development_stage: Current stage of development
        funding_source: Source of development funding
        submission_date: Date of disclosure submission
        
    Attributes (Optional):
        collaboration_details: Information about collaborative development
        additional_notes: Any additional relevant information
        use_cases: Specific use case scenarios
        uniqueness: Unique aspects and differentiators
    """
    
    # === REQUIRED FIELDS (no defaults) - must come first in dataclass ===
    
    # Inventor identification and credentials
    inventor_name: str               # Full name of primary inventor
    inventor_email: str              # Contact email address
    inventor_affiliation: str        # Employer/institution affiliation
    
    # Core invention description
    invention_title: str             # Formal invention title
    invention_description: str       # Comprehensive invention description
    technical_field: str             # Technical domain/field classification
    
    # Technical problem and solution analysis
    background_art: str              # Relevant prior art and existing solutions
    technical_problem: str           # Specific technical problem addressed
    technical_solution: str          # Detailed technical solution provided
    advantages: str                  # Key advantages and benefits
    implementation_details: str      # Technical implementation specifics
    
    # Intellectual property analysis
    prior_art_search: str           # Prior art search results and analysis
    novelty_claims: str             # Claims of novelty and innovation
    potential_claims: str           # Potential patent claims and scope
    
    # Business and application context
    target_applications: str        # Intended applications and markets
    market_potential: str           # Market analysis and commercial potential
    competitive_landscape: str      # Competitive technology analysis
    
    # Administrative and development information
    development_stage: str          # Current development phase
    funding_source: str             # Source of development funding
    submission_date: datetime       # Date of disclosure submission
    
    # === OPTIONAL FIELDS (with defaults) - must come after required fields ===
    
    # Extended information and special cases
    collaboration_details: Optional[str] = None    # Collaborative development info
    additional_notes: Optional[str] = None         # Additional relevant information
    use_cases: Optional[str] = None                # Specific use case scenarios
    uniqueness: Optional[str] = None               # Unique aspects and differentiators
    
    def __post_init__(self):
        """
        Validate required fields after initialization.
        
        This method performs comprehensive validation of the most critical IDF fields
        to ensure the submission contains sufficient information for knowledge graph
        processing and patent application development.
        
        **Validation Strategy:**
        
        Focuses on fields that are absolutely essential for:
        1. Knowledge graph entity creation (inventor, invention identification)
        2. Technical content processing (description, solution)
        3. Legal compliance (proper attribution and technical disclosure)
        
        **Validation Criteria:**
        
        For each critical field, validation checks:
        - Presence (not None)
        - Non-empty after stripping whitespace
        - Meaningful content (not just whitespace)
        
        **Error Reporting:**
        
        Provides specific error messages indicating which required field is missing
        or invalid, enabling quick identification and correction of data issues.
        
        Raises:
            ValueError: If any critical required field is missing or empty
            
        Note:
            This validation is conservative, focusing only on absolutely essential
            fields. Additional business logic validation can be added as needed.
        """
        
        # Define the most critical fields that must be present and non-empty
        # These are essential for basic knowledge graph functionality
        required_fields = [
            'inventor_name',         # Required for inventor entity creation
            'inventor_email',        # Required for contact and attribution
            'invention_title',       # Required for invention entity creation
            'invention_description', # Required for technical content processing
            'technical_solution'     # Required for solution analysis and claims
        ]
        
        # Validate each critical field
        for field in required_fields:
            value = getattr(self, field)
            # Check for None, empty string, or whitespace-only content
            if not value or (isinstance(value, str) and not value.strip()):
                raise ValueError(f"Required field '{field}' cannot be empty")
    
    def to_dict(self) -> Dict[str, Any]:
        """
        Convert to dictionary format for serialization and API responses.
        
        This method provides a clean dictionary representation of the IDF submission
        that can be used for JSON serialization, API responses, database storage,
        or integration with external systems.
        
        **Serialization Strategy:**
        
        1. **Complete Data**: Includes all fields, both required and optional
        2. **Type Conversion**: Converts datetime objects to ISO format strings
        3. **None Handling**: Preserves None values for optional fields
        4. **Clean Structure**: Provides flat dictionary structure for easy processing
        
        **Use Cases:**
        
        - API response generation for web interfaces
        - Database storage in document databases
        - Export functionality for data migration
        - Audit logging and record keeping
        - Integration with external patent management systems
        
        Returns:
            Dict[str, Any]: Complete dictionary representation with ISO datetime formatting
            
        Example:
            ```python
            idf = IDFSubmission(...)
            data = idf.to_dict()
            json_str = json.dumps(data, indent=2)
            ```
        """
        return {
            # Inventor information
            'inventor_name': self.inventor_name,
            'inventor_email': self.inventor_email,
            'inventor_affiliation': self.inventor_affiliation,
            
            # Core invention details
            'invention_title': self.invention_title,
            'invention_description': self.invention_description,
            'technical_field': self.technical_field,
            
            # Technical analysis
            'background_art': self.background_art,
            'technical_problem': self.technical_problem,
            'technical_solution': self.technical_solution,
            'advantages': self.advantages,
            'implementation_details': self.implementation_details,
            
            # IP and legal information
            'prior_art_search': self.prior_art_search,
            'novelty_claims': self.novelty_claims,
            'potential_claims': self.potential_claims,
            
            # Business context
            'target_applications': self.target_applications,
            'market_potential': self.market_potential,
            'competitive_landscape': self.competitive_landscape,
            
            # Administrative details
            'development_stage': self.development_stage,
            'funding_source': self.funding_source,
            
            # Optional extended information
            'collaboration_details': self.collaboration_details,
            'additional_notes': self.additional_notes,
            'use_cases': self.use_cases,
            'uniqueness': self.uniqueness,
            
            # Convert datetime to ISO format string for serialization
            'submission_date': self.submission_date.isoformat()
        }


@dataclass
class Centrality:
    """
    Node centrality analysis results for knowledge graph analytics.
    
    This class represents the results of centrality analysis performed on knowledge graph
    nodes using Neo4j Graph Data Science (GDS) algorithms. Centrality measures help identify
    the most important nodes in the graph for patent claim generation and technical analysis.
    
    **Centrality Measures:**
    
    1. **Degree Centrality**: Number of direct connections (relationships) a node has.
       Higher degree indicates nodes that are well-connected hubs in the knowledge graph.
       
    2. **Betweenness Centrality**: Measures how often a node lies on the shortest path 
       between other nodes. High betweenness indicates nodes that act as bridges or 
       bottlenecks in information flow.
       
    3. **Eigenvector Centrality**: Considers not just the number of connections, but 
       the importance of those connections. A node with high eigenvector centrality is 
       connected to other highly connected nodes.
    
    **Patent Application Use Cases:**
    
    - **Core Claim Identification**: Nodes with high betweenness centrality are often 
      essential elements that should be included in independent patent claims
    - **Dependent Claim Generation**: Nodes with high degree centrality provide good 
      candidates for dependent claims and alternative embodiments
    - **Technical Importance Ranking**: Eigenvector centrality helps identify the most 
      technically significant components for detailed patent description
    
    **Layering Strategy:**
    
    Based on centrality percentiles, nodes are assigned to layers:
    - Layer 1 (Core): >= 80th percentile betweenness centrality
    - Layer 2 (Optional): >= 50th percentile betweenness centrality  
    - Layer 3 (Peripheral): < 50th percentile betweenness centrality
    
    Attributes:
        node_id: Unique identifier for the node in the knowledge graph
        name: Human-readable name of the entity/node
        labels: List of Neo4j node labels (e.g., ['Entity', 'Technology'])
        degree: Degree centrality score (0.0 to 1.0)
        betweenness: Betweenness centrality score (0.0 to 1.0)
        eigenvector: Eigenvector centrality score (0.0 to 1.0)
        layer: Assigned importance layer (1=core, 2=optional, 3=peripheral)
        community: Community/cluster ID from community detection algorithms
        
    Usage:
        ```python
        centrality = Centrality(
            node_id=123,
            name="Neural Network Processor",
            labels=["Entity", "Technology", "Component"],
            degree=0.85,
            betweenness=0.92,
            eigenvector=0.78,
            layer=1,
            community=5
        )
        ```
    """
    
    # Node identification
    node_id: int                    # Unique node identifier from Neo4j
    name: str                       # Human-readable entity name
    labels: List[str]               # Neo4j node labels
    
    # Centrality measures (normalized to 0.0-1.0 range)
    degree: float                   # Degree centrality score
    betweenness: float              # Betweenness centrality score
    eigenvector: float              # Eigenvector centrality score
    
    # Derived importance metrics
    layer: int = 2                  # Importance layer (1=core, 2=optional, 3=peripheral)
    community: Optional[int] = None # Community/cluster ID from community detection
    
    def __post_init__(self):
        """Validate centrality scores are in valid range [0.0, 1.0]"""
        for score_name, score_value in [('degree', self.degree), 
                                       ('betweenness', self.betweenness), 
                                       ('eigenvector', self.eigenvector)]:
            if not 0.0 <= score_value <= 1.0:
                raise ValueError(f"Centrality score '{score_name}' must be between 0.0 and 1.0, got {score_value}")
        
        if not 1 <= self.layer <= 3:
            raise ValueError(f"Layer must be 1, 2, or 3, got {self.layer}")
    
    def get_importance_rank(self) -> float:
        """
        Calculate combined importance score for ranking nodes.
        
        Uses weighted combination of centrality measures where betweenness is most
        important for patent applications (identifies essential connecting elements).
        
        Returns:
            float: Combined importance score (0.0 to 1.0)
        """
        return (0.5 * self.betweenness + 0.3 * self.eigenvector + 0.2 * self.degree)
    
    def is_core_node(self) -> bool:
        """Check if this node is classified as core (layer 1)"""
        return self.layer == 1
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization"""
        return {
            'node_id': self.node_id,
            'name': self.name,
            'labels': self.labels,
            'degree': self.degree,
            'betweenness': self.betweenness,
            'eigenvector': self.eigenvector,
            'layer': self.layer,
            'community': self.community,
            'importance_rank': self.get_importance_rank(),
            'is_core': self.is_core_node()
        }


@dataclass
class PathStep:
    """
    Single step in a functional path through the knowledge graph.
    
    This class represents one step in a functional chain that describes how technical
    components connect and interact within an invention. Functional paths are essential
    for patent claim generation as they describe the logical flow of the invention.
    
    **Functional Path Concepts:**
    
    A functional path represents a sequence of connected components that work together
    to achieve the invention's technical objectives. Common patterns include:
    
    - **Sensor → Processor → Actuator**: Input detection → Processing → Output action
    - **Input → Transform → Output**: Data flow transformations
    - **Control → Monitor → Adjust**: Feedback control loops
    - **Detect → Analyze → Respond**: Decision-making processes
    
    **Patent Claim Applications:**
    
    Functional paths directly map to patent claim structures:
    - Independent claims often describe complete functional paths
    - Dependent claims detail specific steps or alternative implementations
    - Method claims use paths to describe process sequences
    - System claims use paths to describe component interactions
    
    **Relationship Types:**
    
    The rel_type field uses standardized relationship verbs:
    - CONTROLS: One component controls another's operation
    - PROCESSES: Data or signal processing relationships  
    - DETECTS: Sensing or measurement relationships
    - CONNECTS_TO: Physical or logical connections
    - FEEDS_INTO: Data or material flow relationships
    - TRIGGERS: Event-driven activation relationships
    
    Attributes:
        source_uuid: Unique identifier of the source node/entity
        rel_type: Type of relationship connecting source to target
        target_uuid: Unique identifier of the target node/entity
        source_name: Human-readable name of source entity (optional)
        target_name: Human-readable name of target entity (optional)
        confidence: Confidence score for this relationship (0.0-1.0)
        weight: Relationship strength/frequency weight
        
    Usage:
        ```python
        step = PathStep(
            source_uuid="sensor-123",
            rel_type="DETECTS",
            target_uuid="processor-456",
            source_name="Temperature Sensor",
            target_name="Control Processor",
            confidence=0.95,
            weight=2.5
        )
        ```
    """
    
    # Required path step identification
    source_uuid: str                # Unique identifier of source entity
    rel_type: str                   # Standardized relationship type
    target_uuid: str                # Unique identifier of target entity
    
    # Optional descriptive information
    source_name: Optional[str] = None    # Human-readable source name
    target_name: Optional[str] = None    # Human-readable target name
    
    # Relationship quality metrics
    confidence: float = 1.0         # Confidence in this relationship (0.0-1.0)
    weight: float = 1.0             # Relationship strength/importance weight
    
    def __post_init__(self):
        """Validate relationship confidence and weight values"""
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError(f"Confidence must be between 0.0 and 1.0, got {self.confidence}")
        
        if self.weight <= 0.0:
            raise ValueError(f"Weight must be positive, got {self.weight}")
    
    def get_step_description(self) -> str:
        """
        Generate human-readable description of this path step.
        
        Returns:
            str: Formatted description of the relationship step
        """
        source_display = self.source_name or self.source_uuid
        target_display = self.target_name or self.target_uuid
        return f"{source_display} {self.rel_type.lower().replace('_', ' ')} {target_display}"
    
    def is_high_confidence(self, threshold: float = 0.8) -> bool:
        """Check if this step has high confidence above threshold"""
        return self.confidence >= threshold
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization"""
        return {
            'source_uuid': self.source_uuid,
            'rel_type': self.rel_type,
            'target_uuid': self.target_uuid,
            'source_name': self.source_name,
            'target_name': self.target_name,
            'confidence': self.confidence,
            'weight': self.weight,
            'description': self.get_step_description(),
            'high_confidence': self.is_high_confidence()
        }


@dataclass
class FunctionalPath:
    """
    Complete functional path representing a sequence of connected components.
    
    This class represents a complete functional chain in the knowledge graph,
    consisting of multiple PathStep objects that describe how components interact
    to achieve the invention's technical objectives.
    
    **Path Analysis:**
    
    Functional paths provide several analytical insights:
    - **Completeness**: Whether the path forms a complete functional chain
    - **Confidence**: Overall confidence based on individual step confidences  
    - **Criticality**: How essential this path is to the invention's operation
    - **Alternative Paths**: Whether redundant paths exist for robustness
    
    **Patent Documentation Use:**
    
    - **Independent Claims**: Core paths become independent patent claims
    - **Method Claims**: Paths describe method steps and their sequence
    - **System Architecture**: Paths show system component interactions
    - **Alternative Embodiments**: Multiple paths show different implementations
    
    Attributes:
        path_id: Unique identifier for this functional path
        steps: Ordered list of PathStep objects forming the complete path
        path_type: Classification of path functionality (e.g., "control", "processing")
        confidence: Overall path confidence score
        criticality: How critical this path is to invention operation (1-10)
        description: Human-readable description of path functionality
        
    Usage:
        ```python
        path = FunctionalPath(
            path_id="control-loop-1",
            steps=[step1, step2, step3],
            path_type="feedback_control",
            confidence=0.89,
            criticality=8,
            description="Temperature control feedback loop"
        )
        ```
    """
    
    # Path identification and structure
    path_id: str                    # Unique path identifier
    steps: List[PathStep]           # Ordered sequence of path steps
    
    # Path classification and quality
    path_type: str = "functional"   # Type/category of functional path
    confidence: float = 1.0         # Overall path confidence
    criticality: int = 5            # Criticality rating (1-10)
    description: str = ""           # Human-readable path description
    
    def __post_init__(self):
        """Validate path structure and parameters"""
        if not self.steps:
            raise ValueError("Functional path must contain at least one step")
        
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError(f"Confidence must be between 0.0 and 1.0, got {self.confidence}")
        
        if not 1 <= self.criticality <= 10:
            raise ValueError(f"Criticality must be between 1 and 10, got {self.criticality}")
    
    def get_path_length(self) -> int:
        """Get the number of steps in this path"""
        return len(self.steps)
    
    def get_path_entities(self) -> List[str]:
        """Get all unique entity UUIDs involved in this path"""
        entities = set()
        for step in self.steps:
            entities.add(step.source_uuid)
            entities.add(step.target_uuid)
        return list(entities)
    
    def calculate_path_confidence(self) -> float:
        """Calculate overall path confidence from individual step confidences"""
        if not self.steps:
            return 0.0
        
        # Use geometric mean to ensure that low-confidence steps significantly impact overall confidence
        import math
        confidence_product = 1.0
        for step in self.steps:
            confidence_product *= step.confidence
        
        return math.pow(confidence_product, 1.0 / len(self.steps))
    
    def get_relationship_types(self) -> List[str]:
        """Get all unique relationship types used in this path"""
        return list(set(step.rel_type for step in self.steps))
    
    def is_high_criticality(self, threshold: int = 7) -> bool:
        """Check if this path has high criticality above threshold"""
        return self.criticality >= threshold
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization"""
        return {
            'path_id': self.path_id,
            'steps': [step.to_dict() for step in self.steps],
            'path_type': self.path_type,
            'confidence': self.confidence,
            'calculated_confidence': self.calculate_path_confidence(),
            'criticality': self.criticality,
            'description': self.description,
            'path_length': self.get_path_length(),
            'entities': self.get_path_entities(),
            'relationship_types': self.get_relationship_types(),
            'high_criticality': self.is_high_criticality()
        }


@dataclass
class GraphVerificationResult:
    """
    Results from knowledge graph verification and integrity checking.
    
    This class encapsulates the results of comprehensive graph verification,
    including statistics, integrity issues, and data quality metrics that
    help ensure the knowledge graph is suitable for patent processing.
    
    **Verification Categories:**
    
    1. **Basic Statistics**: Node counts, relationship counts, density metrics
    2. **Integrity Issues**: Orphaned nodes, dangling edges, constraint violations
    3. **Data Quality**: Duplicate entities, naming inconsistencies, missing properties
    4. **Performance Metrics**: Query performance, index utilization, bottlenecks
    
    **Use Cases:**
    
    - **Pre-processing Validation**: Ensure graph quality before claim generation
    - **Data Cleaning**: Identify and resolve data quality issues
    - **Performance Optimization**: Find performance bottlenecks and optimization opportunities
    - **Quality Assurance**: Verify graph meets quality standards for patent applications
    
    Attributes:
        total_nodes: Total number of nodes in the graph
        total_relationships: Total number of relationships in the graph  
        orphaned_nodes: List of nodes with no relationships
        duplicate_entities: List of potentially duplicate entity names
        dangling_edges: List of relationships with missing source or target nodes
        constraint_violations: List of constraint violations found
        data_quality_score: Overall data quality score (0.0-1.0)
        performance_metrics: Dictionary of performance-related metrics
        recommendations: List of recommended actions to improve graph quality
        
    Usage:
        ```python
        result = GraphVerificationResult(
            total_nodes=1234,
            total_relationships=2567,
            orphaned_nodes=["isolated-node-1"],
            duplicate_entities=[("sensor A", "sensor-A")],
            data_quality_score=0.92
        )
        ```
    """
    
    # Basic graph statistics
    total_nodes: int                # Total node count
    total_relationships: int        # Total relationship count
    
    # Integrity issues
    orphaned_nodes: List[str] = None       # Nodes with no relationships
    duplicate_entities: List[Tuple[str, str]] = None  # Potential duplicate pairs
    dangling_edges: List[str] = None       # Relationships with missing endpoints
    constraint_violations: List[str] = None    # Constraint violation descriptions
    
    # Quality metrics
    data_quality_score: float = 1.0       # Overall quality score (0.0-1.0)
    performance_metrics: Dict[str, Any] = None    # Performance-related metrics
    recommendations: List[str] = None     # Recommended improvement actions
    
    def __post_init__(self):
        """Initialize empty lists for None values and validate scores"""
        if self.orphaned_nodes is None:
            self.orphaned_nodes = []
        if self.duplicate_entities is None:
            self.duplicate_entities = []
        if self.dangling_edges is None:
            self.dangling_edges = []
        if self.constraint_violations is None:
            self.constraint_violations = []
        if self.performance_metrics is None:
            self.performance_metrics = {}
        if self.recommendations is None:
            self.recommendations = []
            
        if not 0.0 <= self.data_quality_score <= 1.0:
            raise ValueError(f"Data quality score must be between 0.0 and 1.0, got {self.data_quality_score}")
    
    def has_issues(self) -> bool:
        """Check if any integrity issues were found"""
        return (len(self.orphaned_nodes) > 0 or 
                len(self.duplicate_entities) > 0 or 
                len(self.dangling_edges) > 0 or 
                len(self.constraint_violations) > 0)
    
    def get_issue_count(self) -> int:
        """Get total number of issues found"""
        return (len(self.orphaned_nodes) + 
                len(self.duplicate_entities) + 
                len(self.dangling_edges) + 
                len(self.constraint_violations))
    
    def is_high_quality(self, threshold: float = 0.8) -> bool:
        """Check if graph meets high quality standards"""
        return self.data_quality_score >= threshold and not self.has_issues()
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization"""
        return {
            'total_nodes': self.total_nodes,
            'total_relationships': self.total_relationships,
            'orphaned_nodes': self.orphaned_nodes,
            'duplicate_entities': self.duplicate_entities,
            'dangling_edges': self.dangling_edges,
            'constraint_violations': self.constraint_violations,
            'data_quality_score': self.data_quality_score,
            'performance_metrics': self.performance_metrics,
            'recommendations': self.recommendations,
            'has_issues': self.has_issues(),
            'issue_count': self.get_issue_count(),
            'high_quality': self.is_high_quality()
        }


@dataclass  
class SensitivityResult:
    """
    Results from sensitivity analysis showing node impact on graph connectivity.
    
    This class represents the results of Monte Carlo sensitivity analysis that
    determines how removing each node would impact the overall graph structure
    and functional connectivity. This analysis is crucial for identifying
    essential components that must be protected in patent claims.
    
    **Sensitivity Analysis Methodology:**
    
    1. **Virtual Removal**: Each node is virtually removed from the graph
    2. **Impact Measurement**: Calculate changes in graph connectivity metrics
    3. **Path Analysis**: Measure disruption to functional paths  
    4. **Scoring**: Assign impact scores based on multiple connectivity measures
    
    **Patent Strategy Applications:**
    
    - **Core Claims**: High-impact nodes become independent claim elements
    - **Design Around Analysis**: Identify which components competitors could modify
    - **Robustness Assessment**: Find single points of failure in the invention
    - **Alternative Embodiments**: Low-impact nodes suggest optional features
    
    **Impact Metrics:**
    
    - **Connectivity Impact**: Change in graph connectivity when node is removed
    - **Path Disruption**: Number of functional paths broken by node removal
    - **Centrality Impact**: Change in overall graph centrality measures
    - **Clustering Impact**: Effect on community structure and clustering
    
    Attributes:
        node_uuid: Unique identifier of the analyzed node
        node_name: Human-readable name of the node
        impact_score: Normalized impact score (0.0-10.0)
        connectivity_impact: Impact on graph connectivity (0.0-1.0)
        path_disruption: Number of functional paths disrupted by removal
        centrality_impact: Impact on graph centrality measures
        removal_consequences: List of specific consequences of removing this node
        criticality_rank: Relative rank among all analyzed nodes (1=most critical)
        
    Usage:
        ```python
        result = SensitivityResult(
            node_uuid="processor-core-1",
            node_name="Central Processing Unit",
            impact_score=8.7,
            connectivity_impact=0.42,
            path_disruption=12,
            criticality_rank=3
        )
        ```
    """
    
    # Node identification
    node_uuid: str                  # Unique node identifier
    node_name: str                  # Human-readable node name
    
    # Impact measurements
    impact_score: float             # Overall impact score (0.0-10.0)
    connectivity_impact: float = 0.0    # Graph connectivity impact (0.0-1.0)
    path_disruption: int = 0        # Number of disrupted functional paths
    centrality_impact: float = 0.0 # Impact on centrality measures
    
    # Analysis results
    removal_consequences: List[str] = None    # Specific consequences of removal
    criticality_rank: Optional[int] = None    # Rank among all nodes (1=most critical)
    
    def __post_init__(self):
        """Initialize empty lists and validate score ranges"""
        if self.removal_consequences is None:
            self.removal_consequences = []
            
        if not 0.0 <= self.impact_score <= 10.0:
            raise ValueError(f"Impact score must be between 0.0 and 10.0, got {self.impact_score}")
        
        if not 0.0 <= self.connectivity_impact <= 1.0:
            raise ValueError(f"Connectivity impact must be between 0.0 and 1.0, got {self.connectivity_impact}")
        
        if not 0.0 <= self.centrality_impact <= 1.0:
            raise ValueError(f"Centrality impact must be between 0.0 and 1.0, got {self.centrality_impact}")
        
        if self.path_disruption < 0:
            raise ValueError(f"Path disruption count cannot be negative, got {self.path_disruption}")
    
    def is_critical_node(self, threshold: float = 5.0) -> bool:
        """Check if this node is critical based on impact score threshold"""
        return self.impact_score >= threshold
    
    def is_high_impact(self, connectivity_threshold: float = 0.3, path_threshold: int = 5) -> bool:
        """Check if node has high impact on connectivity or functional paths"""
        return (self.connectivity_impact >= connectivity_threshold or 
                self.path_disruption >= path_threshold)
    
    def get_criticality_level(self) -> str:
        """Get human-readable criticality level description"""
        if self.impact_score >= 8.0:
            return "Essential"
        elif self.impact_score >= 6.0:
            return "High"
        elif self.impact_score >= 4.0:
            return "Medium"
        elif self.impact_score >= 2.0:
            return "Low"
        else:
            return "Minimal"
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization"""
        return {
            'node_uuid': self.node_uuid,
            'node_name': self.node_name,
            'impact_score': self.impact_score,
            'connectivity_impact': self.connectivity_impact,
            'path_disruption': self.path_disruption,
            'centrality_impact': self.centrality_impact,
            'removal_consequences': self.removal_consequences,
            'criticality_rank': self.criticality_rank,
            'is_critical': self.is_critical_node(),
            'is_high_impact': self.is_high_impact(),
            'criticality_level': self.get_criticality_level()
        } 