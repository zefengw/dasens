"""
Configuration management for Graphiti Demo

This module provides centralized configuration management for the Graphiti knowledge graph
application. It handles environment variable loading, configuration validation, and 
provides a clean interface for accessing application settings.

Key Features:
- Centralized configuration management using dataclasses
- Environment variable integration with optional .env file support
- Configuration validation with helpful error messages
- Secure handling of sensitive credentials (API keys, database passwords)
- Default value management for optional settings
- Graph Data Science (GDS) configuration for advanced analytics

The configuration system supports both development (with .env files) and production
(with system environment variables) deployment scenarios.
"""

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional


@dataclass
class Config:
    """
    Configuration for Graphiti Demo.
    
    This dataclass encapsulates all configuration parameters needed for the
    Graphiti knowledge graph application. It provides a type-safe way to
    access configuration values and includes validation methods to ensure
    all required settings are properly configured.
    
    Configuration categories:
    1. **Neo4j Database**: Connection parameters for the graph database
    2. **OpenAI API**: Credentials for LLM and embedding services  
    3. **Application Settings**: Local file paths and operational parameters
    4. **Graph Data Science**: Advanced analytics and graph algorithm settings
    5. **Export Controls**: Filtering and limiting options for data export
    
    All sensitive credentials are loaded from environment variables for security.
    """
    
    # Neo4j configuration
    # These parameters define the connection to the Neo4j graph database
    # where the knowledge graph data is stored and queried
    neo4j_uri: str          # Database connection URI (e.g., "bolt://localhost:7687")
    neo4j_username: str     # Database authentication username
    neo4j_password: str     # Database authentication password
    
    # OpenAI configuration  
    # API key for OpenAI services used for LLM inference, embeddings,
    # and AI-powered narrative generation
    openai_api_key: str
    
    # Data directory
    # Local filesystem path for storing application data, logs, and temporary files
    data_directory: str = "./data"
    
    # Graph Data Science (GDS) configuration
    # Controls advanced graph analytics and algorithm execution
    enable_gds: bool = True                    # Enable Neo4j GDS algorithms for centrality analysis
    
    # Node layering configuration
    # Controls hierarchical node importance classification (1=core, 2=optional, 3=peripheral)
    default_layer: int = 2                     # Default layer for nodes without centrality analysis
    
    # Export limitations
    # Controls data export volume and filtering to prevent overwhelming downstream systems
    max_export_nodes: int = 100               # Maximum number of nodes to export in single request
    max_export_edges: int = 200               # Maximum number of edges to export in single request
    
    # Centrality algorithm configuration
    # Tuning parameters for graph centrality calculations
    centrality_pagerank_iterations: int = 20  # PageRank algorithm iteration limit
    centrality_pagerank_damping: float = 0.85 # PageRank damping factor
    
    # Clustering configuration  
    # Parameters for community detection and node clustering algorithms
    clustering_resolution: float = 1.0        # Louvain clustering resolution parameter
    clustering_min_community_size: int = 3    # Minimum nodes required for a valid community
    
    # Functional path extraction configuration
    # Settings for extracting technical process chains from the knowledge graph
    max_functional_path_length: int = 6       # Maximum length for functional paths (Sensor→Process→Actuator)
    max_functional_paths: int = 50            # Maximum number of paths to return
    
    # Sensitivity analysis configuration
    # Parameters for impact analysis and Monte Carlo simulations
    sensitivity_sample_size: int = 100        # Number of samples for Monte Carlo sensitivity analysis
    sensitivity_threshold: float = 0.1        # Minimum impact score to include in sensitivity results
    
    def validate(self) -> bool:
        """
        Validate the configuration to ensure all required settings are present.
        
        This method performs comprehensive validation of all configuration parameters,
        checking that required environment variables are set and accessible. It provides
        specific error messages for missing configuration to aid in troubleshooting.
        
        Validation checks:
        1. Neo4j connection parameters are all present
        2. OpenAI API key is configured
        3. Data directory path is valid (validation could be extended)
        4. GDS configuration parameters are within valid ranges
        
        Returns:
            bool: True if all required configuration is valid, False otherwise
            
        Side Effects:
            Prints error messages to console for any missing configuration
        """
        
        # Validate Neo4j database configuration
        # All three parameters are required for database connectivity
        if not self.neo4j_uri:
            print("❌ NEO4J_URI not set")
            return False
        
        if not self.neo4j_username:
            print("❌ NEO4J_USERNAME not set")
            return False
        
        if not self.neo4j_password:
            print("❌ NEO4J_PASSWORD not set")
            return False
            
        # Validate OpenAI API configuration
        # Required for LLM services and AI narrative generation
        if not self.openai_api_key:
            print("❌ OPENAI_API_KEY not set")
            return False
        
        # Validate GDS configuration ranges
        if not 1 <= self.default_layer <= 3:
            print("❌ DEFAULT_LAYER must be between 1 and 3")
            return False
            
        if self.max_export_nodes <= 0:
            print("❌ MAX_EXPORT_NODES must be positive")
            return False
            
        if self.max_export_edges <= 0:
            print("❌ MAX_EXPORT_EDGES must be positive")
            return False
            
        if not 0.0 < self.centrality_pagerank_damping < 1.0:
            print("❌ CENTRALITY_PAGERANK_DAMPING must be between 0 and 1")
            return False
            
        if self.max_functional_path_length <= 0:
            print("❌ MAX_FUNCTIONAL_PATH_LENGTH must be positive")
            return False
            
        if self.sensitivity_sample_size <= 0:
            print("❌ SENSITIVITY_SAMPLE_SIZE must be positive")
            return False
        
        # All validations passed
        return True
    
    def print_config(self):
        """
        Print configuration summary for debugging and verification.
        
        This method provides a safe way to display configuration information
        without exposing sensitive credentials. It's useful for troubleshooting
        configuration issues and verifying that settings are loaded correctly.
        
        Security considerations:
        - API keys and passwords are never displayed in full
        - Only shows presence/absence of sensitive credentials
        - Safe for use in logs and console output
        """
        print("🔧 Configuration:")
        print(f"   Neo4j URI: {self.neo4j_uri}")
        print(f"   Neo4j Username: {self.neo4j_username}")
        # Never display the actual API key for security reasons
        print(f"   OpenAI API Key: {'✅ Set' if self.openai_api_key else '❌ Not set'}")
        print(f"   Data Directory: {self.data_directory}")
        print(f"   GDS Enabled: {self.enable_gds}")
        print(f"   Default Layer: {self.default_layer}")
        print(f"   Max Export Nodes: {self.max_export_nodes}")
        print(f"   Max Export Edges: {self.max_export_edges}")


def get_config() -> Config:
    """
    Load configuration from environment variables with optional .env file support.
    
    This function provides the main entry point for configuration loading. It handles
    both development and production scenarios:
    
    **Development**: Loads from .env file if present, falls back to system environment
    **Production**: Uses system environment variables directly
    
    Environment variable loading strategy:
    1. Check for .env file in current directory
    2. Load .env file if present (using python-dotenv if available)
    3. Read configuration from environment variables
    4. Apply default values for optional settings
    
    Required Environment Variables:
    - NEO4J_URI: Neo4j database connection string
    - NEO4J_USERNAME: Neo4j database username  
    - NEO4J_PASSWORD: Neo4j database password
    - OPENAI_API_KEY: OpenAI API key for LLM services
    
    Optional Environment Variables:
    - DATA_DIRECTORY: Local data storage path (defaults to './data')
    - ENABLE_GDS: Enable Graph Data Science algorithms (defaults to True)
    - DEFAULT_LAYER: Default node layer (1-3, defaults to 2)
    - MAX_EXPORT_NODES: Maximum nodes in export (defaults to 100)
    - MAX_EXPORT_EDGES: Maximum edges in export (defaults to 200)
    - CENTRALITY_PAGERANK_ITERATIONS: PageRank iterations (defaults to 20)
    - CENTRALITY_PAGERANK_DAMPING: PageRank damping factor (defaults to 0.85)
    - CLUSTERING_RESOLUTION: Louvain clustering resolution (defaults to 1.0)
    - CLUSTERING_MIN_COMMUNITY_SIZE: Minimum community size (defaults to 3)
    - MAX_FUNCTIONAL_PATH_LENGTH: Maximum functional path length (defaults to 6)
    - MAX_FUNCTIONAL_PATHS: Maximum functional paths returned (defaults to 50)
    - SENSITIVITY_SAMPLE_SIZE: Monte Carlo sample size (defaults to 100)
    - SENSITIVITY_THRESHOLD: Minimum impact threshold (defaults to 0.1)
    
    Returns:
        Config: Configured application settings loaded from environment
        
    Note:
        Missing required environment variables will result in empty strings,
        which will be caught by the validate() method.
    """
    
    # Try to load .env file if it exists
    # This enables convenient development workflow with local .env files
    # while maintaining compatibility with production environment variables
    env_file = Path('.env')
    if env_file.exists():
        try:
            from dotenv import load_dotenv
            load_dotenv()
            # .env file successfully loaded, environment variables are now available
        except ImportError:
            # python-dotenv not installed, continue with regular env vars
            # This is acceptable in production environments where .env files aren't used
            pass  # dotenv not installed, continue with regular env vars
    
    # Helper function to safely convert string environment variables to appropriate types
    def get_bool_env(key: str, default: bool) -> bool:
        """Convert environment variable to boolean"""
        value = os.getenv(key, '').lower()
        if value in ('true', '1', 'yes', 'on'):
            return True
        elif value in ('false', '0', 'no', 'off'):
            return False
        else:
            return default
    
    def get_int_env(key: str, default: int) -> int:
        """Convert environment variable to integer"""
        try:
            return int(os.getenv(key, str(default)))
        except ValueError:
            return default
    
    def get_float_env(key: str, default: float) -> float:
        """Convert environment variable to float"""
        try:
            return float(os.getenv(key, str(default)))
        except ValueError:
            return default
    
    # Create configuration object from environment variables
    # Using get() with empty string defaults allows validation to catch missing values
    return Config(
        # Neo4j database connection configuration
        neo4j_uri=os.getenv('NEO4J_URI', ''),
        neo4j_username=os.getenv('NEO4J_USERNAME', ''),
        neo4j_password=os.getenv('NEO4J_PASSWORD', ''),
        
        # OpenAI API configuration for LLM services
        openai_api_key=os.getenv('OPENAI_API_KEY', ''),
        
        # Application data directory with reasonable default
        data_directory=os.getenv('DATA_DIRECTORY', './data'),
        
        # Graph Data Science configuration
        enable_gds=get_bool_env('ENABLE_GDS', True),
        default_layer=get_int_env('DEFAULT_LAYER', 2),
        
        # Export limitations
        max_export_nodes=get_int_env('MAX_EXPORT_NODES', 100),
        max_export_edges=get_int_env('MAX_EXPORT_EDGES', 200),
        
        # Centrality algorithm parameters
        centrality_pagerank_iterations=get_int_env('CENTRALITY_PAGERANK_ITERATIONS', 20),
        centrality_pagerank_damping=get_float_env('CENTRALITY_PAGERANK_DAMPING', 0.85),
        
        # Clustering parameters
        clustering_resolution=get_float_env('CLUSTERING_RESOLUTION', 1.0),
        clustering_min_community_size=get_int_env('CLUSTERING_MIN_COMMUNITY_SIZE', 3),
        
        # Functional path extraction parameters
        max_functional_path_length=get_int_env('MAX_FUNCTIONAL_PATH_LENGTH', 6),
        max_functional_paths=get_int_env('MAX_FUNCTIONAL_PATHS', 50),
        
        # Sensitivity analysis parameters
        sensitivity_sample_size=get_int_env('SENSITIVITY_SAMPLE_SIZE', 100),
        sensitivity_threshold=get_float_env('SENSITIVITY_THRESHOLD', 0.1)
    ) 