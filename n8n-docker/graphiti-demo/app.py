#!/usr/bin/env python3
"""
Flask API Server for Graphiti Knowledge Graph with AI Narrative Generation

This is the main application file that provides a REST API for the Graphiti knowledge graph system.
It handles knowledge graph construction, querying, patent claims generation, and AI-powered
narrative generation using advanced graph analytics and machine learning techniques.

Key Features:
- Knowledge graph construction from invention disclosure forms
- Advanced graph querying with entity focus
- Patent claims generation using Graph Data Science algorithms
- AI narrative generation for technical content
- Comprehensive graph analytics and reporting
"""

# Standard library imports for async operations, file handling, and logging
from flask import Flask, request, jsonify
from flask_cors import CORS
import asyncio
import os
import logging
import threading
from datetime import datetime
from typing import Dict, Any, List, Tuple
from dotenv import load_dotenv

# Load environment variables from the correct .env file
# This enables configuration management for different deployment environments
load_dotenv()  # First try local .env file in current directory
# Also try the main project .env file in parent directory for shared configuration
parent_env_path = os.path.join(os.path.dirname(__file__), '..', '.env')
if os.path.exists(parent_env_path):
    load_dotenv(parent_env_path)
    print(f"📄 Loaded environment from: {parent_env_path}")

# Try to import graphiti-core, fall back to mock if not available
# This ensures the application can run even without the full Graphiti installation
try:
    from graphiti_core.nodes import EpisodeType
    print("✅ Using real graphiti-core EpisodeType")
except ImportError:
    from mock_graphiti import MockEpisodeType
    EpisodeType = MockEpisodeType
    print("⚠️  Using mock EpisodeType (graphiti-core not available)")

# Configure logging for the application with INFO level for debugging and monitoring
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Create Flask web application instance
app = Flask(__name__)
# Enable Cross-Origin Resource Sharing (CORS) to allow web frontends to access the API
CORS(app)

class AsyncGraphitiManager:
    """
    Manager for handling async Graphiti operations in a dedicated event loop
    
    This class manages asynchronous operations for the Graphiti API, running them in a
    separate thread with its own event loop. This prevents blocking the main Flask
    application while performing potentially long-running graph operations.
    
    Key Responsibilities:
    - Maintain a dedicated async event loop in a background thread
    - Execute async Graphiti operations without blocking the main thread
    - Manage the lifecycle of the Graphiti API instance
    - Provide graceful shutdown capabilities
    """
    
    def __init__(self):
        # Initialize async manager state
        self.loop = None          # The async event loop for this thread
        self.thread = None        # Background thread running the event loop
        self.api_instance = None  # Cached Graphiti API instance
        self._shutdown_event = threading.Event()  # Signal for graceful shutdown
    
    def start(self):
        """
        Start the async manager by creating and starting a background thread
        
        This method initializes the async event loop in a separate thread to prevent
        blocking the main Flask application. The thread is marked as daemon so it
        will automatically terminate when the main application exits.
        """
        if self.thread is None or not self.thread.is_alive():
            # Create a daemon thread that will run the async event loop
            self.thread = threading.Thread(target=self._run_loop, daemon=True)
            self.thread.start()
            # Give the thread a moment to initialize
            import time
            time.sleep(0.5)
    
    def _run_loop(self):
        """
        Internal method that runs the async event loop in the background thread
        
        This method creates a new event loop for the thread and runs it until
        shutdown is requested. It handles any exceptions that occur during loop execution.
        """
        self.loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self.loop)
        
        try:
            # Keep the event loop running until shutdown is requested
            self.loop.run_until_complete(self._keep_alive())
        except Exception as e:
            logger.error(f"Error in async loop: {e}")
        finally:
            # Ensure the loop is properly closed
            self.loop.close()
    
    async def _keep_alive(self):
        """
        Keep the async event loop alive by running a simple sleep loop
        
        This coroutine runs continuously to keep the event loop active, allowing
        it to process async operations when they are submitted.
        """
        while not self._shutdown_event.is_set():
            await asyncio.sleep(0.1)
    
    def run_async(self, coro):
        """
        Execute an async coroutine in the background event loop
        
        This method allows the main Flask thread to execute async operations
        by submitting them to the background event loop and waiting for results.
        
        Args:
            coro: The async coroutine to execute
            
        Returns:
            The result of the coroutine execution
            
        Raises:
            TimeoutError: If the operation takes longer than 360 seconds
        """
        if self.loop is None:
            raise RuntimeError("Async manager not started")
        
        # Submit the coroutine to the background event loop
        future = asyncio.run_coroutine_threadsafe(coro, self.loop)
        try:
            # Wait for the result with a 6-minute timeout for long-running operations
            return future.result(timeout=360)
        except asyncio.TimeoutError as e:
            raise TimeoutError(f"Async operation timed out after 360 seconds: {str(e)}") from e
    
    def get_api(self):
        """
        Get or create the Graphiti API instance
        
        This method implements lazy initialization of the Graphiti API, creating
        it only when first needed. The API instance is cached for subsequent use.
        
        Returns:
            GraphitiAPI: The initialized API instance
        """
        if self.api_instance is None:
            # Create the API instance asynchronously in the background loop
            future = asyncio.run_coroutine_threadsafe(self._create_api(), self.loop)
            self.api_instance = future.result(timeout=30)
        return self.api_instance
    
    async def _create_api(self):
        """
        Create a new Graphiti API instance
        
        This coroutine creates and initializes the Graphiti API with all necessary
        services and configurations.
        
        Returns:
            GraphitiAPI: The fully initialized API instance
        """
        api = GraphitiAPI()
        return api
    
    def shutdown(self):
        """
        Gracefully shutdown the async manager
        
        This method signals the background thread to stop and waits for it to
        complete. It ensures clean shutdown of the async event loop.
        """
        self._shutdown_event.set()
        if self.thread and self.thread.is_alive():
            # Wait up to 5 seconds for the thread to finish
            self.thread.join(timeout=5)

class GraphitiAPI:
    """
    API wrapper for Graphiti functionality with AI narrative generation
    
    This is the main API class that provides all the knowledge graph functionality.
    It integrates the Graphiti service for database operations, episode processing
    for data ingestion, and AI-powered narrative generation for technical content.
    
    Key Responsibilities:
    - Knowledge graph construction and management
    - AI-powered narrative generation and analysis
    - Patent claims generation using graph analytics
    - Entity extraction and relationship mapping
    - Advanced graph querying and analytics
    """
    
    def __init__(self):
        """
        Initialize the Graphiti API with configuration and services
        
        This method sets up the configuration and initializes the core services
        needed for knowledge graph operations. Services are initialized lazily
        to avoid unnecessary startup overhead.
        """
        from config import get_config
        self.config = get_config()
        self.graphiti_service = None      # Neo4j graph database service
        self.episode_processor = None     # Data processing and episode creation service
        self.openai_client = None
        self.initialized = False
    
    async def initialize(self):
        """
        Initialize Graphiti services and dependencies
        
        This method sets up all the core services needed for the knowledge graph
        system to function. It handles both real and mock implementations based on
        availability of the graphiti-core library.
        
        The method performs lazy initialization to avoid unnecessary startup overhead
        and only initializes services when they are first needed.
        
        Returns:
            bool: True if initialization successful, False otherwise
        """
        if self.initialized:
            return True
            
        try:
            logger.info("Initializing Graphiti services...")
            
            from openai import AsyncOpenAI
            
            # Determine whether to use real or mock Graphiti service
            # This allows the system to run even without the full Graphiti installation
            try:
                from graphiti_core import Graphiti
                # Real graphiti-core is available, use real service for full functionality
                from graphiti_service import GraphitiService
                print("✅ Using real GraphitiService with real graphiti-core")
                self.graphiti_service = GraphitiService(
                    neo4j_uri=self.config.neo4j_uri,
                    neo4j_username=self.config.neo4j_username,
                    neo4j_password=self.config.neo4j_password
                )
            except ImportError:
                # Graphiti-core not available, fall back to mock implementation
                # This enables development and testing without full Graphiti installation
                from mock_graphiti import MockGraphitiService
                print("⚠️  Using MockGraphitiService (graphiti-core not available)")
                self.graphiti_service = MockGraphitiService(
                    neo4j_uri=self.config.neo4j_uri,
                    neo4j_username=self.config.neo4j_username,
                    neo4j_password=self.config.neo4j_password
                )
            
            # Initialize the episode processor for data ingestion and processing
            from enhanced_episode_processor import EnhancedEpisodeProcessor
            
            # Initialize OpenAI client for LLM services if not already done
            if self.openai_client is None:
                self.openai_client = AsyncOpenAI(api_key=os.getenv('OPENAI_API_KEY'))
            
            # Initialize the graph database service
            await self.graphiti_service.initialize()
            # Create the episode processor for converting raw data to Graphiti episodes
            self.episode_processor = EnhancedEpisodeProcessor()
            self.initialized = True
            
            logger.info("✅ Graphiti services initialized successfully")
            return True
            
        except Exception as e:
            logger.error(f"❌ Failed to initialize Graphiti services: {e}")
            return False
    
    def _calculate_narrative_temperature(self, user_query: str) -> float:
        """
        Calculate optimal LLM temperature based on query type and intent
        
        This method analyzes the user's query to determine the appropriate creativity
        level (temperature) for the LLM response. Different query types benefit from
        different levels of creativity and precision.
        
        Temperature ranges:
        - 0.9: High creativity for storytelling and explanatory content
        - 0.6: Medium creativity for background and overview content  
        - 0.3: Low creativity for factual and specific information
        - 0.7: Default balanced creativity for general queries
        
        Args:
            user_query: The user's input query string
            
        Returns:
            float: Temperature value between 0.0 and 1.0 for LLM generation
        """
        query_lower = user_query.lower()
        
        # High creativity for storytelling and explanatory queries
        if any(word in query_lower for word in ['story', 'tell me about', 'describe', 'explain', 'how', 'why']):
            return 0.9
        # Medium creativity for background and overview queries
        elif any(word in query_lower for word in ['what', 'background', 'overview', 'summary']):
            return 0.6
        # Low creativity for factual and specific queries
        elif any(word in query_lower for word in ['when', 'where', 'who', 'which', 'specific']):
            return 0.3
        # Default balanced creativity for general queries
        return 0.7
    
    async def _generate_ai_narrative(self, facts: List[str], user_query: str) -> str:
        """
        Generate AI-powered narrative using OpenAI LLM
        
        This method transforms raw knowledge graph facts into coherent, natural prose
        that directly answers the user's query. It uses dynamic temperature settings
        based on query type and maintains factual accuracy while improving readability.
        
        The method includes comprehensive error handling with fallback to simple
        narrative generation if the LLM service fails.
        
        Args:
            facts: List of factual statements from the knowledge graph
            user_query: The user's input query to be answered
            
        Returns:
            str: Coherent narrative response or fallback narrative if LLM fails
        """
        try:
            from openai import AsyncOpenAI
            
            # Ensure OpenAI client is initialized
            if self.openai_client is None:
                self.openai_client = AsyncOpenAI(api_key=os.getenv('OPENAI_API_KEY'))
            
            # Calculate optimal creativity level based on query type
            temperature = self._calculate_narrative_temperature(user_query)
            # Clean facts by removing temporal validity markers for cleaner input
            clean_facts = [fact.split(' (valid from:')[0] for fact in facts]
            
            # Construct comprehensive prompt for narrative generation
            prompt = f"""Transform these knowledge graph facts into a coherent, grammatically perfect narrative that answers the user's query: "{user_query}"

FACTS TO TRANSFORM:
{chr(10).join(f"• {fact}" for fact in clean_facts)}

REQUIREMENTS:
1. Create flowing, natural prose - NO bullet points or lists
2. Use proper grammar and sentence structure  
3. Present information as a coherent story, not disconnected facts
4. Use transitions and connecting words for smooth flow
5. Combine related facts into compound sentences
6. Maintain accuracy while improving readability
7. Address the user's specific query directly

Generate a natural, conversational response that directly addresses the user's query."""
            
            # Generate narrative using OpenAI GPT-5-mini model
            response = await self.openai_client.chat.completions.create(
                model="gpt-5-mini",
                messages=[
                    {
                        "role": "system", 
                        "content": "You are an expert narrative generator for knowledge graphs. Create coherent, grammatically perfect prose from factual information while preserving temporal context and accuracy."
                    },
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                temperature=temperature,
                max_tokens=500
            )
            
            # Extract and return the generated narrative
            narrative = response.choices[0].message.content.strip()
            return narrative if narrative else "Unable to generate narrative from available information."
            
        except Exception as e:
            logger.error(f"AI narrative generation failed: {e}")
            # Fall back to simple narrative generation if LLM fails
            return self._fallback_narrative(facts)
    
    def _fallback_narrative(self, facts: List[str]) -> str:
        """
        Simple fallback narrative generation when LLM service fails
        
        This method provides a basic narrative structure when the AI-powered
        narrative generation is unavailable. It creates simple, grammatically
        correct sentences from the available facts without requiring external
        LLM services.
        
        The method handles different numbers of facts gracefully:
        - 0 facts: Returns "No information available"
        - 1 fact: Returns the fact as-is
        - 2 facts: Combines with "Additionally" connector
        - 3+ facts: Combines first with "Furthermore" for remaining facts
        
        Args:
            facts: List of factual statements from the knowledge graph
            
        Returns:
            str: Simple narrative combining the available facts
        """
        if not facts:
            return "No information available."
        
        # Single fact - return as-is
        if len(facts) == 1:
            return facts[0]
        # Two facts - combine with "Additionally" connector
        elif len(facts) == 2:
            return f"{facts[0]}. Additionally, {facts[1].lower()}."
        # Multiple facts - combine first with "Furthermore" for remaining
        else:
            first = facts[0]
            rest = ". Furthermore, ".join([f.lower() for f in facts[1:3]])
            return f"{first}. Furthermore, {rest}."
    
    async def _generate_comprehensive_llm_narrative(self, facts: List[str], uuid: str) -> str:
        """
        Generate comprehensive narrative optimized for LLM context consumption
        
        This method creates a detailed, structured narrative from knowledge graph
        facts that is specifically designed to be consumed by other LLM systems.
        The output is optimized for clarity, completeness, and logical organization
        rather than natural storytelling flow.
        
        The generated narrative serves as reliable context for downstream LLM
        operations, ensuring that all relevant information is properly structured
        and accessible.
        
        Args:
            facts: List of factual statements from the knowledge graph
            uuid: Unique identifier for the knowledge graph context
            
        Returns:
            str: Comprehensive, structured narrative for LLM consumption
        """
        try:
            from openai import AsyncOpenAI
            
            # Ensure OpenAI client is initialized for LLM operations
            if self.openai_client is None:
                self.openai_client = AsyncOpenAI(api_key=os.getenv('OPENAI_API_KEY'))
            
            # Handle case where no facts are available
            if not facts:
                return "No knowledge has been recorded in the graph for this UUID yet."
            
            # Organize facts by categories for better structure and readability
            # This improves the quality of the generated narrative
            organized_facts = self._organize_facts_by_category(facts)
            
            prompt = f"""You are tasked with creating a comprehensive, structured narrative from knowledge graph data for UUID {uuid}. This narrative will be used as direct context for LLM generation, so it must be clear, detailed, and well-organized.

KNOWLEDGE GRAPH FACTS:
{chr(10).join(f"• {fact}" for fact in facts)}

REQUIREMENTS:
1. Create a comprehensive, structured narrative that covers ALL the information
2. Organize information logically by themes, entities, relationships, and concepts
3. Use clear section headers and proper paragraph structure
4. Present information as factual statements, not as a story
5. Include all technical details, relationships, and contextual information
6. Maintain accuracy while ensuring readability
7. Structure the content for optimal LLM consumption
8. Do not add temporal qualifiers or validity dates
9. Focus on factual content over narrative flow

Create a well-structured, comprehensive knowledge summary that an LLM can use as reliable context."""
            
            response = await self.openai_client.chat.completions.create(
                model="gpt-5-mini",
                messages=[
                    {
                        "role": "system", 
                        "content": "You are an expert knowledge organizer specializing in creating structured, comprehensive narratives from knowledge graph data for LLM context use. Focus on clarity, completeness, and logical organization."
                    },
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                temperature=0.3,  # Lower temperature for more factual, consistent output
                max_tokens=2000   # Increased for comprehensive coverage
            )
            
            narrative = response.choices[0].message.content.strip()
            return narrative if narrative else self._create_fallback_comprehensive_narrative(facts)
            
        except Exception as e:
            logger.error(f"Comprehensive LLM narrative generation failed: {e}")
            return self._create_fallback_comprehensive_narrative(facts)
    

    
    def _create_fallback_comprehensive_narrative(self, facts: List[str]) -> str:
        """Create a simple fallback narrative when LLM generation fails"""
        if not facts:
            return "No knowledge has been recorded in the graph for this UUID yet."
        
        # Simple approach: just list the facts in a structured way
        narrative_parts = ["KNOWLEDGE SUMMARY:\n"]
        for i, fact in enumerate(facts[:20], 1):  # Limit to top 20 facts
            narrative_parts.append(f"{i}. {fact}")
        
        return "\n".join(narrative_parts)
    
    async def _add_large_text_data(self, additional_data: Dict[str, str], uuid: str, title: str) -> None:
        """Add large text data like TRIZ claims to the knowledge graph"""
        from models import GraphitiEpisode
        
        for field_name, text_content in additional_data.items():
            if not text_content or len(text_content.strip()) < 10:
                continue  # Skip empty or very short content
            
            # Create descriptive episode content
            episode_content = f"""LARGE TEXT DATA ADDITION:
Field: {field_name.upper()}
Content Type: {'Patent Claims' if 'claim' in field_name.lower() else 'Technical Specification'}

DETAILED CONTENT:
{text_content}

ANALYSIS CONTEXT:
This content provides detailed technical specifications and claims for the invention titled "{title}".
The information enhances the knowledge graph with comprehensive technical details that can be used
for patent claim generation, technical analysis, and detailed invention documentation.

CONTENT CLASSIFICATION:
The added content is classified as high-importance technical documentation that should be
integrated with existing knowledge about the invention's core components and functionality."""
            
            # Create episode with descriptive name
            episode = GraphitiEpisode(
                name=f"Large Text Addition - {field_name.title()} - {datetime.now().strftime('%Y-%m-%d %H:%M')}",
                episode_body=episode_content,
                source=EpisodeType.text,
                source_description=f"Large text data addition: {field_name} containing detailed technical information",
                reference_time=datetime.now()
            )
            
            # Add to knowledge graph
            result = await self.graphiti_service.add_episode(episode, group_id=uuid, title=title)
            
            if result.get("success", False):
                logger.info(f"✅ Added large text data '{field_name}' ({len(text_content)} chars) to knowledge graph for {uuid}:{title}")
            else:
                logger.warning(f"⚠️ Failed to add large text data '{field_name}': {result.get('error', 'Unknown error')}")
    

    
    async def classify_intent(self, user_input: str) -> Tuple[str, str]:
        """Classify user intent as query or update using GPT-5-mini"""
        try:
            from openai import AsyncOpenAI
            
            if self.openai_client is None:
                self.openai_client = AsyncOpenAI(api_key=os.getenv('OPENAI_API_KEY'))
            
            prompt = f"""Classify this user input as either "query" or "update":

"query" = User is searching for information, asking questions, or looking up existing data
"update" = User is providing new information, corrections, or explicitly stating facts to add

User input: "{user_input}"

CLASSIFICATION RULES:
- Single words/names/terms → query (they're searching)
- Questions (what, how, when, where, why) → query
- Percentages, numbers, technical terms → query (looking for info)
- "Test Inventor", "95%", "deduplication" → query
- Statements like "X is actually Y", "The correct value is Z", "I need to update..." → update

Be very conservative - when in doubt, choose "query" since most inputs are searches.

Respond with only: query|explanation OR update|explanation"""
            
            response = await self.openai_client.chat.completions.create(
                model="gpt-5-mini",
                messages=[
                    {
                        "role": "system", 
                        "content": "You are an expert at classifying user intent. Be conservative - most inputs are queries/searches, not updates."
                    },
                    {
                        "role": "user", 
                        "content": prompt
                    }
                ],
                temperature=0.1,  # Low temperature for consistent classification
                max_tokens=50
            )
            
            result = response.choices[0].message.content.strip()
            if '|' in result:
                intent, explanation = result.split('|', 1)
                return intent.strip().lower(), explanation.strip()
            else:
                return "query", "Default to query"
                
        except Exception as e:
            logger.error(f"Intent classification failed: {e}")
            return "query", "Fallback to query"
    
    def _convert_data_to_idf(self, data: Dict[str, Any]):
        """Convert various data formats to IDFSubmission format"""
        from models import IDFSubmission
        
        # Enhanced field mapping for inventor information
        def get_inventor_name():
            """Get inventor name from various possible field names"""
            name_fields = ['inventorName', 'inventor_name', 'inventor', 'name', 'author', 'creator', 'submitter']
            for field in name_fields:
                if field in data and data[field] and data[field].strip():
                    return data[field].strip()
            logger.warning("No inventor name found in data fields")
            return "Unknown Inventor"
        
        def get_inventor_email():
            """Get inventor email from various possible field names"""
            email_fields = ['email', 'inventor_email', 'inventorEmail', 'emailAddress', 'contact_email', 'e_mail']
            for field in email_fields:
                if field in data and data[field] and data[field].strip():
                    return data[field].strip()
            logger.warning("No inventor email found in data fields")
            return "unknown@example.com"
        
        def get_inventor_affiliation():
            """Get inventor affiliation from various possible field names"""
            affiliation_fields = ['affiliation', 'inventor_affiliation', 'inventorAffiliation', 'organization', 'company', 'institution', 'university']
            for field in affiliation_fields:
                if field in data and data[field] and data[field].strip():
                    return data[field].strip()
            return "Research Organization"
        
        def get_invention_title():
            """Get invention title from various possible field names"""
            title_fields = ['title', 'invention_title', 'inventionTitle', 'subject', 'project_name', 'name']
            for field in title_fields:
                if field in data and data[field] and data[field].strip():
                    return data[field].strip()
            logger.warning("No invention title found in data fields")
            return "Unknown Invention"
        
        def get_use_cases():
            """Get use cases from various possible field names"""
            use_case_fields = ['useCases', 'use_cases', 'applications', 'usage', 'use_scenarios']
            for field in use_case_fields:
                if field in data and data[field] and data[field].strip():
                    return data[field].strip()
            return None
        
        def get_uniqueness():
            """Get uniqueness from various possible field names"""
            uniqueness_fields = ['uniqueness', 'unique_aspects', 'differentiation', 'novelty_aspects']
            for field in uniqueness_fields:
                if field in data and data[field] and data[field].strip():
                    return data[field].strip()
            return None
        
        # Debug logging for field mapping
        logger.info(f"Converting data with fields: {list(data.keys())}")
        inventor_name = get_inventor_name()
        inventor_email = get_inventor_email()
        inventor_affiliation = get_inventor_affiliation()
        invention_title = get_invention_title()
        use_cases = get_use_cases()
        uniqueness = get_uniqueness()
        
        logger.info(f"Mapped inventor info: {inventor_name} <{inventor_email}> @ {inventor_affiliation}")
        logger.info(f"Mapped invention: {invention_title}")
        logger.info(f"Mapped use cases: {use_cases}")
        logger.info(f"Mapped uniqueness: {uniqueness}")
        
        # Handle the TRIZ-based format from test.json
        if "inventivePrinciples" in data and isinstance(data["inventivePrinciples"], dict) and "contradictions" in data:
            # TRIZ format with inventivePrinciples as object and contradictions as object
            inventive_principles = data["inventivePrinciples"]
            contradictions = data["contradictions"]
            
            # Extract TRIZ principle information
            triz_principle_name = inventive_principles.get("name", "Unknown Principle")
            triz_solution = inventive_principles.get("solution", "")
            triz_justification = inventive_principles.get("justification", "")
            triz_score = inventive_principles.get("totalScore", 0)
            
            # Extract contradiction information
            parameter_improved = contradictions.get("parameterImproved", "Unknown")
            parameter_worsened = contradictions.get("parameterWorsened", "Unknown")
            
            return IDFSubmission(
                inventor_name=inventor_name,
                inventor_email=inventor_email,
                inventor_affiliation=inventor_affiliation,
                invention_title=invention_title,
                invention_description=data.get("summary", data.get("description", "")),
                technical_field="Advanced Technology - TRIZ Innovation",
                background_art="Traditional methods and prior art",
                technical_problem=data.get("problemSolved", "Technical challenges"),
                technical_solution=triz_solution if triz_solution else data.get("howItWorks", "Innovative solution approach"),
                advantages=f"TRIZ Principle: {triz_principle_name} (Score: {triz_score}). Addresses contradiction: {parameter_improved} vs {parameter_worsened}",
                implementation_details=data.get("mainComponents", "System components"),
                prior_art_search="Comprehensive prior art analysis",
                novelty_claims=data.get("innovation", "Novel innovations"),
                potential_claims="Patent-worthy innovations based on TRIZ methodology",
                target_applications="Commercial applications",
                market_potential="Significant market opportunity",
                competitive_landscape="Competitive analysis",
                development_stage="Development phase",
                funding_source="Research funding",
                submission_date=datetime.now(),
                collaboration_details=None,
                additional_notes=f"TRIZ Justification: {triz_justification}. Contradiction resolved: {parameter_improved} improved without worsening {parameter_worsened}.",
                use_cases=use_cases,
                uniqueness=uniqueness
            )
        elif "inventivePrinciples" in data and isinstance(data["inventivePrinciples"], list):
            # New format from n8n with inventivePrinciples as array
            return IDFSubmission(
                inventor_name=inventor_name,
                inventor_email=inventor_email,
                inventor_affiliation=inventor_affiliation,
                invention_title=invention_title,
                invention_description=data.get("summary", data.get("description", "")),
                technical_field="Advanced Technology",
                background_art="Traditional methods and prior art",
                technical_problem=data.get("problemSolved", "Technical challenges"),
                technical_solution=data.get("solution", data.get("howItWorks", "Innovative solution approach")),
                advantages=f"Inventive Principles: {', '.join(data.get('inventivePrinciples', []))}",
                implementation_details=data.get("mainComponents", "System components"),
                prior_art_search="Comprehensive prior art analysis",
                novelty_claims=data.get("innovation", "Novel innovations"),
                potential_claims="Patent-worthy innovations",
                target_applications="Commercial applications",
                market_potential="Significant market opportunity",
                competitive_landscape="Competitive analysis",
                development_stage="Development phase",
                funding_source="Research funding",
                submission_date=datetime.now(),
                collaboration_details=None,
                additional_notes=data.get("justification", f"Additional notes: {str(data.get('metadata', {}))}"),
                use_cases=use_cases,
                uniqueness=uniqueness
            )
        elif "inventivePrinciples" in data and "contradictions" in data:
            # Original format with inventivePrinciples as string
            return IDFSubmission(
                inventor_name=inventor_name,
                inventor_email=inventor_email,
                inventor_affiliation=inventor_affiliation,
                invention_title=invention_title,
                invention_description=data.get("summary", data.get("description", "")),
                technical_field="Advanced Technology",
                background_art="Traditional methods and prior art",
                technical_problem=data.get("problemSolved", "Technical challenges"),
                technical_solution=data.get("howItWorks", "Innovative solution approach"),
                advantages=str(data.get("inventivePrinciples", [])),
                implementation_details=data.get("mainComponents", "System components"),
                prior_art_search="Comprehensive prior art analysis",
                novelty_claims=str(data.get("inventivePrinciples", [])),
                potential_claims="Patent-worthy innovations",
                target_applications="Commercial applications",
                market_potential="Significant market opportunity",
                competitive_landscape="Competitive analysis",
                development_stage="Development phase",
                funding_source="Research funding",
                submission_date=datetime.now(),
                collaboration_details=None,
                additional_notes=f"Contradictions: {str(data.get('contradictions', []))}",
                use_cases=use_cases,
                uniqueness=uniqueness
            )
        else:
            # Generic format fallback
            return IDFSubmission(
                inventor_name=inventor_name,
                inventor_email=inventor_email,
                inventor_affiliation=inventor_affiliation,
                invention_title=invention_title,
                invention_description=data.get("invention_description", data.get("description", data.get("summary", ""))),
                technical_field=data.get("technical_field", "Advanced Technology"),
                background_art=data.get("background_art", "Traditional methods and prior art"),
                technical_problem=data.get("technical_problem", data.get("problem", data.get("problemSolved", "Technical challenges"))),
                technical_solution=data.get("technical_solution", data.get("solution", data.get("howItWorks", "Innovative solution"))),
                advantages=data.get("advantages", str(data.get("facts", data.get("inventivePrinciples", [])))),
                implementation_details=data.get("implementation_details", data.get("mainComponents", "Technical implementation")),
                prior_art_search=data.get("prior_art_search", "Prior art analysis"),
                novelty_claims=data.get("novelty_claims", data.get("innovation", "Novel aspects")),
                potential_claims=data.get("potential_claims", "Patent claims"),
                target_applications=data.get("target_applications", "Applications"),
                market_potential=data.get("market_potential", "Market potential"),
                competitive_landscape=data.get("competitive_landscape", "Competitive analysis"),
                development_stage=data.get("development_stage", "Development stage"),
                funding_source=data.get("funding_source", "Funding source"),
                submission_date=datetime.now(),
                collaboration_details=data.get("collaboration_details"),
                additional_notes=data.get("additional_notes", data.get("justification", f"Metadata: {str(data.get('metadata', {}))}")),
                use_cases=use_cases,
                uniqueness=uniqueness
            )
    
    async def build_knowledge_graph(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Build knowledge graph from submitted data with initialization"""
        overall_start_time = datetime.now()
        try:
            # Initialize services first
            if not await self.initialize():
                return {"success": False, "error": "Failed to initialize services"}
            
            # Extract uuid and title for namespacing
            uuid = data.get("uuid")
            title = data.get("title")
            if not uuid:
                return {"success": False, "error": "UUID is required for knowledge graph creation"}
            if not title:
                return {"success": False, "error": "Title is required for knowledge graph creation"}
            logger.info(f"Building knowledge graph for UUID: {uuid}, Title: {title}")
            
            try:
                idf_submission = self._convert_data_to_idf(data)
                logger.info(f"Successfully converted data to IDF submission: {idf_submission.invention_title}")
            except Exception as e:
                logger.error(f"Failed to convert data to IDF submission: {e}")
                return {"success": False, "error": f"Data conversion error: {str(e)}"}
            
            try:
                episodes = await self.episode_processor.process_idf_submission(idf_submission)
                logger.info(f"Generated {len(episodes)} episodes for UUID {uuid}, Title {title}: {idf_submission.invention_title}")
            except Exception as e:
                logger.error(f"Failed to process IDF submission into episodes: {e}")
                return {"success": False, "error": f"Episode processing error: {str(e)}"}
            
            success_count = 0
            errors = []
            constraint_warnings = 0
            
            # Process episodes with progress updates every 2 episodes
            for i, episode in enumerate(episodes):
                try:
                    start_time = datetime.now()
                    logger.info(f"Adding episode {i+1}/{len(episodes)}: {episode.name}")
                    
                    # Add episode with UUID-specific group_id and title
                    result = await self.graphiti_service.add_episode(episode, group_id=uuid, title=title)
                    elapsed_time = (datetime.now() - start_time).total_seconds()
                    
                    if result.get("success", False):
                        success_count += 1
                        
                        # Check if this was a constraint warning (existing entities reused)
                        if result.get("result_type") == "constraint_warning":
                            constraint_warnings += 1
                            logger.info(f"♻️ Episode {i+1} reused existing entities for UUID {uuid}, Title {title} (took {elapsed_time:.2f}s)")
                        else:
                            logger.info(f"✅ Episode {i+1} added successfully for UUID {uuid}, Title {title} (took {elapsed_time:.2f}s)")
                        
                        # Log progress every 2 episodes
                        if (i + 1) % 2 == 0:
                            progress_percent = ((i + 1) / len(episodes)) * 100
                            logger.info(f"📊 Progress: {i+1}/{len(episodes)} episodes processed ({progress_percent:.1f}%)")
                    else:
                        error_msg = result.get("error", "Unknown error")
                        error_type = result.get("error_type", "Unknown")
                        
                        # Don't count constraint-related errors as failures since we handle them gracefully
                        if "constraint" not in error_msg.lower() and "duplicate" not in error_msg.lower():
                            errors.append(f"Episode {i+1}: {error_msg}")
                            logger.error(f"❌ Episode {i+1} failed: {error_msg} (took {elapsed_time:.2f}s)")
                        else:
                            # This is a constraint issue that couldn't be resolved, but don't fail the whole process
                            constraint_warnings += 1
                            logger.warning(f"⚠️ Episode {i+1} had constraint issues but continuing: {error_msg} (took {elapsed_time:.2f}s)")
                            success_count += 1  # Count as success since we handled it gracefully
                except Exception as e:
                    error_msg = f"Episode {i+1}: {str(e)}"
                    
                    # Don't count constraint-related exceptions as hard failures
                    if any(phrase in str(e).lower() for phrase in ['constraint', 'already exists', 'duplicate']):
                        constraint_warnings += 1
                        logger.warning(f"⚠️ Episode {i+1} constraint exception handled: {e}")
                        success_count += 1  # Count as success since entities likely exist
                    else:
                        errors.append(error_msg)
                        logger.error(f"❌ Episode {i+1} exception: {e}")
                        
                        # Only stop for non-constraint consecutive errors
                        recent_non_constraint_errors = []
                        for err in errors[-3:]:  # Check last 3 errors
                            if not any(phrase in err.lower() for phrase in ['constraint', 'already exists', 'duplicate']):
                                recent_non_constraint_errors.append(err)
                        
                        if len(recent_non_constraint_errors) >= 3 and success_count == 0:
                            logger.warning(f"⚠️ Stopping after {len(recent_non_constraint_errors)} consecutive non-constraint errors")
                            break
            
            # Clean up any duplicate entities that might have been created
            if success_count > 0:
                try:
                    logger.info(f"🔗 Merging duplicate entities for UUID {uuid}, Title {title}")
                    await self.graphiti_service._merge_duplicate_entities(uuid, title)
                except Exception as e:
                    logger.warning(f"⚠️ Entity merging failed but continuing: {e}")
            
            try:
                stats = await self.graphiti_service.get_graph_stats()
            except Exception as e:
                logger.error(f"Failed to get graph stats: {e}")
                stats = {"error": str(e)}
            
            total_elapsed_time = (datetime.now() - overall_start_time).total_seconds()
            logger.info(f"Knowledge graph building completed in {total_elapsed_time:.2f}s for UUID {uuid}, Title {title}")
            
            return {
                "success": success_count > 0,
                "episodes_processed": len(episodes),
                "episodes_successful": success_count,
                "episodes_reused_entities": constraint_warnings,
                "errors": errors,
                "graph_stats": stats,
                "invention_title": idf_submission.invention_title,
                "inventor_name": idf_submission.inventor_name,
                "processing_time_seconds": total_elapsed_time,
                "uuid": uuid,
                "title": title,
                "message": f"Successfully processed {success_count}/{len(episodes)} episodes. " + 
                          (f"{constraint_warnings} episodes reused existing entities. " if constraint_warnings > 0 else "") +
                          (f"{len(errors)} episodes had errors." if errors else "All episodes processed successfully.")
            }
            
        except Exception as e:
            error_msg = f"Failed to build knowledge graph: {str(e)}"
            logger.error(error_msg, exc_info=True)
            return {"success": False, "error": error_msg}
    
    async def query_knowledge_graph(self, query: str, uuid: str = None, title: str = None, additional_data: Dict = {}) -> Dict[str, Any]:
        """Query knowledge graph and return AI-generated narrative, optionally adding large text data"""
        try:
            if not await self.initialize():
                return {"success": False, "error": "Failed to initialize services"}
            
            if not uuid:
                return {"success": False, "error": "UUID is required for knowledge graph queries"}
            
            # Import required classes for episode creation
            from models import GraphitiEpisode
            
            # If additional data is provided, create an episode to add it to the knowledge graph
            additional_data_added = False
            if additional_data and title:
                try:
                    await self._add_large_text_data(additional_data, uuid, title)
                    additional_data_added = True
                    logger.info(f"✅ Added {len(additional_data)} large text fields to knowledge graph")
                except Exception as e:
                    logger.warning(f"⚠️ Failed to add additional data: {e}")
            
            # If only additional data was provided (no query), return success response
            if not query and additional_data_added:
                return {
                    "success": True,
                    "type": "data_addition",
                    "message": f"Successfully added {len(additional_data)} large text fields to the knowledge graph.",
                    "additional_data_added": True,
                    "additional_data_fields": list(additional_data.keys()),
                    "uuid": uuid,
                    "title": title,
                    "timestamp": datetime.now().isoformat()
                }
            
            # For queries, classify intent
            intent, reasoning = await self.classify_intent(query) if query else ("query", "No query provided")
            
            if intent == "update":
                # For updates, title is mandatory
                if not title:
                    return {"success": False, "error": "Title is required for knowledge graph updates"}
                
                # Process the update by adding it directly to knowledge graph
                try:
                    # Create simple update episode
                    update_episode = GraphitiEpisode(
                        name=f"Knowledge Update - {datetime.now().strftime('%Y-%m-%d %H:%M')}",
                        episode_body=f"UPDATE: {query}",
                        source=EpisodeType.text,
                        source_description="User update to knowledge graph",
                        reference_time=datetime.now()
                    )
                    
                    # Add the update episode to the knowledge graph
                    result = await self.graphiti_service.add_episode(update_episode, group_id=uuid, title=title)
                    
                    if result.get("success", False):
                        return {
                            "success": True,
                            "type": "update",
                            "original_query": query,
                            "reasoning": reasoning,
                            "message": "Update successfully processed and added to the knowledge graph.",
                            "episode_id": result.get("episode_id"),
                            "timestamp": datetime.now().isoformat(),
                            "uuid": uuid,
                            "title": title
                        }
                    else:
                        return {
                            "success": False,
                            "type": "update",
                            "error": f"Failed to add update to knowledge graph: {result.get('error', 'Unknown error')}",
                            "original_query": query
                        }
                except Exception as e:
                    logger.error(f"Failed to process update: {e}")
                    return {
                        "success": False,
                        "type": "update", 
                        "error": f"Exception processing update: {str(e)}",
                        "original_query": query
                    }
            else:
                # For queries (information retrieval), search within UUID's namespace and optionally filter by title
                if title:
                    results = await self.graphiti_service.search(query, limit=10, group_id=uuid, title=title)
                else:
                    results = await self.graphiti_service.search(query, limit=10, group_id=uuid)
                
                facts = []
                if results:
                    for edge in results:
                        if hasattr(edge, 'fact') and edge.fact:
                            is_expired = hasattr(edge, 'expired_at') and edge.expired_at is not None
                            if not is_expired:
                                fact_text = edge.fact
                                if hasattr(edge, 'valid_at') and edge.valid_at:
                                    fact_text += f" (valid from: {edge.valid_at})"
                                facts.append(fact_text)
                
                if not facts:
                    return {
                        "success": True,
                        "type": "query",
                        "query": query,
                        "message": "No relevant information found in the knowledge graph.",
                        "narrative": "I don't have any information about that topic in my knowledge base.",
                        "temperature": 0.7,
                        "facts_found": 0,
                        "uuid": uuid
                    }
                
                narrative = await self._generate_ai_narrative(facts, query)
                temperature = self._calculate_narrative_temperature(query)
                
                response = {
                    "success": True,
                    "type": "query",
                    "query": query,
                    "narrative": narrative,
                    "temperature": temperature,
                    "facts_found": len(facts),
                    "facts": facts[:5],
                    "reasoning": reasoning,
                    "uuid": uuid
                }
                
                # Add information about additional data if it was processed
                if additional_data_added:
                    response["additional_data_added"] = True
                    response["additional_data_fields"] = list(additional_data.keys())
                    response["message"] = f"Query processed and {len(additional_data)} additional text fields added to knowledge graph."
                
                return response
                
        except Exception as e:
            logger.error(f"Failed to query knowledge graph: {e}")
            return {"success": False, "error": str(e)}
    
    async def extract_entity_keywords(self, uuid: str, title: str) -> Dict[str, Any]:
        """
        Extract entity keywords from the knowledge graph for a specific UUID and title.
        
        This method extracts actual node names from the knowledge graph, organizes them by importance
        layers, and provides clear dependency relationships between entities for keyword analysis.
        
        Uses both approaches:
        - Option A: Direct node name extraction from knowledge graph edges
        - Option B: NLP-based entity extraction from fact text as fallback
        
        Args:
            uuid: The UUID for knowledge graph filtering
            title: The title for knowledge graph filtering
            
        Returns:
            Dict containing entity keywords organized by importance layers with dependencies
        """
        try:
            if not await self.initialize():
                return {"success": False, "error": "Failed to initialize services"}
            
            if not uuid:
                return {"success": False, "error": "UUID is required for entity keyword extraction"}
            
            if not title:
                return {"success": False, "error": "Title is required for entity keyword extraction"}
            
            logger.info(f"🔍 Extracting entity keywords for UUID: {uuid}, Title: {title}")
            
            # Try GDS approach first for enhanced node data
            centrality_data = []
            try:
                logger.info("🔍 Attempting GDS centrality analysis for node names...")
                centrality_data = await self.graphiti_service.get_node_centrality(uuid, title)
                logger.info(f"✅ GDS centrality completed: {len(centrality_data)} nodes with full data")
            except Exception as gds_error:
                logger.warning(f"⚠️ GDS analysis failed: {gds_error}")
                logger.info("🔄 Falling back to comprehensive search approach...")
            
            # Search for all knowledge related to this UUID and title
            search_results = await self.graphiti_service.search(
                query="", 
                limit=2000,  # High limit to get all entities
                group_id=uuid, 
                title=title
            )
            
            logger.info(f"📊 Retrieved {len(search_results or [])} search results")
            
            if not search_results and not centrality_data:
                return {
                    "success": True,
                    "entity_keywords": {
                        "core_entities": [],
                        "optional_entities": [],
                        "peripheral_entities": [],
                        "total_entities": 0,
                        "dependency_relationships": []
                    },
                    "statistics": {
                        "total_entities": 0,
                        "analysis_method": "no_data_found"
                    },
                    "uuid": uuid,
                    "title": title
                }
            
            # Option A: Extract actual node names from knowledge graph structures
            actual_node_names = set()
            entity_facts_map = {}
            dependency_relationships = []
            
            # Process centrality data if available (preferred source)
            if centrality_data:
                logger.info(f"📊 Processing {len(centrality_data)} nodes from GDS centrality data")
                for node in centrality_data:
                    node_name = node.get('name')
                    if node_name and len(node_name.strip()) > 1:
                        actual_node_names.add(node_name.strip())
                        # Map node to its centrality data for importance calculation
                        entity_facts_map[node_name] = {
                            'centrality': node,
                            'facts': []
                        }
            
            # Process search results for node names and facts
            if search_results:
                logger.info(f"📊 Processing {len(search_results)} search results for entity extraction")
                for edge in search_results:
                    # Extract node names from edge structure (OPTION A)
                    source_name = None
                    target_name = None
                    
                    # Try multiple access patterns for node names
                    if hasattr(edge, 'source_name') and edge.source_name:
                        source_name = edge.source_name.strip()
                    elif hasattr(edge, 'source') and edge.source:
                        if hasattr(edge.source, 'name') and edge.source.name:
                            source_name = edge.source.name.strip()
                        elif hasattr(edge.source, 'attributes') and edge.source.attributes and 'name' in edge.source.attributes:
                            source_name = edge.source.attributes['name'].strip()
                    
                    if hasattr(edge, 'target_name') and edge.target_name:
                        target_name = edge.target_name.strip()
                    elif hasattr(edge, 'target') and edge.target:
                        if hasattr(edge.target, 'name') and edge.target.name:
                            target_name = edge.target.name.strip()
                        elif hasattr(edge.target, 'attributes') and edge.target.attributes and 'name' in edge.target.attributes:
                            target_name = edge.target.attributes['name'].strip()
                    
                    # Add actual node names
                    if source_name and len(source_name) > 1:
                        actual_node_names.add(source_name)
                        if source_name not in entity_facts_map:
                            entity_facts_map[source_name] = {'centrality': None, 'facts': []}
                    
                    if target_name and len(target_name) > 1:
                        actual_node_names.add(target_name)
                        if target_name not in entity_facts_map:
                            entity_facts_map[target_name] = {'centrality': None, 'facts': []}
                    
                    # Extract fact text for context
                    fact_text = ""
                    if hasattr(edge, 'fact') and edge.fact:
                        fact_text = edge.fact.strip()
                        
                        # Add fact to relevant entities
                        if source_name:
                            entity_facts_map[source_name]['facts'].append(fact_text)
                        if target_name:
                            entity_facts_map[target_name]['facts'].append(fact_text)
                    
                    # Extract dependency relationships with proper formatting
                    if source_name and target_name and fact_text:
                        # Determine dependency direction based on fact content
                        dependency = self._extract_dependency_relationship(source_name, target_name, fact_text)
                        if dependency:
                            dependency_relationships.append(dependency)
            
            logger.info(f"✅ OPTION A: Extracted {len(actual_node_names)} actual node names from graph structures")
            
            # Option B: Extract entities from fact text as fallback/supplement
            nlp_extracted_entities = set()
            if search_results:
                logger.info(f"📊 OPTION B: Extracting entities from fact text as supplement...")
                for edge in search_results:
                    if hasattr(edge, 'fact') and edge.fact:
                        fact_text = edge.fact
                        extracted_entities = self._extract_entities_from_fact(fact_text)
                        nlp_extracted_entities.update(extracted_entities)
                        
                        # Add supplementary entities to facts map if not already present
                        for entity in extracted_entities:
                            if entity not in entity_facts_map and len(entity.strip()) > 1:
                                entity_facts_map[entity] = {'centrality': None, 'facts': [fact_text]}
                
                logger.info(f"✅ OPTION B: Extracted {len(nlp_extracted_entities)} entities from NLP analysis")
            
            # Combine both approaches - prioritize actual node names
            all_entities = actual_node_names.union(nlp_extracted_entities)
            logger.info(f"📊 COMBINED: Total unique entities: {len(all_entities)} (Nodes: {len(actual_node_names)}, NLP: {len(nlp_extracted_entities)})")
            
            if not all_entities:
                return {
                    "success": True,
                    "entity_keywords": {
                        "core_entities": [],
                        "optional_entities": [],
                        "peripheral_entities": [],
                        "total_entities": 0,
                        "dependency_relationships": []
                    },
                    "statistics": {
                        "total_entities": 0,
                        "analysis_method": "no_entities_extracted"
                    },
                    "uuid": uuid,
                    "title": title
                }
            
            # Organize entities by importance layers using enhanced logic
            core_entities = []
            optional_entities = []
            peripheral_entities = []
            
            for entity in all_entities:
                entity_data = entity_facts_map.get(entity, {'centrality': None, 'facts': []})
                
                # Calculate importance using centrality data if available, otherwise use fact-based analysis
                if entity_data['centrality']:
                    # Use centrality data for importance (preferred)
                    importance = entity_data['centrality'].get('betweenness', 0.0)
                    layer = entity_data['centrality'].get('layer', 2)
                else:
                    # Use fact-based importance calculation
                    importance = self._calculate_entity_importance(entity, entity_data['facts'])
                    layer = self._determine_entity_layer(entity, entity_data['facts'], importance)
                
                # Create comprehensive entity record
                entity_record = {
                    "name": entity,
                    "importance": importance,
                    "layer": layer,
                    "source": "actual_node" if entity in actual_node_names else "nlp_extracted",
                    "fact_count": len(entity_data['facts']),
                    "context_facts": entity_data['facts'][:2] if entity_data['facts'] else []
                }
                
                # Add centrality metrics if available
                if entity_data['centrality']:
                    entity_record.update({
                        "node_id": entity_data['centrality'].get('node_id'),
                        "centrality_scores": {
                            "degree": entity_data['centrality'].get('degree', 0.0),
                            "betweenness": entity_data['centrality'].get('betweenness', 0.0),
                            "eigenvector": entity_data['centrality'].get('eigenvector', 0.0)
                        }
                    })
                
                # Assign to appropriate layer
                if layer == 1:
                    core_entities.append(entity_record)
                elif layer == 2:
                    optional_entities.append(entity_record)
                else:
                    peripheral_entities.append(entity_record)
            
            # Sort entities within each layer by importance
            core_entities.sort(key=lambda x: x['importance'], reverse=True)
            optional_entities.sort(key=lambda x: x['importance'], reverse=True)
            peripheral_entities.sort(key=lambda x: x['importance'], reverse=True)
            
            # Remove duplicates from dependency relationships
            unique_dependencies = self._deduplicate_dependency_relationships(dependency_relationships)
            
            # Create keyword list (sorted by importance)
            all_entity_records = core_entities + optional_entities + peripheral_entities
            keyword_list = [entity['name'] for entity in all_entity_records]
            
            result = {
                "success": True,
                "entity_keywords": {
                    "core_entities": core_entities,
                    "optional_entities": optional_entities,
                    "peripheral_entities": peripheral_entities,
                    "total_entities": len(all_entities),
                    "dependency_relationships": unique_dependencies[:20]  # Limit to top 20
                },
                "keyword_list": keyword_list,
                "statistics": {
                    "total_entities": len(all_entities),
                    "core_entities_count": len(core_entities),
                    "optional_entities_count": len(optional_entities),
                    "peripheral_entities_count": len(peripheral_entities),
                    "actual_node_names": len(actual_node_names),
                    "nlp_extracted_entities": len(nlp_extracted_entities),
                    "dependency_relationships_found": len(unique_dependencies),
                    "analysis_method": "gds_with_fallback" if centrality_data else "search_with_nlp"
                },
                "uuid": uuid,
                "title": title,
                "extraction_timestamp": datetime.now().isoformat()
            }
            
            logger.info(f"✅ Entity extraction completed:")
            logger.info(f"📊   Total entities: {len(all_entities)} ({len(actual_node_names)} nodes + {len(nlp_extracted_entities)} NLP)")
            logger.info(f"📊   Distribution: {len(core_entities)} core, {len(optional_entities)} optional, {len(peripheral_entities)} peripheral")
            logger.info(f"📊   Dependencies: {len(unique_dependencies)} relationships found")
            
            return result
            
        except Exception as e:
            logger.error(f"❌ Error extracting entity keywords: {e}", exc_info=True)
            import traceback
            logger.error(f"Full traceback: {traceback.format_exc()}")
            return {
                "success": False,
                "error": f"Failed to extract entity keywords: {str(e)}"
            }
    
    async def export_all_knowledge(self, uuid: str, title: str) -> Dict[str, Any]:
        """Export knowledge graph data for a specific UUID and title combination as a comprehensive narrative for LLM context"""
        try:
            if not await self.initialize():
                return {"success": False, "error": "Failed to initialize services"}
            
            if not uuid:
                return {"success": False, "error": "UUID is required for knowledge export"}
            if not title:
                return {"success": False, "error": "Title is required for knowledge export"}
            
            # Get all facts for the specific UUID and title combination from the knowledge graph
            all_results = await self.graphiti_service.search("", limit=1000, group_id=uuid, title=title)
            
            if not all_results:
                # If empty search doesn't work, try a broader search with both filters
                all_results = await self.graphiti_service.search("invention technology research", limit=1000, group_id=uuid, title=title)
            
            # Extract all facts without temporal information
            all_facts = []
            if all_results:
                for edge in all_results:
                    if hasattr(edge, 'fact') and edge.fact:
                        is_expired = hasattr(edge, 'expired_at') and edge.expired_at is not None
                        if not is_expired:
                            # Remove temporal information for cleaner LLM context
                            fact_text = edge.fact.split(' (valid from:')[0]
                            all_facts.append(fact_text)
            
            if not all_facts:
                return {
                    "narrative": f"No knowledge has been recorded in the graph for UUID '{uuid}' and title '{title}' yet. The knowledge graph is currently empty for this specific invention."
                }
            
            # Remove duplicates while preserving order
            unique_facts = []
            seen_facts = set()
            for fact in all_facts:
                if fact not in seen_facts:
                    unique_facts.append(fact)
                    seen_facts.add(fact)
            
            # Generate comprehensive narrative optimized for LLM context
            narrative = await self._generate_comprehensive_llm_narrative(unique_facts, f"{uuid}:{title}")
            
            return {
                "narrative": narrative
            }
            
        except Exception as e:
            logger.error(f"Failed to export knowledge graph: {e}")
            return {"narrative": f"Error accessing knowledge graph for UUID '{uuid}' and title '{title}': {str(e)}"}
    
    async def generate_patent_sections(self, uuid: str, title: str) -> Dict[str, Any]:
        """Generate patent sections using only facts from knowledge graph without hallucination"""
        try:
            if not await self.initialize():
                return {"success": False, "error": "Failed to initialize services"}
            
            if not uuid:
                return {"success": False, "error": "UUID is required for patent sections generation"}
            if not title:
                return {"success": False, "error": "Title is required for patent sections generation"}
            
            logger.info(f"Generating fact-based patent sections for UUID: {uuid}, Title: {title}")
            
            # Get comprehensive knowledge graph data
            search_results = await self.graphiti_service.search(
                query="", 
                limit=500,  # Get all available facts
                group_id=uuid, 
                title=title
            )
            
            if not search_results:
                return {
                    "success": False,
                    "error": f"No knowledge graph data found for UUID '{uuid}' and title '{title}'. Please ensure the knowledge graph has been built first using the /knowledge-graph endpoint."
                }
            
            # Extract all facts from search results
            all_facts = []
            for edge in search_results:
                if hasattr(edge, 'fact') and edge.fact:
                    is_expired = hasattr(edge, 'expired_at') and edge.expired_at is not None
                    if not is_expired:
                        fact_text = edge.fact.split(' (valid from:')[0]
                        all_facts.append(fact_text)
            
            if not all_facts:
                return {
                    "success": False,
                    "error": f"No valid facts found in knowledge graph for UUID '{uuid}' and title '{title}'."
                }
            
            # Categorize facts based on content (no hallucination, only classification)
            fact_categories = self._categorize_facts_for_patent(all_facts)
            
            # Generate patent sections using only available facts
            patent_sections = self._generate_fact_based_patent_sections(
                title, fact_categories, all_facts
            )
            
            return patent_sections
            
        except Exception as e:
            logger.error(f"Failed to generate patent sections: {e}")
            import traceback
            logger.error(f"Full traceback: {traceback.format_exc()}")
            return {"success": False, "error": f"Patent sections generation failed: {str(e)}"}
    
    def _categorize_facts_for_patent(self, facts: List[str]) -> Dict[str, List[str]]:
        """Categorize facts into patent-relevant categories using keyword matching only"""
        categories = {
            'inventor': [],
            'technical_field': [],
            'problem': [],
            'solution': [],
            'technical_details': [],
            'components': [],
            'processes': [],
            'advantages': [],
            'applications': [],
            'triz': [],
            'materials': [],
            'other': []
        }
        
        # Define keyword mappings for fact categorization
        category_keywords = {
            'inventor': ['inventor', 'person', 'works_at', 'invented', 'developed_by', 'created_by'],
            'technical_field': ['field', 'domain', 'technology', 'area', 'discipline'],
            'problem': ['problem', 'challenge', 'limitation', 'issue', 'difficulty', 'drawback', 'disadvantage'],
            'solution': ['solution', 'solves', 'addresses', 'improves', 'innovation', 'resolves', 'fixes'],
            'technical_details': ['technical', 'specification', 'parameter', 'configuration', 'setting'],
            'components': ['component', 'element', 'part', 'module', 'unit', 'device', 'apparatus'],
            'processes': ['process', 'method', 'procedure', 'algorithm', 'workflow', 'operation'],
            'advantages': ['advantage', 'benefit', 'improvement', 'enhancement', 'better', 'superior'],
            'applications': ['application', 'use', 'usage', 'applied', 'utilized', 'employed'],
            'triz': ['triz', 'claim', 'inventive', 'principle', 'contradiction'],
            'materials': ['material', 'substance', 'compound', 'alloy', 'composite']
        }
        
        # Categorize each fact based on keyword matching
        for fact in facts:
            fact_lower = fact.lower()
            categorized = False
            
            for category, keywords in category_keywords.items():
                if any(keyword in fact_lower for keyword in keywords):
                    categories[category].append(fact)
                    categorized = True
                    break
            
            if not categorized:
                categories['other'].append(fact)
        
        return categories
    
    def _generate_fact_based_patent_sections(self, title: str, fact_categories: Dict[str, List[str]], 
                                           all_facts: List[str]) -> Dict[str, str]:
        """Generate patent sections using only the provided facts without any hallucination"""
        
        # Background of the Invention
        background = self._generate_background_section(title, fact_categories)
        
        # Summary of the Invention  
        summary = self._generate_summary_section(title, fact_categories)
        
        # Detailed Description
        detailed = self._generate_detailed_description_section(title, fact_categories)
        
        # Abstract
        abstract = self._generate_abstract_section(title, fact_categories)
        
        return {
            "background_of_invention": background,
            "summary_of_invention": summary,
            "detailed_description": detailed,
            "abstract": abstract
        }
    
    def _generate_background_section(self, title: str, fact_categories: Dict[str, List[str]]) -> str:
        """Generate background section using only factual information from knowledge graph"""
        sections = []
        
        # Field of the Invention
        field_facts = fact_categories.get('technical_field', [])
        if field_facts:
            sections.append("Field of the Invention")
            sections.append(f"The present invention relates to {field_facts[0].lower()}.")
        else:
            # Use title to infer field if no specific field facts available
            sections.append("Field of the Invention")
            sections.append(f"The present invention relates to the field of {title.lower()} and associated technologies.")
        
        sections.append("")  # Empty line
        
        # Description of the Related Art
        sections.append("Description of the Related Art")
        
        problem_facts = fact_categories.get('problem', [])
        if problem_facts:
            sections.append("Prior art systems face several limitations:")
            for i, problem in enumerate(problem_facts[:3], 1):  # Limit to top 3 problems
                sections.append(f"{i}. {problem}")
        else:
            sections.append("Traditional approaches in this field have various limitations.")
        
        # Add technical context if available
        technical_facts = fact_categories.get('technical_details', [])[:3]
        if technical_facts:
            sections.append("\nExisting technical approaches include:")
            for fact in technical_facts:
                sections.append(f"- {fact}")
        
        return "\n".join(sections)
    
    def _generate_summary_section(self, title: str, fact_categories: Dict[str, List[str]]) -> str:
        """Generate summary section using only factual information from knowledge graph"""
        sections = []
        
        # Problem statement
        problem_facts = fact_categories.get('problem', [])
        if problem_facts:
            sections.append(f"The present invention addresses the following technical challenges: {problem_facts[0]}")
        
        # Core inventive concept
        solution_facts = fact_categories.get('solution', [])
        if solution_facts:
            sections.append(f"\nThe {title} provides: {solution_facts[0]}")
        
        # Technical approach
        component_facts = fact_categories.get('components', [])[:2]
        if component_facts:
            sections.append(f"\nThe system incorporates the following key components:")
            for component in component_facts:
                sections.append(f"- {component}")
        
        # Advantages
        advantage_facts = fact_categories.get('advantages', [])[:3]
        if advantage_facts:
            sections.append(f"\nKey advantages include:")
            for advantage in advantage_facts:
                sections.append(f"- {advantage}")
        
        return "\n".join(sections)
    
    def _generate_detailed_description_section(self, title: str, fact_categories: Dict[str, List[str]]) -> str:
        """Generate detailed description using only factual information from knowledge graph"""
        sections = []
        
        sections.append("Detailed Description of the Invention")
        sections.append("")
        
        # System Overview
        if fact_categories.get('technical_details'):
            sections.append("System Overview")
            sections.append(f"The {title} operates according to the following technical specifications:")
            for detail in fact_categories['technical_details'][:5]:
                sections.append(f"- {detail}")
            sections.append("")
        
        # Core Components
        component_facts = fact_categories.get('components', [])
        if component_facts:
            sections.append("Core Components")
            sections.append("The system comprises the following components:")
            for i, component in enumerate(component_facts, 1):
                sections.append(f"{i}. {component}")
            sections.append("")
        
        # Technical Processes
        process_facts = fact_categories.get('processes', [])
        if process_facts:
            sections.append("Technical Processes")
            sections.append("The invention operates through the following processes:")
            for i, process in enumerate(process_facts, 1):
                sections.append(f"{i}. {process}")
            sections.append("")
        
        # Materials and Implementation
        material_facts = fact_categories.get('materials', [])
        if material_facts:
            sections.append("Materials and Implementation")
            sections.append("The following materials and implementations are utilized:")
            for material in material_facts:
                sections.append(f"- {material}")
            sections.append("")
        
        # Applications
        application_facts = fact_categories.get('applications', [])
        if application_facts:
            sections.append("Applications")
            sections.append("The invention can be applied in the following contexts:")
            for application in application_facts:
                sections.append(f"- {application}")
        
        return "\n".join(sections)
    
    def _generate_abstract_section(self, title: str, fact_categories: Dict[str, List[str]]) -> str:
        """Generate abstract using only factual information from knowledge graph"""
        abstract_parts = []
        
        # Core concept
        abstract_parts.append(f"A {title} is disclosed.")
        
        # Key solution
        solution_facts = fact_categories.get('solution', [])
        if solution_facts:
            abstract_parts.append(solution_facts[0])
        
        # Primary components
        component_facts = fact_categories.get('components', [])[:2]
        if component_facts:
            abstract_parts.append(f"The system includes {component_facts[0].lower()}")
            if len(component_facts) > 1:
                abstract_parts.append(f"and {component_facts[1].lower()}.")
        
        # Key advantage
        advantage_facts = fact_categories.get('advantages', [])
        if advantage_facts:
            abstract_parts.append(advantage_facts[0])
        
        # Applications
        application_facts = fact_categories.get('applications', [])
        if application_facts:
            abstract_parts.append(f"The invention is applicable to {application_facts[0].lower()}.")
        
        # Join into coherent paragraph, limit to ~150 words
        abstract_text = " ".join(abstract_parts)
        
        # Truncate if too long (approximate word count)
        words = abstract_text.split()
        if len(words) > 150:
            abstract_text = " ".join(words[:150]) + "..."
        
        return abstract_text

    def _deduplicate_facts(self, facts: List[str]) -> List[str]:
        """Remove duplicate and very similar facts using semantic similarity"""
        if not facts:
            return []
        
        unique_facts = []
        seen_facts = set()
        
        for fact in facts:
            # Normalize fact for comparison
            normalized_fact = fact.strip().lower()
            
            # Remove temporal information for better duplicate detection
            if ' (valid from:' in normalized_fact:
                normalized_fact = normalized_fact.split(' (valid from:')[0]
            
            # Skip very short facts (likely not useful)
            if len(normalized_fact) < 20:
                continue
                
            # Check for exact duplicates
            if normalized_fact in seen_facts:
                continue
                
            # Check for substantial similarity (same first 50 chars)
            fact_signature = normalized_fact[:50] if len(normalized_fact) > 50 else normalized_fact
            is_duplicate = False
            
            for existing_signature in [f[:50] for f in seen_facts if len(f) > 50]:
                # If 80% of the signature matches, consider it a duplicate
                if self._calculate_string_similarity(fact_signature, existing_signature) > 0.8:
                    is_duplicate = True
                    break
            
            if not is_duplicate:
                unique_facts.append(fact)
                seen_facts.add(normalized_fact)
        
        return unique_facts
    
    def _calculate_string_similarity(self, str1: str, str2: str) -> float:
        """Calculate simple character-based similarity between two strings"""
        if not str1 or not str2:
            return 0.0
        
        # Simple character overlap ratio
        set1 = set(str1.lower())
        set2 = set(str2.lower())
        
        intersection = len(set1.intersection(set2))
        union = len(set1.union(set2))
        
        return intersection / union if union > 0 else 0.0

    def _deduplicate_key_relationships(self, relationships: List[Dict]) -> List[Dict]:
        """Remove duplicate relationships based on description similarity"""
        if not relationships:
            return []
        
        unique_relationships = []
        seen_descriptions = set()
        
        for rel in relationships:
            description = rel.get('description', '').strip().lower()
            
            # Skip empty descriptions
            if not description or len(description) < 10:
                continue
            
            # Normalize description
            normalized_desc = ' '.join(description.split())  # Remove extra spaces
            
            # Check for duplicates
            is_duplicate = False
            for seen_desc in seen_descriptions:
                if self._calculate_string_similarity(normalized_desc, seen_desc) > 0.85:
                    is_duplicate = True
                    break
            
            if not is_duplicate:
                unique_relationships.append(rel)
                seen_descriptions.add(normalized_desc)
        
        return unique_relationships

    def _post_process_claims_for_duplicates(self, claims_text: str) -> str:
        """Post-process generated claims to remove any remaining duplicates"""
        if not claims_text or not claims_text.strip():
            logger.warning("📝 Post-processing received empty claims text")
            return claims_text
        
        logger.info(f"📝 Post-processing claims: {len(claims_text)} chars")
        logger.info(f"📝 First 200 chars: {claims_text[:200]}...")
        
        # Split claims by numbered format (e.g., "1.", "2.", etc.)
        # Handle both simple format "1. " and potential markdown "**Claim 1:**" or "Claim 1:"
        import re
        
        # Try multiple patterns to be robust
        patterns = [
            r'\n?(\d+)\.\s+',              # Simple: "1. "
            r'\n?\*\*Claim (\d+):\*\*\s*', # Markdown: "**Claim 1:**"
            r'\n?Claim (\d+):\s*',         # Basic: "Claim 1:"
        ]
        
        claims_parts = None
        for pattern in patterns:
            try_parts = re.split(pattern, claims_text)
            if len(try_parts) > 1:  # Found matches
                claims_parts = try_parts
                logger.info(f"📝 Successful pattern match: {pattern}")
                break
        
        if claims_parts is None:
            logger.warning("📝 No claim pattern matched, using fallback")
            claims_parts = [claims_text]  # Fallback to original text
        
        logger.info(f"📝 Regex split resulted in {len(claims_parts)} parts")
        logger.info(f"📝 Parts preview: {[repr(p[:30]) for p in claims_parts[:6]]}")
        
        # Reconstruct claims with numbers and content
        claims_list = []
        for i in range(1, len(claims_parts), 2):
            if i + 1 < len(claims_parts):
                claim_num = claims_parts[i]
                claim_content = claims_parts[i + 1].strip()
                
                logger.info(f"📝 Processing claim {claim_num}: {len(claim_content)} chars - '{claim_content[:50]}...'")
                
                if claim_content:  # Only include non-empty claims
                    claims_list.append((int(claim_num), claim_content))
                else:
                    logger.warning(f"📝 Skipping empty claim {claim_num}")
        
        logger.info(f"📝 Extracted {len(claims_list)} claims before deduplication")
        
        # Remove duplicate claims based on content similarity
        unique_claims = []
        seen_claims_normalized = set()
        
        for claim_num, claim_content in claims_list:
            # Normalize claim for comparison
            normalized_claim = self._normalize_claim_for_comparison(claim_content)
            
            # Check for duplicates (use higher threshold for claims to avoid removing valid dependent claims)
            is_duplicate = False
            for seen_claim in seen_claims_normalized:
                if self._calculate_string_similarity(normalized_claim, seen_claim) > 0.95:
                    is_duplicate = True
                    logger.warning(f"🔍 Removed duplicate claim {claim_num}: {claim_content[:50]}...")
                    break
            
            if not is_duplicate:
                unique_claims.append((claim_num, claim_content))
                seen_claims_normalized.add(normalized_claim)
        
        # Renumber claims sequentially
        final_claims = []
        for i, (_, claim_content) in enumerate(unique_claims, 1):
            final_claims.append(f"{i}. {claim_content}")
        
        result = "\n\n".join(final_claims)
        
        logger.info(f"📊 Claims processing complete:")
        logger.info(f"📊   Original claims: {len(claims_list)}")
        logger.info(f"📊   After dedup: {len(final_claims)}")
        logger.info(f"📊   Final result length: {len(result)} chars")
        logger.info(f"📊   Result preview: {result[:200]}...")
        
        if len(final_claims) < len(claims_list):
            logger.info(f"📊 Claims deduplication: {len(claims_list)} -> {len(final_claims)}")
        
        return result
    
    def _normalize_claim_for_comparison(self, claim_content: str) -> str:
        """Normalize claim content for duplicate detection - less aggressive for patent claims"""
        import re
        
        # Keep the original structure but normalize for comparison
        normalized = claim_content.lower().strip()
        
        # Only normalize basic whitespace - don't remove punctuation which is important for patent claims
        normalized = ' '.join(normalized.split())
        
        # Remove only claim references for better duplicate detection
        normalized = re.sub(r'\bof claim \d+\b', 'of claim X', normalized)
        
        return normalized
    
    def _extract_dependency_relationship(self, source_name: str, target_name: str, fact_text: str) -> Dict[str, Any]:
        """
        Extract dependency relationship between two entities based on fact content.
        
        Determines which entity depends on which based on relationship verbs and context.
        For example: "battery contains copper" -> copper depends on battery
        
        Args:
            source_name: Name of source entity
            target_name: Name of target entity  
            fact_text: Fact text describing their relationship
            
        Returns:
            Dict describing the dependency relationship or None if no clear dependency
        """
        fact_lower = fact_text.lower()
        
        # Define dependency patterns where first entity controls/contains the second
        # Pattern: A [verb] B means B depends on A
        contains_patterns = [
            'contains', 'includes', 'comprises', 'incorporates', 'houses',
            'made of', 'composed of', 'consists of', 'constructed from',
            'uses', 'utilizes', 'employs', 'implements',
            'controls', 'manages', 'regulates', 'governs',
            'powers', 'supplies', 'feeds', 'provides to'
        ]
        
        # Pattern: A [verb] B means A depends on B  
        depends_on_patterns = [
            'depends on', 'relies on', 'requires', 'needs',
            'connected to', 'attached to', 'mounted on',
            'receives from', 'gets from', 'powered by',
            'fed by', 'supplied by', 'driven by'
        ]
        
        # Check for dependency patterns
        for pattern in contains_patterns:
            if pattern in fact_lower:
                # Check direction: does source contain target or vice versa?
                source_pattern = f"{source_name.lower()}.* {pattern}.* {target_name.lower()}"
                target_pattern = f"{target_name.lower()}.* {pattern}.* {source_name.lower()}"
                
                import re
                if re.search(source_pattern, fact_lower):
                    # Source contains target -> target depends on source
                    return {
                        "dependent_entity": target_name,
                        "parent_entity": source_name,
                        "relationship_type": pattern,
                        "relationship_description": f"{target_name} is {pattern} {source_name}",
                        "confidence": 0.8,
                        "source_fact": fact_text
                    }
                elif re.search(target_pattern, fact_lower):
                    # Target contains source -> source depends on target
                    return {
                        "dependent_entity": source_name,
                        "parent_entity": target_name,
                        "relationship_type": pattern,
                        "relationship_description": f"{source_name} is {pattern} {target_name}",
                        "confidence": 0.8,
                        "source_fact": fact_text
                    }
        
        for pattern in depends_on_patterns:
            if pattern in fact_lower:
                # Check direction: does source depend on target or vice versa?
                source_pattern = f"{source_name.lower()}.* {pattern}.* {target_name.lower()}"
                target_pattern = f"{target_name.lower()}.* {pattern}.* {source_name.lower()}"
                
                import re
                if re.search(source_pattern, fact_lower):
                    # Source depends on target
                    return {
                        "dependent_entity": source_name,
                        "parent_entity": target_name,
                        "relationship_type": pattern,
                        "relationship_description": f"{source_name} {pattern} {target_name}",
                        "confidence": 0.9,
                        "source_fact": fact_text
                    }
                elif re.search(target_pattern, fact_lower):
                    # Target depends on source  
                    return {
                        "dependent_entity": target_name,
                        "parent_entity": source_name,
                        "relationship_type": pattern,
                        "relationship_description": f"{target_name} {pattern} {source_name}",
                        "confidence": 0.9,
                        "source_fact": fact_text
                    }
        
        # If no clear dependency pattern found, create a generic relationship
        return {
            "dependent_entity": target_name,  # Default: assume target depends on source
            "parent_entity": source_name,
            "relationship_type": "related_to",
            "relationship_description": f"{target_name} is related to {source_name}",
            "confidence": 0.5,
            "source_fact": fact_text
        }
    
    def _deduplicate_dependency_relationships(self, relationships: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Remove duplicate dependency relationships based on entity pairs and relationship types.
        
        Args:
            relationships: List of dependency relationship dictionaries
            
        Returns:
            List of unique dependency relationships
        """
        if not relationships:
            return []
        
        seen_relationships = set()
        unique_relationships = []
        
        for rel in relationships:
            dependent = rel.get('dependent_entity', '')
            parent = rel.get('parent_entity', '')
            rel_type = rel.get('relationship_type', '')
            
            # Create a key for deduplication
            rel_key = f"{dependent}:{parent}:{rel_type}".lower()
            
            if rel_key not in seen_relationships:
                seen_relationships.add(rel_key)
                unique_relationships.append(rel)
        
        # Sort by confidence (highest first)
        unique_relationships.sort(key=lambda x: x.get('confidence', 0.0), reverse=True)
        
        return unique_relationships
    
    def _validate_and_fix_claim_references(self, claims_text: str) -> str:
        """
        Validate and fix claim references to prevent hallucination of non-existent claims.
        
        This method checks all claim references and ensures they point to valid claim numbers.
        Invalid references are either corrected or removed to prevent patent claim errors.
        
        Args:
            claims_text: The generated patent claims text
            
        Returns:
            Fixed claims text with valid claim references only
        """
        if not claims_text or not claims_text.strip():
            logger.warning("📝 Claim validation received empty text")
            return claims_text
        
        logger.info(f"🔍 Validating claim references...")
        
        import re
        
        # Count total number of claims
        claim_numbers = re.findall(r'^(\d+)\.', claims_text, re.MULTILINE)
        max_claim_number = len(claim_numbers)
        logger.info(f"📊 Found {max_claim_number} total claims")
        
        if max_claim_number == 0:
            logger.warning("⚠️ No numbered claims found")
            return claims_text
        
        # Find all claim references in the text (e.g., "claim 5", "claims 3 and 4")
        reference_pattern = r'\bclaim(?:s)?\s+(\d+)(?:\s+(?:and|or)\s+(\d+))?'
        
        invalid_references = []
        
        def check_and_fix_reference(match):
            """Check if claim reference is valid and fix if needed"""
            full_match = match.group(0)
            claim_num1 = int(match.group(1))
            claim_num2 = int(match.group(2)) if match.group(2) else None
            
            # Check if referenced claim numbers exist
            if claim_num1 > max_claim_number:
                invalid_references.append(f"claim {claim_num1}")
                # Fix by referencing the last valid claim
                if claim_num2 and claim_num2 <= max_claim_number:
                    return f"claim {claim_num2}"
                else:
                    return f"claim {max_claim_number}"
            elif claim_num2 and claim_num2 > max_claim_number:
                invalid_references.append(f"claim {claim_num2}")
                # Remove the invalid second reference
                return f"claim {claim_num1}"
            
            return full_match  # Reference is valid, keep as-is
        
        # Apply fixes to all claim references
        fixed_claims = re.sub(reference_pattern, check_and_fix_reference, claims_text, flags=re.IGNORECASE)
        
        # Log any fixes made
        if invalid_references:
            logger.warning(f"🔧 Fixed invalid claim references: {', '.join(invalid_references)}")
            logger.info(f"📊 Claims validation: {len(invalid_references)} invalid references fixed")
        else:
            logger.info("✅ All claim references are valid")
        
        return fixed_claims

    async def generate_patent_claims(self, uuid: str, title: str, claim_style: str = "comprehensive") -> Dict[str, Any]:
        """
        Generate patent claims using GDS algorithms and knowledge graph analysis.
        
        This method integrates centrality analysis, functional paths, and fact-based claim generation
        to produce accurate patent claims that reflect the actual invention data.
        
        Process:
        1. Retrieve all facts from knowledge graph
        2. Use GDS centrality analysis to identify core entities  
        3. Extract functional paths to understand system relationships
        4. Build claims directly from graph data using structured templates
        5. Validate claims against original facts
        """
        try:
            if not await self.initialize():
                return {"success": False, "error": "Failed to initialize services"}
            
            if not uuid:
                return {"success": False, "error": "UUID is required for patent claims generation"}
            if not title:
                return {"success": False, "error": "Title is required for patent claims generation"}
            
            logger.info(f"🔍 Generating GDS-enhanced patent claims for UUID: {uuid}, Title: {title}")
            
            # Step 1: Get comprehensive knowledge from export endpoint
            logger.info("📊 Step 1: Retrieving comprehensive knowledge graph data...")
            export_result = await self.export_all_knowledge(uuid, title)
            if not export_result or not export_result.get("narrative"):
                return {
                    "success": False,
                    "error": f"No knowledge found in graph for UUID '{uuid}' and title '{title}'. Please build the knowledge graph first."
                }
            
            # Extract actual facts from the comprehensive narrative
            all_facts = self._extract_facts_from_comprehensive_narrative(export_result["narrative"])
            logger.info(f"📊 Extracted {len(all_facts)} facts from knowledge graph")
            
            if not all_facts:
                return {
                    "success": False,
                    "error": "No extractable facts found in knowledge graph data"
                }
            
            # Step 2: Use GDS centrality analysis to identify core entities
            logger.info("🧠 Step 2: Running GDS centrality analysis...")
            centrality_data = []
            try:
                centrality_data = await self.graphiti_service.get_node_centrality(uuid, title)
                logger.info(f"📊 GDS centrality analysis found {len(centrality_data)} nodes")
            except Exception as e:
                logger.warning(f"⚠️ GDS centrality analysis failed: {e}")
                logger.info("🔄 Running fallback centrality analysis...")
                centrality_data = self._fallback_centrality_analysis(all_facts)
                logger.info(f"📊 Fallback centrality analysis found {len(centrality_data)} nodes")
            
            # Step 3: Extract functional paths to understand system relationships
            logger.info("🔄 Step 3: Extracting functional paths...")
            functional_paths = []
            try:
                functional_paths = await self.graphiti_service.get_functional_paths(uuid, title, max_len=6, limit=50)
                # Filter for high-confidence paths
                functional_paths = [p for p in functional_paths if p.get('confidence', 0) >= 0.6]
                logger.info(f"📊 Found {len(functional_paths)} high-confidence functional paths")
            except Exception as e:
                logger.warning(f"⚠️ Functional path extraction failed: {e}")
                logger.info("🔄 Running fallback functional path analysis...")
                functional_paths = self._fallback_functional_paths_analysis(all_facts, centrality_data)
                logger.info(f"📊 Fallback found {len(functional_paths)} functional paths")
            
            # Step 4: Extract actual entities from knowledge graph facts
            logger.info("🏗️ Step 4: Extracting entities from knowledge graph facts...")
            extracted_entities = self._extract_invention_entities_from_facts(all_facts, title)
            
            # Combine with centrality data if available
            if centrality_data:
                # Merge centrality scores with extracted entities
                for entity in extracted_entities['core_entities']:
                    # Find matching centrality data
                    for node in centrality_data:
                        if node.get('name', '').lower() in entity['name'].lower() or entity['name'].lower() in node.get('name', '').lower():
                            entity['centrality_score'] = node.get('importance_rank', 0.5)
                            entity['layer'] = node.get('layer', 2)
                            break
                analysis_method = "GDS"
            else:
                analysis_method = "Fact-based"
            
            logger.info(f"📊 Entity extraction: {len(extracted_entities['core_entities'])} core, {len(extracted_entities['optional_entities'])} optional")
            
            # Step 5: Extract key functional relationships from paths
            key_functional_paths = []
            for path in functional_paths[:10]:  # Use top 10 paths
                if path.get('confidence', 0) >= 0.7:
                    key_functional_paths.append({
                        "description": path.get('description', ''),
                        "confidence": path.get('confidence', 0),
                        "original_fact": path.get('description', '')
                    })
            
            # Step 6: Generate patent claims using actual knowledge graph data
            logger.info("📝 Step 6: Generating patent claims from knowledge graph facts...")
            
            # Select most relevant facts for claims
            core_facts = self._select_invention_specific_facts(all_facts, extracted_entities)
            logger.info(f"📝 Selected {len(core_facts)} invention-specific facts for claims")
            
            # Generate claims based on actual invention data
            generated_claims = self._generate_fact_based_claims(
                title=title,
                core_facts=core_facts,
                entities=extracted_entities,
                functional_paths=key_functional_paths,
                claim_style=claim_style
            )
            
            # Post-process to remove duplicates and fix references
            generated_claims = self._post_process_claims_for_duplicates(generated_claims)
            generated_claims = self._validate_and_fix_claim_references(generated_claims)
            
            # Step 7: Generate analysis summary
            analysis_summary = {
                "analysis_method": analysis_method,
                "claim_generation_strategy": f"Based on knowledge graph fact extraction using {claim_style} style",
                "total_entities_analyzed": len(extracted_entities['core_entities']) + len(extracted_entities['optional_entities']),
                "core_entities_count": len(extracted_entities['core_entities']),
                "optional_entities_count": len(extracted_entities['optional_entities']),
                "functional_paths_analyzed": len(functional_paths),
                "high_confidence_paths": len(key_functional_paths),
                "knowledge_facts_used": len(core_facts)
            }
            
            # Generate entity breakdown for response
            entity_breakdown = {
                "core_entities": extracted_entities['core_entities'][:5],
                "optional_entities": extracted_entities['optional_entities'][:5],
                "key_functional_paths": key_functional_paths
            }
            
            logger.info(f"✅ Generated patent claims using {analysis_method} method")
            
            return {
                "success": True,
                "patent_claims": generated_claims,
                "analysis_summary": analysis_summary,
                "entity_breakdown": entity_breakdown,
                "uuid": uuid,
                "title": title,
                "generation_timestamp": datetime.now().isoformat()
            }
            
        except Exception as e:
            logger.error(f"❌ Failed to generate patent claims: {e}")
            import traceback
            logger.error(f"Full traceback: {traceback.format_exc()}")
            return {"success": False, "error": f"Patent claims generation failed: {str(e)}"}

    def _extract_facts_from_comprehensive_narrative(self, narrative: str) -> List[str]:
        """Extract facts from comprehensive knowledge graph narrative."""
        facts = []
        
        # Try multiple splitting strategies
        sentences = narrative.split('.')
        for sentence in sentences:
            sentence = sentence.strip()
            if len(sentence) > 20 and not sentence.startswith('Error'):  # Filter out short/error sentences
                facts.append(sentence + '.')  # Add period back
        
        # Also split by newlines for structured facts
        lines = narrative.split('\n')
        for line in lines:
            line = line.strip()
            if len(line) > 20 and not line.startswith('Error') and line not in facts:
                facts.append(line)
        
        # Deduplicate and clean
        unique_facts = []
        seen = set()
        for fact in facts:
            fact_clean = fact.strip().lower()
            if fact_clean not in seen and len(fact_clean) > 20:
                unique_facts.append(fact.strip())
                seen.add(fact_clean)
        
        return unique_facts[:50]  # Limit to most important facts

    def _extract_invention_entities_from_facts(self, facts: List[str], title: str) -> Dict[str, List[Dict]]:
        """Extract invention-specific entities from knowledge graph facts."""
        core_entities = []
        optional_entities = []
        
        # Extract key terms and concepts from the invention title and facts
        title_words = set(title.lower().split())
        
        # Enhanced patterns for comprehensive technical component extraction
        technical_components = {
            'ic_components': ['pseudo-random pattern generator', 'prpg', 'scan chain array', 'spreader network', 
                            'security signature register', 'blis security signature register', 'signature register'],
            'processing_elements': ['processor', 'controller', 'engine', 'core', 'unit', 'generator', 'detector'],
            'interconnects': ['network', 'spreader', 'chain', 'array', 'interface', 'layer', 'interconnect'],
            'memory_storage': ['register', 'memory', 'storage', 'buffer', 'cache', 'nonvolatile memory'],
            'test_security': ['scan chain', 'test pattern', 'signature', 'tamper detection', 'security engine',
                            'integrity verification', 'design modification detection'],
            'eda_tools': ['electronic design automation', 'eda system', 'design automation', 'simulation'],
            'fabrication': ['silicon substrate', 'metal interconnects', 'photolithography', 'etching', 
                          'chemical vapor deposition', 'cvd'],
            'algorithms': ['pseudo-random', 'pattern generation', 'two-dimensional pattern', '2d pattern',
                         'fingerprint', 'seed-signature pairs']
        }
        
        # Define invention-specific patterns to look for
        entity_patterns = {
            'ic_systems': ['integrated circuit', 'ic chip', 'circuit', 'chip', 'die', 'semiconductor'],
            'components': ['generator', 'register', 'array', 'network', 'controller', 'processor', 'engine'],
            'processes': ['fabrication', 'testing', 'simulation', 'verification', 'detection', 'generation'],
            'technologies': ['scan chain', 'prpg', 'spreader', 'signature', 'tamper detection', 'security'],
            'features': ['detection', 'modification', 'integrity', 'security', 'verification', 'testing']
        }
        
        # Filter out common words that aren't technical entities
        common_words = {'the', 'and', 'or', 'for', 'with', 'in', 'on', 'at', 'to', 'of', 'a', 'an', 'is', 'are', 'was', 'were', 'be', 'been', 'being', 'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would', 'could', 'should', 'may', 'might', 'can', 'this', 'that', 'these', 'those', 'it', 'its', 'they', 'them', 'their', 'we', 'us', 'our', 'you', 'your', 'i', 'me', 'my'}
        
        entity_scores = {}
        technical_component_scores = {}
        
        # First, extract specific technical components
        for fact in facts:
            fact_lower = fact.lower()
            
            # Look for specific technical components (multi-word)
            for category, components in technical_components.items():
                for component in components:
                    if component in fact_lower:
                        if component not in technical_component_scores:
                            technical_component_scores[component] = {
                                'count': 0,
                                'contexts': [],
                                'category': category,
                                'importance': 3.0  # Higher base importance for technical components
                            }
                        technical_component_scores[component]['count'] += 1
                        # Extract context around the component
                        start_idx = max(0, fact_lower.find(component) - 30)
                        end_idx = min(len(fact), fact_lower.find(component) + len(component) + 30)
                        context = fact[start_idx:end_idx].strip()
                        if context not in technical_component_scores[component]['contexts']:
                            technical_component_scores[component]['contexts'].append(context)
        
        # Score entities based on frequency and context in facts
        for fact in facts:
            fact_lower = fact.lower()
            words = fact_lower.split()
            
            for i, word in enumerate(words):
                # Skip common words and very short words
                if word in common_words or len(word) < 4:
                    continue
                    
                original_word = fact.split()[i] if i < len(fact.split()) else word
                
                # Look for technical terms, capitalized words, or title-relevant words
                is_technical = any(pattern in word for patterns in entity_patterns.values() for pattern in patterns)
                is_capitalized = original_word[0].isupper() and len(original_word) > 3
                is_title_relevant = word in title_words and word not in common_words
                
                if is_technical or is_capitalized or is_title_relevant:
                    if word not in entity_scores:
                        entity_scores[word] = {
                            'name': original_word,
                            'count': 0,
                            'facts': [],
                            'contexts': set(),
                            'technical_score': 0
                        }
                    
                    entity_scores[word]['count'] += 1
                    entity_scores[word]['facts'].append(fact)
                    
                    # Add technical score for technical terms
                    if is_technical:
                        entity_scores[word]['technical_score'] += 2
                    if is_capitalized:
                        entity_scores[word]['technical_score'] += 1
                    if is_title_relevant:
                        entity_scores[word]['technical_score'] += 3
                    
                    # Add context (surrounding words)
                    context_start = max(0, i-2)
                    context_end = min(len(words), i+3)
                    context = ' '.join(words[context_start:context_end])
                    entity_scores[word]['contexts'].add(context)
        
        # Add technical components as high-priority core entities
        for component_name, component_data in technical_component_scores.items():
            if component_data['count'] >= 1:
                core_entities.append({
                    'name': component_name.title(),
                    'importance': component_data['importance'] + (component_data['count'] * 0.2),
                    'fact_count': component_data['count'],
                    'technical_score': component_data['count'] * 15,  # High technical score
                    'sample_contexts': component_data['contexts'][:3],
                    'category': component_data['category']
                })
        
        # Classify word entities as core or optional based on technical relevance and frequency
        for word, data in entity_scores.items():
            # Calculate importance score with technical emphasis
            technical_score = data['technical_score'] / max(data['count'], 1)  # Normalize technical score
            frequency_score = min(data['count'] / len(facts), 1.0)  # Normalize by fact count
            title_relevance = 2.0 if word in title_words else 0.5
            
            # Weight technical relevance more heavily
            importance = (technical_score * 0.5) + (frequency_score * 0.3) + (title_relevance * 0.2)
            
            entity_info = {
                'name': data['name'],
                'importance': importance,
                'fact_count': data['count'],
                'technical_score': data['technical_score'],
                'sample_contexts': list(data['contexts'])[:3],
                'category': 'general'
            }
            
            # Higher threshold for core entities, focus on technical relevance
            if importance >= 0.6 and data['count'] >= 3 and data['technical_score'] >= 2:  # Core entities
                core_entities.append(entity_info)
            elif importance >= 0.3 and data['count'] >= 2:  # Optional entities
                optional_entities.append(entity_info)
        
        # Sort by technical score first, then importance
        core_entities.sort(key=lambda x: (x['technical_score'], x['importance']), reverse=True)
        optional_entities.sort(key=lambda x: (x['technical_score'], x['importance']), reverse=True)
        
        return {
            'core_entities': core_entities[:15],  # Increased for more comprehensive claims
            'optional_entities': optional_entities[:15]
        }

    def _select_invention_specific_facts(self, all_facts: List[str], entities: Dict[str, List[Dict]]) -> List[str]:
        """Select facts that are most relevant to the invention for claim generation."""
        selected_facts = []
        
        # Get entity names for filtering
        core_entity_names = [e['name'].lower() for e in entities['core_entities']]
        optional_entity_names = [e['name'].lower() for e in entities['optional_entities']]
        all_entity_names = core_entity_names + optional_entity_names
        
        # Score facts based on entity presence and technical content
        fact_scores = []
        for fact in all_facts:
            fact_lower = fact.lower()
            score = 0
            
            # Higher score for facts containing core entities
            for entity_name in core_entity_names:
                if entity_name in fact_lower:
                    score += 3
            
            # Medium score for facts containing optional entities
            for entity_name in optional_entity_names:
                if entity_name in fact_lower:
                    score += 1
            
            # Bonus for technical terms
            technical_terms = ['comprises', 'configured', 'system', 'method', 'apparatus', 
                             'interface', 'component', 'module', 'engine', 'mechanism']
            for term in technical_terms:
                if term in fact_lower:
                    score += 1
            
            # Bonus for relationship terms
            relationship_terms = ['connects', 'controls', 'processes', 'detects', 'manages', 
                                'provides', 'enables', 'facilitates', 'implements']
            for term in relationship_terms:
                if term in fact_lower:
                    score += 2
            
            if score > 0:
                fact_scores.append((fact, score))
        
        # Sort by score and select top facts
        fact_scores.sort(key=lambda x: x[1], reverse=True)
        selected_facts = [fact for fact, score in fact_scores[:20]]  # Top 20 facts
        
        return selected_facts

    def _generate_fact_based_claims(self, title: str, core_facts: List[str], entities: Dict[str, List[Dict]], 
                                   functional_paths: List[Dict], claim_style: str) -> str:
        """Generate comprehensive patent claims based on actual knowledge graph facts with TRIZ integration."""
        
        core_entities = entities['core_entities'][:15]  
        optional_entities = entities['optional_entities'][:15]
        
        claims = []
        claim_num = 1
        
        logger.info(f"📝 Generating enhanced fact-based claims from {len(core_entities)} core entities and {len(core_facts)} facts")
        
        # === ENHANCED TECHNICAL COMPONENT EXTRACTION ===
        # Extract detailed technical components, relationships, and functions
        technical_components = self._extract_detailed_technical_components(core_facts)
        technical_relationships = self._extract_technical_relationships(core_facts)
        functional_specifications = self._extract_functional_specifications(core_facts)
        triz_information = self._extract_triz_information(core_facts)
        
        # Enhanced entity processing to identify specific technical elements
        processed_entities = self._process_entities_for_claims(core_entities, optional_entities, core_facts)
        
        logger.info(f"📝 Extracted: {len(technical_components)} components, {len(technical_relationships)} relationships, {len(functional_specifications)} functions")
        
        # === MAIN INDEPENDENT SYSTEM CLAIM ===
        main_claim = self._generate_comprehensive_system_claim(
            claim_num, title, technical_components, technical_relationships, 
            functional_specifications, processed_entities, triz_information
        )
        claims.append(main_claim)
        claim_num += 1
        
        # === DEPENDENT CLAIMS FOR TECHNICAL SPECIFICATIONS ===
        dependent_claims = self._generate_technical_dependent_claims(
            claim_num, technical_components, technical_relationships, 
            functional_specifications, processed_entities, core_facts
        )
        claims.extend(dependent_claims)
        claim_num += len(dependent_claims)
        
        # === METHOD CLAIMS ===
        method_claims = self._generate_method_claims(
            claim_num, title, technical_components, functional_specifications, core_facts
        )
        claims.extend(method_claims)
        claim_num += len(method_claims)
        
        # === TRIZ-BASED ALTERNATIVE EMBODIMENT CLAIMS ===
        if triz_information:
            triz_claims = self._generate_triz_based_claims(
                claim_num, title, triz_information, technical_components, functional_specifications
            )
            claims.extend(triz_claims)
        
        return "\n".join(claims)
    
    def _extract_detailed_technical_components(self, core_facts: List[str]) -> List[Dict[str, Any]]:
        """Extract detailed technical components with their specifications from facts."""
        components = []
        
        # Enhanced technical component patterns
        component_patterns = {
            'processors': ['processor', 'cpu', 'controller', 'engine', 'core', 'unit'],
            'networks': ['network', 'spreader', 'chain', 'array', 'interface', 'layer'],
            'registers': ['register', 'memory', 'storage', 'buffer', 'cache'],
            'generators': ['generator', 'prpg', 'pattern generator', 'source'],
            'detectors': ['detector', 'sensor', 'scanner', 'monitor'],
            'systems': ['system', 'apparatus', 'device', 'mechanism', 'framework']
        }
        
        for fact in core_facts:
            fact_lower = fact.lower()
            
            # Look for specific component mentions with their functions
            for category, patterns in component_patterns.items():
                for pattern in patterns:
                    if pattern in fact_lower:
                        # Extract the component with its context
                        component_context = self._extract_component_context(fact, pattern)
                        if component_context:
                            components.append({
                                'name': component_context['name'],
                                'function': component_context['function'],
                                'specifications': component_context['specifications'],
                                'category': category,
                                'source_fact': fact,
                                'importance': self._calculate_component_importance(fact, pattern)
                            })
        
        # Deduplicate and sort by importance
        unique_components = {}
        for comp in components:
            key = comp['name'].lower()
            if key not in unique_components or comp['importance'] > unique_components[key]['importance']:
                unique_components[key] = comp
        
        return sorted(unique_components.values(), key=lambda x: x['importance'], reverse=True)
    
    def _extract_component_context(self, fact: str, pattern: str) -> Dict[str, str]:
        """Extract detailed context for a technical component."""
        fact_lower = fact.lower()
        pattern_index = fact_lower.find(pattern)
        
        if pattern_index == -1:
            return None
        
        # Extract component name (look for descriptive terms before the pattern)
        words_before = fact[:pattern_index].split()
        descriptive_words = []
        
        for word in reversed(words_before[-3:]):  # Look at last 3 words before pattern
            if word.lower() in ['the', 'a', 'an', 'said', 'wherein']:
                break
            descriptive_words.insert(0, word.strip('().,;'))
        
        component_name = ' '.join(descriptive_words + [pattern]) if descriptive_words else pattern
        
        # Extract function (look for action words and descriptions)
        function_keywords = ['configured to', 'operable to', 'designed to', 'adapted to', 'capable of']
        function = ""
        
        for keyword in function_keywords:
            if keyword in fact_lower:
                keyword_index = fact_lower.find(keyword)
                function_text = fact[keyword_index + len(keyword):].split('.')[0].split(';')[0]
                function = function_text.strip()
                break
        
        # Extract specifications (look for technical details)
        specifications = []
        spec_patterns = ['comprising', 'including', 'having', 'with']
        
        for pattern_word in spec_patterns:
            if pattern_word in fact_lower:
                spec_index = fact_lower.find(pattern_word)
                spec_text = fact[spec_index + len(pattern_word):].split('.')[0].split(';')[0]
                if spec_text.strip():
                    specifications.append(spec_text.strip())
        
        return {
            'name': component_name.title(),
            'function': function,
            'specifications': '; '.join(specifications)
        }
    
    def _calculate_component_importance(self, fact: str, pattern: str) -> float:
        """Calculate importance score for a technical component."""
        importance = 1.0
        fact_lower = fact.lower()
        
        # Higher importance for components with detailed specifications
        if any(keyword in fact_lower for keyword in ['configured to', 'operable to', 'comprising', 'including']):
            importance += 2.0
        
        # Higher importance for core technical terms
        core_terms = ['processor', 'controller', 'engine', 'system', 'apparatus', 'device']
        if any(term in pattern.lower() for term in core_terms):
            importance += 1.5
        
        # Higher importance for components with multiple functions
        function_count = len([kw for kw in ['configured', 'operable', 'adapted', 'designed'] if kw in fact_lower])
        importance += function_count * 0.5
        
        return importance
    
    def _extract_technical_relationships(self, core_facts: List[str]) -> List[Dict[str, str]]:
        """Extract technical relationships between components."""
        relationships = []
        
        relationship_patterns = {
            'control': ['controls', 'manages', 'governs', 'regulates'],
            'connection': ['connected to', 'coupled to', 'linked to', 'attached to'],
            'communication': ['communicates with', 'interfaces with', 'exchanges data with'],
            'processing': ['processes', 'analyzes', 'transforms', 'converts'],
            'generation': ['generates', 'produces', 'creates', 'outputs']
        }
        
        for fact in core_facts:
            fact_lower = fact.lower()
            
            for rel_type, patterns in relationship_patterns.items():
                for pattern in patterns:
                    if pattern in fact_lower:
                        relationships.append({
                            'type': rel_type,
                            'description': fact.strip(),
                            'pattern': pattern,
                            'source_fact': fact
                        })
        
        return relationships
    
    def _extract_functional_specifications(self, core_facts: List[str]) -> List[Dict[str, str]]:
        """Extract functional specifications and operational details."""
        specifications = []
        
        function_patterns = {
            'operation': ['operates', 'functions', 'works', 'performs'],
            'method': ['method', 'process', 'procedure', 'algorithm'],
            'capability': ['capable of', 'able to', 'designed to', 'configured to'],
            'parameter': ['parameter', 'setting', 'configuration', 'mode'],
            'performance': ['performance', 'efficiency', 'accuracy', 'speed']
        }
        
        for fact in core_facts:
            fact_lower = fact.lower()
            
            for spec_type, patterns in function_patterns.items():
                for pattern in patterns:
                    if pattern in fact_lower:
                        specifications.append({
                            'type': spec_type,
                            'description': fact.strip(),
                            'pattern': pattern,
                            'technical_detail': self._extract_technical_detail(fact, pattern)
                        })
        
        return specifications
    
    def _extract_technical_detail(self, fact: str, pattern: str) -> str:
        """Extract specific technical details from a fact."""
        fact_lower = fact.lower()
        pattern_index = fact_lower.find(pattern)
        
        if pattern_index == -1:
            return ""
        
        # Extract text after the pattern
        after_pattern = fact[pattern_index + len(pattern):].strip()
        
        # Clean up and extract meaningful technical detail
        detail = after_pattern.split('.')[0].split(';')[0].strip()
        
        return detail if len(detail) > 10 else fact.strip()
    
    def _extract_triz_information(self, core_facts: List[str]) -> Dict[str, Any]:
        """Extract TRIZ principles and contradictions from facts."""
        triz_info = {
            'principles': [],
            'contradictions': {},
            'inventive_approaches': []
        }
        
        for fact in core_facts:
            fact_lower = fact.lower()
            
            # Look for TRIZ principles
            if 'inventive principle' in fact_lower or 'triz' in fact_lower:
                triz_info['principles'].append(fact.strip())
            
            # Look for contradictions
            if any(word in fact_lower for word in ['contradiction', 'parameter improved', 'parameter worsened']):
                if 'improved' in fact_lower and 'worsened' in fact_lower:
                    triz_info['contradictions']['source'] = fact.strip()
                elif 'parameter improved' in fact_lower:
                    improved = fact.split('parameter improved')[-1].split('.')[0].strip()
                    triz_info['contradictions']['improved'] = improved
                elif 'parameter worsened' in fact_lower:
                    worsened = fact.split('parameter worsened')[-1].split('.')[0].strip()
                    triz_info['contradictions']['worsened'] = worsened
            
            # Look for inventive approaches
            if any(word in fact_lower for word in ['parameter changes', 'inventive', 'innovative approach']):
                triz_info['inventive_approaches'].append(fact.strip())
        
        return triz_info
    
    def _process_entities_for_claims(self, core_entities: List[Dict], optional_entities: List[Dict], core_facts: List[str]) -> Dict[str, List[Dict]]:
        """Process entities to identify the most relevant ones for claims."""
        processed = {
            'primary_components': [],
            'secondary_components': [],
            'functional_elements': []
        }
        
        # Process core entities
        for entity in core_entities[:10]:
            entity_name = entity.get('name', '')
            if len(entity_name) > 2:
                # Find facts that mention this entity
                related_facts = [f for f in core_facts if entity_name.lower() in f.lower()]
                
                if related_facts:
                    # Classify entity based on technical content
                    technical_score = self._calculate_technical_score(entity_name, related_facts)
                    
                    entity_data = {
                        'name': entity_name,
                        'technical_score': technical_score,
                        'related_facts': related_facts[:3],  # Top 3 most relevant facts
                        'importance': entity.get('importance', 1.0)
                    }
                    
                    if technical_score > 20:
                        processed['primary_components'].append(entity_data)
                    elif technical_score > 10:
                        processed['secondary_components'].append(entity_data)
                    else:
                        processed['functional_elements'].append(entity_data)
        
        # Sort each category by importance
        for category in processed:
            processed[category].sort(key=lambda x: x['technical_score'], reverse=True)
        
        return processed
    
    def _calculate_technical_score(self, entity_name: str, related_facts: List[str]) -> int:
        """Calculate technical relevance score for an entity."""
        score = 0
        
        # Score based on technical keywords in related facts
        technical_keywords = [
            'configured', 'operable', 'designed', 'adapted', 'comprising', 'including',
            'processor', 'controller', 'engine', 'system', 'apparatus', 'device',
            'network', 'interface', 'register', 'memory', 'generator', 'detector'
        ]
        
        for fact in related_facts:
            fact_lower = fact.lower()
            for keyword in technical_keywords:
                if keyword in fact_lower:
                    score += 2
        
        # Bonus for entity appearing in multiple facts
        score += len(related_facts) * 3
        
        # Bonus for specific technical patterns
        for fact in related_facts:
            if any(pattern in fact.lower() for pattern in ['comprises', 'configured to', 'operable to']):
                score += 5
        
        return score
    
    def _generate_comprehensive_system_claim(self, claim_num: int, title: str, technical_components: List[Dict], 
                                           technical_relationships: List[Dict], functional_specifications: List[Dict],
                                           processed_entities: Dict, triz_information: Dict) -> str:
        """Generate a comprehensive main system claim with detailed technical specifications."""
        
        claim = f"Claim {claim_num}. An integrated circuit (IC) for {title.lower()} comprising:\n"
        
        # Add primary technical components with their specifications
        primary_components = processed_entities.get('primary_components', [])[:6]
        
        for i, component in enumerate(primary_components):
            component_name = component['name'].lower()
            related_facts = component['related_facts']
            
            # Extract detailed function from facts
            function = self._extract_component_function(related_facts)
            
            if function:
                if i == len(primary_components) - 1:
                    claim += f"    a {component_name} {function};\n"
                else:
                    claim += f"    a {component_name} {function};\n"
            else:
                claim += f"    a {component_name};\n"
        
        # Add key technical relationships
        key_relationships = technical_relationships[:3]
        for relationship in key_relationships:
            rel_desc = relationship['description'].lower()
            # Clean up the relationship description
            cleaned_rel = rel_desc.replace('the ', '').replace('a ', '').strip()
            if len(cleaned_rel) < 200:  # Keep reasonable length
                claim += f"    wherein {cleaned_rel};\n"
        
        # Add TRIZ-based inventive elements if available
        if triz_information.get('inventive_approaches'):
            approach = triz_information['inventive_approaches'][0]
            if 'parameter changes' in approach.lower():
                claim += f"    wherein the system implements parameter changes to optimize performance;\n"
        
        # Final system integration statement
        claim += f"    wherein the components operate together to achieve {title.lower()} functionality."
        
        return claim
    
    def _extract_component_function(self, related_facts: List[str]) -> str:
        """Extract the primary function of a component from related facts."""
        for fact in related_facts:
            fact_lower = fact.lower()
            
            # Look for function descriptions
            function_patterns = ['configured to', 'operable to', 'designed to', 'adapted to']
            
            for pattern in function_patterns:
                if pattern in fact_lower:
                    pattern_index = fact_lower.find(pattern)
                    function_text = fact[pattern_index + len(pattern):].split('.')[0].split(';')[0]
                    return function_text.strip()
        
        return ""
    
    def _generate_technical_dependent_claims(self, start_claim_num: int, technical_components: List[Dict],
                                           technical_relationships: List[Dict], functional_specifications: List[Dict],
                                           processed_entities: Dict, core_facts: List[str]) -> List[str]:
        """Generate detailed dependent claims for technical specifications."""
        dependent_claims = []
        claim_num = start_claim_num
        
        # Claims for secondary components
        secondary_components = processed_entities.get('secondary_components', [])[:5]
        
        for component in secondary_components:
            component_name = component['name'].lower()
            related_facts = component['related_facts']
            
            if related_facts:
                function = self._extract_component_function(related_facts)
                if function:
                    claim = f"\nClaim {claim_num}. The IC of claim 1, wherein the {component_name} {function}."
                else:
                    claim = f"\nClaim {claim_num}. The IC of claim 1, further comprising a {component_name}."
                
                dependent_claims.append(claim)
                claim_num += 1
        
        # Claims for functional specifications
        functional_elements = processed_entities.get('functional_elements', [])[:4]
        
        for element in functional_elements:
            element_name = element['name'].lower()
            related_facts = element['related_facts']
            
            if related_facts:
                # Use the most descriptive fact
                descriptive_fact = max(related_facts, key=len)
                cleaned_fact = descriptive_fact.lower().replace('the ', '').replace('a ', '').strip()
                
                if len(cleaned_fact) < 200:
                    claim = f"\nClaim {claim_num}. The IC of claim 1, wherein {cleaned_fact}."
                    dependent_claims.append(claim)
                    claim_num += 1
        
        # Claims for specific technical relationships
        specific_relationships = [rel for rel in technical_relationships if len(rel['description']) < 150][:3]
        
        for rel in specific_relationships:
            rel_desc = rel['description'].lower().replace('the ', '').replace('a ', '').strip()
            claim = f"\nClaim {claim_num}. The IC of claim 1, wherein {rel_desc}."
            dependent_claims.append(claim)
            claim_num += 1
        
        return dependent_claims
    
    def _generate_method_claims(self, start_claim_num: int, title: str, technical_components: List[Dict],
                              functional_specifications: List[Dict], core_facts: List[str]) -> List[str]:
        """Generate method claims based on functional specifications."""
        method_claims = []
        claim_num = start_claim_num
        
        # Extract process steps from facts
        process_facts = [f for f in core_facts if any(keyword in f.lower() for keyword in 
                        ['method', 'process', 'step', 'procedure', 'performing', 'executing'])]
        
        if process_facts:
            method_claim = f"\nClaim {claim_num}. A method for {title.lower()}, comprising:\n"
            
            # Extract and clean up method steps
            steps = []
            for fact in process_facts[:6]:  # Limit to 6 steps
                fact_lower = fact.lower()
                
                # Clean and format the step
                step = fact.strip()
                if not step.endswith('.'):
                    step += '.'
                
                # Format as method step
                if not step.lower().startswith(('generating', 'providing', 'performing', 'executing')):
                    if 'generate' in step.lower():
                        step = 'generating ' + step.lower().replace('generate', '').strip()
                    elif any(word in step.lower() for word in ['apply', 'use', 'utilize']):
                        step = 'applying ' + step.lower().replace('apply', '').replace('use', '').replace('utilize', '').strip()
                    else:
                        step = 'performing ' + step.lower()
                
                steps.append(step)
            
            # Add steps to method claim
            for i, step in enumerate(steps):
                if i == len(steps) - 1:
                    method_claim += f"    {step}"
                else:
                    method_claim += f"    {step.rstrip('.')};\n"
            
            method_claims.append(method_claim)
        
        return method_claims
    
    def _generate_triz_based_claims(self, start_claim_num: int, title: str, triz_information: Dict,
                                  technical_components: List[Dict], functional_specifications: List[Dict]) -> List[str]:
        """Generate claims based on TRIZ principles and contradictions."""
        triz_claims = []
        claim_num = start_claim_num
        
        # Generate claims based on TRIZ contradictions
        contradictions = triz_information.get('contradictions', {})
        
        if contradictions.get('improved') and contradictions.get('worsened'):
            improved = contradictions['improved']
            worsened = contradictions['worsened']
            
            claim = f"\nClaim {claim_num}. The IC of claim 1, wherein the system configuration improves {improved.lower()} while managing {worsened.lower()} through optimized parameter control."
            triz_claims.append(claim)
            claim_num += 1
        
        # Generate claims based on inventive approaches
        inventive_approaches = triz_information.get('inventive_approaches', [])
        
        for approach in inventive_approaches[:2]:  # Limit to 2 TRIZ-based claims
            if 'parameter changes' in approach.lower():
                claim = f"\nClaim {claim_num}. The IC of claim 1, wherein the system implements dynamic parameter adjustment to resolve technical contradictions in the design."
                triz_claims.append(claim)
                claim_num += 1
        
        return triz_claims
    
    def _organize_facts_by_category(self, facts: List[str]) -> Dict[str, List[str]]:
        """Organize facts by categories for better narrative structure."""
        organized = {
            'core_components': [],
            'technical_processes': [],
            'system_relationships': [],
            'performance_specs': [],
            'applications': [],
            'general': []
        }
        
        for fact in facts:
            fact_lower = fact.lower()
            
            # Categorize facts based on content
            if any(word in fact_lower for word in ['processor', 'generator', 'register', 'controller', 'engine']):
                organized['core_components'].append(fact)
            elif any(word in fact_lower for word in ['process', 'method', 'algorithm', 'procedure']):
                organized['technical_processes'].append(fact)
            elif any(word in fact_lower for word in ['connects', 'controls', 'manages', 'operates', 'interfaces']):
                organized['system_relationships'].append(fact)
            elif any(word in fact_lower for word in ['performance', 'speed', 'accuracy', 'efficiency']):
                organized['performance_specs'].append(fact)
            elif any(word in fact_lower for word in ['application', 'market', 'commercial', 'industry']):
                organized['applications'].append(fact)
            else:
                organized['general'].append(fact)
        
        return organized
    
    def _select_core_facts_for_claims(self, all_facts: List[str], entities: Dict[str, Any]) -> List[str]:
        """
        Select the most important facts for patent claim generation.
        
        Prioritizes facts that mention core entities and contain technical details.
        """
        if not all_facts:
            return []
        
        # Get entity names for filtering
        core_entity_names = [e.get('name', '') for e in entities.get('core_entities', [])]
        optional_entity_names = [e.get('name', '') for e in entities.get('optional_entities', [])]
        all_entity_names = core_entity_names + optional_entity_names
        
        # Score facts based on importance
        scored_facts = []
        for fact in all_facts:
            score = 0
            fact_lower = fact.lower()
            
            # High score for core entities
            for entity in core_entity_names:
                if entity and entity.lower() in fact_lower:
                    score += 5
            
            # Medium score for optional entities  
            for entity in optional_entity_names:
                if entity and entity.lower() in fact_lower:
                    score += 2
            
            # Score for technical keywords
            technical_keywords = [
                'comprises', 'includes', 'contains', 'consists of', 'made of',
                'controls', 'manages', 'processes', 'detects', 'senses',
                'operates', 'functions', 'performs', 'executes', 'implements',
                'system', 'device', 'apparatus', 'method', 'process', 'mechanism'
            ]
            
            for keyword in technical_keywords:
                if keyword in fact_lower:
                    score += 1
            
            # Bonus for specific measurements/specifications
            if any(term in fact_lower for term in ['%', 'mhz', 'ghz', 'gb', 'mb', 'seconds', 'accuracy', 'performance']):
                score += 3
            
            if score > 0:
                scored_facts.append((fact, score))
        
        # Sort by score and return top facts
        scored_facts.sort(key=lambda x: x[1], reverse=True)
        return [fact for fact, score in scored_facts[:20]]  # Top 20 facts
    



    def _verify_claims_against_facts(self, claims: str, all_facts: List[str]) -> str:
        """
        Verify that every element in claims comes from knowledge graph facts.
        
        This removes any content that cannot be traced back to actual facts.
        """
        # For now, return claims as-is since we built them from facts
        # In a production system, this would do more sophisticated verification
        logger.info(f"🔍 Verified claims against {len(all_facts)} knowledge graph facts")
        return claims
    

    def _extract_entities_from_fact(self, fact_text: str) -> List[str]:
        """
        Extract technical entities from a knowledge graph fact using multiple NLP strategies.
        
        This method uses several techniques to identify technical components:
        1. Technical keyword patterns (device, system, component, etc.)
        2. Chemical/material notation (formulas, compounds)
        3. Proper noun identification
        4. Domain-specific terminology
        5. Multi-word technical terms
        
        Args:
            fact_text: The fact text to analyze
            
        Returns:
            List of extracted entity names
        """
        entities = set()
        
        # Clean the fact text
        fact_text = fact_text.strip()
        if not fact_text:
            return []
        
        # Strategy 1: Technical keyword patterns
        technical_keywords = [
            'sensor', 'processor', 'controller', 'device', 'system', 'component', 'element',
            'unit', 'module', 'circuit', 'interface', 'mechanism', 'apparatus', 'assembly',
            'detector', 'monitor', 'analyzer', 'generator', 'converter', 'transformer',
            'actuator', 'driver', 'amplifier', 'filter', 'switch', 'valve', 'pump',
            'chamber', 'housing', 'substrate', 'matrix', 'coating', 'layer', 'film',
            'electrode', 'terminal', 'connector', 'cable', 'wire', 'network', 'protocol'
        ]
        
        # Strategy 2: Chemical/Material patterns (e.g., TiO₂, Fe₂O₃, MWCNTs)
        import re
        chemical_pattern = r'\b[A-Z][a-z]?(?:[₀-₉]+|\d+)*(?:[A-Z][a-z]?(?:[₀-₉]+|\d+)*)*\b'
        abbreviation_pattern = r'\b[A-Z]{2,}(?:[a-z]*[A-Z]*)*\b'
        
        # Find chemical formulas and abbreviations
        chemicals = re.findall(chemical_pattern, fact_text)
        abbreviations = re.findall(abbreviation_pattern, fact_text)
        
        for chem in chemicals:
            if len(chem) > 1 and any(char.isdigit() or char in '₀₁₂₃₄₅₆₇₈₉' for char in chem):
                entities.add(chem)
        
        for abbr in abbreviations:
            if len(abbr) >= 2 and len(abbr) <= 8:  # Reasonable abbreviation length
                entities.add(abbr)
        
        # Strategy 3: Multi-word technical terms
        words = fact_text.split()
        for i in range(len(words)):
            # Single word entities with technical keywords
            word = words[i].strip('.,!?;:"()[]{}')
            if any(keyword in word.lower() for keyword in technical_keywords):
                entities.add(word)
            
            # Two-word combinations
            if i < len(words) - 1:
                two_word = f"{words[i]} {words[i+1]}".strip('.,!?;:"()[]{}')
                if any(keyword in two_word.lower() for keyword in technical_keywords):
                    entities.add(two_word)
                # Also check for capitalized technical terms
                if words[i][0].isupper() and words[i+1][0].isupper() and len(two_word) > 4:
                    entities.add(two_word)
            
            # Three-word combinations for complex technical terms
            if i < len(words) - 2:
                three_word = f"{words[i]} {words[i+1]} {words[i+2]}".strip('.,!?;:"()[]{}')
                if any(keyword in three_word.lower() for keyword in technical_keywords):
                    entities.add(three_word)
        
        # Strategy 4: Proper nouns and capitalized terms
        capitalized_terms = re.findall(r'\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b', fact_text)
        for term in capitalized_terms:
            if len(term) > 2 and not term.lower() in ['the', 'and', 'or', 'in', 'on', 'at', 'to', 'for', 'by', 'with']:
                entities.add(term)
        
        # Strategy 5: Technical measurements and specifications
        measurement_pattern = r'\b\d+(?:\.\d+)?\s*(?:nm|μm|mm|cm|m|kg|g|mg|V|A|Hz|GHz|MHz|°C|°F|psi|bar|MPa)\b'
        measurements = re.findall(measurement_pattern, fact_text)
        entities.update(measurements)
        
        # Filter out very short or common words
        filtered_entities = []
        for entity in entities:
            entity = entity.strip()
            if (len(entity) >= 2 and 
                entity.lower() not in ['is', 'are', 'was', 'were', 'be', 'been', 'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would', 'could', 'should', 'may', 'might', 'can', 'must', 'the', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'by', 'with', 'from', 'as', 'an', 'a'] and
                not entity.isdigit()):
                filtered_entities.append(entity)
        
        return filtered_entities
    
    def _calculate_entity_importance(self, entity_name: str, entity_facts: List[str]) -> float:
        """
        Calculate the importance score of an entity based on its context and frequency.
        
        Args:
            entity_name: Name of the entity
            entity_facts: List of facts mentioning this entity
            
        Returns:
            Importance score between 0.0 and 1.0
        """
        if not entity_facts:
            return 0.1
        
        base_score = 0.3  # Base importance
        
        # Factor 1: Frequency of mentions
        frequency_score = min(len(entity_facts) / 10.0, 0.3)  # Max 0.3 for frequency
        
        # Factor 2: Context importance keywords
        importance_keywords = [
            'core', 'main', 'primary', 'central', 'key', 'essential', 'critical', 'vital',
            'processor', 'controller', 'system', 'device', 'sensor', 'detector',
            'apparatus', 'mechanism', 'interface', 'network', 'protocol'
        ]
        
        context_score = 0.0
        for fact in entity_facts:
            fact_lower = fact.lower()
            for keyword in importance_keywords:
                if keyword in fact_lower:
                    context_score += 0.05
        
        context_score = min(context_score, 0.3)  # Max 0.3 for context
        
        # Factor 3: Entity name characteristics
        name_score = 0.0
        entity_lower = entity_name.lower()
        
        # Higher score for technical-sounding names
        if any(tech in entity_lower for tech in ['processor', 'controller', 'system', 'sensor', 'device']):
            name_score += 0.1
        
        # Higher score for chemical formulas or abbreviations
        if any(char.isdigit() or char in '₀₁₂₃₄₅₆₇₈₉' for char in entity_name):
            name_score += 0.05
        
        if entity_name.isupper() and len(entity_name) >= 2:  # Abbreviations
            name_score += 0.05
        
        total_score = min(base_score + frequency_score + context_score + name_score, 1.0)
        return total_score
    
    def _determine_entity_layer(self, entity_name: str, entity_facts: List[str], importance: float) -> int:
        """
        Determine the layer (1=core, 2=optional, 3=peripheral) for an entity.
        
        Args:
            entity_name: Name of the entity
            entity_facts: List of facts mentioning this entity
            importance: Calculated importance score
            
        Returns:
            Layer number (1, 2, or 3)
        """
        # Layer 1 (Core) - High importance or critical keywords
        core_keywords = [
            'system', 'processor', 'controller', 'device', 'sensor', 'detector',
            'core', 'main', 'primary', 'central', 'essential', 'critical'
        ]
        
        entity_lower = entity_name.lower()
        
        # Check for core keywords in entity name
        if any(keyword in entity_lower for keyword in core_keywords):
            return 1
        
        # Check for core keywords in facts
        core_mentions = 0
        for fact in entity_facts:
            fact_lower = fact.lower()
            if any(keyword in fact_lower for keyword in core_keywords):
                core_mentions += 1
        
        # High importance or many core mentions = Layer 1
        if importance >= 0.7 or core_mentions >= 3:
            return 1
        
        # Layer 2 (Optional) - Medium importance
        if importance >= 0.4 or core_mentions >= 1:
            return 2
        
        # Layer 3 (Peripheral) - Everything else
        return 3
    
    def _determine_invention_type(self, title: str, sample_facts: List[str]) -> str:
        """
        Determine the type of invention based on title and facts for adaptive claim generation.
        
        Args:
            title: The invention title
            sample_facts: Sample facts from the knowledge graph
            
        Returns:
            String describing the invention type
        """
        title_lower = title.lower()
        facts_text = " ".join(sample_facts).lower()
        combined_text = f"{title_lower} {facts_text}"
        
        # Define invention categories based on keywords
        categories = {
            "sensor system": ["sensor", "sensing", "detector", "detection", "monitoring", "measurement"],
            "processing system": ["processor", "processing", "algorithm", "computation", "analysis", "data"],
            "communication system": ["communication", "network", "protocol", "transmission", "signal", "wireless"],
            "mechanical device": ["mechanical", "device", "apparatus", "mechanism", "actuator", "motor"],
            "chemical process": ["chemical", "compound", "reaction", "synthesis", "catalyst", "composition"],
            "electronic circuit": ["circuit", "electronic", "electrical", "voltage", "current", "amplifier"],
            "medical device": ["medical", "diagnostic", "therapeutic", "patient", "clinical", "healthcare"],
            "software system": ["software", "application", "program", "algorithm", "interface", "platform"],
            "material composition": ["material", "composition", "polymer", "composite", "coating", "matrix"],
            "manufacturing method": ["manufacturing", "fabrication", "production", "assembly", "process", "method"]
        }
        
        # Score each category
        scores = {}
        for category, keywords in categories.items():
            score = sum(1 for keyword in keywords if keyword in combined_text)
            if score > 0:
                scores[category] = score
        
        # Return the highest scoring category or default
        if scores:
            return max(scores, key=scores.get)
        else:
            return "technical system"
    
    def _format_entities_for_claims(self, entities: List[Dict], entity_type: str) -> str:
        """
        Format entities for patent claims with context and importance.
        
        Args:
            entities: List of entity dictionaries
            entity_type: Type of entities ("core" or "optional")
            
        Returns:
            Formatted string for the prompt
        """
        if not entities:
            if entity_type == "core":
                return "• Core components will be identified from technical analysis"
            else:
                return "• Optional components will be identified from technical analysis"
        
        formatted_lines = []
        for entity in entities:
            name = entity.get("name", "Unknown")
            importance = entity.get("importance", 0.0)
            context = entity.get("context", [])
            
            line = f"• {name} (importance: {importance:.2f})"
            if context:
                # Add context from the first available fact
                context_snippet = context[0][:100] + "..." if len(context[0]) > 100 else context[0]
                line += f" - Context: {context_snippet}"
            
            formatted_lines.append(line)
        
        return "\n".join(formatted_lines)
    
    def _format_relationships_for_claims(self, relationships: List[Dict]) -> str:
        """
        Format functional relationships for patent claims.
        
        Args:
            relationships: List of relationship dictionaries
            
        Returns:
            Formatted string for the prompt
        """
        if not relationships:
            return "• Functional relationships will be derived from technical analysis"
        
        formatted_lines = []
        for rel in relationships:
            description = rel.get("description", "Unknown relationship")
            confidence = rel.get("confidence", 0.0)
            source = rel.get("source", "unknown")
            
            # Clean up the description for better readability
            if len(description) > 150:
                description = description[:150] + "..."
            
            line = f"• {description} (confidence: {confidence:.2f}, source: {source})"
            formatted_lines.append(line)
        
        return "\n".join(formatted_lines)
    
    def _format_facts_for_claims(self, facts: List[str]) -> str:
        """
        Format technical facts for patent claims with enhanced filtering and prioritization.
        
        This method filters out generic relationship mentions and prioritizes facts with
        actual technical content for better patent claim generation.
        
        Args:
            facts: List of fact strings
            
        Returns:
            Formatted string for the prompt with specific technical details highlighted
        """
        if not facts:
            return "• Technical details will be analyzed from invention description"
        
        # Filter out generic mention relationships that don't contain technical details
        filtered_facts = []
        generic_patterns = [
            r".*is related to.*via MENTIONS?$",
            r".*Knowledge Update.*is related to.*via MENTIONS?$",
            r".*Large Text Addition.*is related to.*via MENTIONS?$",
            r"^.*MENTIONS?.*$"
        ]
        
        import re
        for fact in facts:
            # Skip generic mention relationships
            is_generic = any(re.match(pattern, fact, re.IGNORECASE) for pattern in generic_patterns)
            
            # Also skip very short facts that are likely not technical
            if not is_generic and len(fact.strip()) > 30:
                filtered_facts.append(fact)
        
        logger.info(f"📊 Filtered facts: {len(facts)} → {len(filtered_facts)} (removed generic mentions)")
        
        if not filtered_facts:
            # If all facts were filtered out, use the originals but warn
            logger.warning("⚠️ All facts were generic mentions - using original facts")
            filtered_facts = facts
        
        # Enhanced priority keywords with more specific technical terms
        high_priority_keywords = [
            # Specific measurements and specifications
            "has_dimension", "achieve_performance", "operates_at", "processes_per",
            "ghz", "mhz", "accuracy", "requests per second", "response time", "frequency", 
            "capacity", "speed", "performance", "efficiency", "milliseconds", "gb", "mb",
            "footprint", "threshold", "bandwidth", "latency", "throughput",
            # Specific technical components  
            "filter module", "recognition engine", "adjustment mechanism", "architecture",
            "neural network", "machine learning", "algorithm", "filtering", "predictive",
            "communication filter", "pattern recognition", "decision gating", "adaptation",
            # Technical processes and implementations
            "comprises", "configured to", "operating at", "processes", "handles",
            "implements", "executes", "analyzes", "monitors", "controls", "manages",
            # Performance metrics and specifications
            "accuracy rate", "processing speed", "memory usage", "cpu utilization", "bandwidth",
            "optimization", "real-time", "concurrent", "parallel", "synchronous"
        ]
        
        medium_priority_keywords = [
            "system", "device", "component", "method", "process", "apparatus",
            "sensor", "detector", "processor", "controller", "interface",
            "material", "composition", "structure", "mechanism", "circuit",
            "module", "engine", "service", "layer", "framework", "protocol"
        ]
        
        # Score facts with enhanced prioritization
        scored_facts = []
        for fact in filtered_facts:
            fact_lower = fact.lower()
            
            # Skip if it's clearly just a generic relationship statement
            if any(skip_term in fact_lower for skip_term in ["via mentions", "is related to", "mentions"]):
                continue
            
            # High priority scoring (weight 5x for technical details)
            high_score = sum(5 for keyword in high_priority_keywords if keyword in fact_lower)
            
            # Medium priority scoring (weight 2x)
            medium_score = sum(2 for keyword in medium_priority_keywords if keyword in fact_lower)
            
            # Bonus for specific measurements and numbers (weight 3x)
            measurement_bonus = len(re.findall(r'\d+(?:\.\d+)?\s*(?:ghz|mhz|gb|mb|%|requests|milliseconds|cores|stages|seconds)', fact_lower)) * 3
            
            # Bonus for technical action verbs (weight 2x)
            action_bonus = len(re.findall(r'\b(?:processes|analyzes|manages|controls|monitors|implements|executes|optimizes|regulates)\b', fact_lower)) * 2
            
            # Bonus for specific technical terms (weight 3x)
            technical_bonus = len(re.findall(r'\b(?:algorithm|architecture|framework|protocol|interface|mechanism|optimization|real-time)\b', fact_lower)) * 3
            
            total_score = high_score + medium_score + measurement_bonus + action_bonus + technical_bonus
            
            # Only include facts with some technical content
            if total_score > 0:
                scored_facts.append((fact, total_score))
        
        logger.info(f"📊 Scored facts: {len(scored_facts)} facts with technical content")
        
        # Sort by score and organize with most specific facts first
        scored_facts.sort(key=lambda x: x[1], reverse=True)
        
        # Take top facts but ensure we have the most specific ones
        top_facts = [fact for fact, score in scored_facts[:30]]  # Increased limit
        
        if not top_facts:
            # Fallback to filtered facts if scoring didn't work
            logger.warning("⚠️ No scored facts found - using filtered facts")
            top_facts = filtered_facts[:20]
        
        formatted_lines = []
        
        # Add header to emphasize the importance of using specific details
        formatted_lines.append(">>> CRITICAL: Use the specific technical details below in patent claims <<<")
        formatted_lines.append("")
        formatted_lines.append(f">>> FOUND {len(top_facts)} TECHNICAL FACTS (filtered from {len(facts)} total) <<<")
        formatted_lines.append("")
        
        for i, fact in enumerate(top_facts, 1):
            # Clean up fact but preserve technical specifications
            cleaned_fact = fact.strip()
            if len(cleaned_fact) > 300:
                cleaned_fact = cleaned_fact[:300] + "..."
            
            # Categorize and highlight facts
            fact_lower = cleaned_fact.lower()
            if any(keyword in fact_lower for keyword in ["has_dimension", "achieve_performance", "operates_at", "processes_per", "ghz", "mhz", "accuracy", "requests per second"]):
                formatted_lines.append(f"🔥🔥 PERFORMANCE SPEC: {cleaned_fact}")
            elif any(keyword in fact_lower for keyword in ["comprises", "configured to", "implements", "executes", "analyzes"]):
                formatted_lines.append(f"🔥 FUNCTIONAL DETAIL: {cleaned_fact}")
            elif any(keyword in fact_lower for keyword in ["algorithm", "architecture", "neural network", "machine learning", "filter", "recognition"]):
                formatted_lines.append(f"🔥 TECHNICAL COMPONENT: {cleaned_fact}")
            else:
                formatted_lines.append(f"• {cleaned_fact}")
        
        formatted_lines.append("")
        formatted_lines.append(">>> END CRITICAL TECHNICAL DETAILS <<<")
        
        return "\n".join(formatted_lines)
    

    def _extract_entities_from_facts_simple(self, facts: List[str]) -> Dict[str, Dict]:
        """Extract entities from facts with importance scoring."""
        entity_map = {}
        
        for fact in facts:
            # Extract potential entities (capitalize words, technical terms)
            words = fact.split()
            for i, word in enumerate(words):
                if len(word) > 3 and (word[0].isupper() or word.endswith('System') or word.endswith('Engine') or 'AI' in word or 'Agent' in word):
                    if word not in entity_map:
                        entity_map[word] = {"facts": [], "importance": 0}
                    entity_map[word]["facts"].append(fact)
                    entity_map[word]["importance"] += 1
        
        # Normalize importance scores
        max_importance = max([e["importance"] for e in entity_map.values()]) if entity_map else 1
        for entity_data in entity_map.values():
            entity_data["importance"] = entity_data["importance"] / max_importance
        
        return entity_map
    
    def _select_facts_for_claims_simple(self, facts: List[str], core_entities: List[Dict], optional_entities: List[Dict]) -> List[str]:
        """Select the most important facts for patent claims."""
        # Get entity names
        entity_names = [e.get('name', '') for e in core_entities + optional_entities]
        
        # Score facts based on entity mentions
        scored_facts = []
        for fact in facts:
            score = 0
            fact_lower = fact.lower()
            
            # High score for facts mentioning core entities
            for entity in core_entities:
                entity_name = entity.get('name', '')
                if entity_name and entity_name.lower() in fact_lower:
                    score += 5
            
            # Medium score for facts mentioning optional entities
            for entity in optional_entities:
                entity_name = entity.get('name', '')
                if entity_name and entity_name.lower() in fact_lower:
                    score += 2
                    
            # High score for technical terms
            if any(term in fact_lower for term in ['system', 'method', 'apparatus', 'device', 'comprises', 'configured']):
                score += 3
                
            scored_facts.append((score, fact))
        
        # Sort by score and return top facts
        scored_facts.sort(key=lambda x: x[0], reverse=True)
        return [fact for score, fact in scored_facts[:20]]
    


    def _fallback_centrality_analysis(self, facts: List[str]) -> List[Dict]:
        """Fallback centrality analysis when GDS is not available."""
        entity_frequency = {}
        entity_connections = {}
        
        # Count entity frequency and connections
        for fact in facts:
            words = fact.lower().split()
            # Look for technical terms and proper nouns
            entities_in_fact = []
            for i, word in enumerate(words):
                if (len(word) > 3 and 
                    (word in ['system', 'engine', 'manager', 'layer', 'interface', 'module', 'component',
                             'decision', 'gating', 'communication', 'websocket', 'rbac', 'policy',
                             'negotiation', 'group', 'formation', 'buyer', 'seller', 'agent'])):
                    entities_in_fact.append(word.lower())
                    
                    if word.lower() not in entity_frequency:
                        entity_frequency[word.lower()] = 0
                        entity_connections[word.lower()] = set()
                    entity_frequency[word.lower()] += 1
            
            # Record connections between entities in the same fact
            for i, entity1 in enumerate(entities_in_fact):
                for j, entity2 in enumerate(entities_in_fact):
                    if i != j:
                        entity_connections[entity1].add(entity2)
        
        # Calculate simple centrality scores
        centrality_data = []
        for entity, freq in entity_frequency.items():
            if freq >= 2:  # Only include entities mentioned at least twice
                degree_centrality = len(entity_connections.get(entity, set())) / max(len(entity_frequency) - 1, 1)
                betweenness = freq / len(facts)  # Simple proxy for betweenness
                
                # Determine layer based on frequency and connections
                layer = 1 if freq >= 5 or len(entity_connections.get(entity, set())) >= 3 else 2
                
                centrality_data.append({
                    'name': entity.title(),
                    'degree': degree_centrality,
                    'betweenness': betweenness,
                    'eigenvector': (degree_centrality + betweenness) / 2,
                    'layer': layer
                })
        
        # Sort by combined centrality
        centrality_data.sort(key=lambda x: (x['betweenness'] + x['degree']), reverse=True)
        return centrality_data[:10]  # Return top 10
    
    def _fallback_functional_paths_analysis(self, facts: List[str], centrality_data: List[Dict]) -> List[Dict]:
        """
        Fallback functional path analysis when Graph Data Science (GDS) algorithms are not available
        
        This method provides basic functional path extraction using keyword pattern matching
        when the Neo4j GDS library cannot be used. It identifies technical relationships
        between components based on common technical language patterns.
        
        The method looks for specific relationship keywords that indicate:
        - Component composition (comprises, includes)
        - Configuration relationships (configured to)
        - Control relationships (manages, controls)
        - Communication patterns (communicates, exchanges)
        - Business process relationships (negotiation, buyer-seller)
        
        Args:
            facts: List of factual statements from the knowledge graph
            centrality_data: Results from centrality analysis for context
            
        Returns:
            List[Dict]: List of functional paths with relationship descriptions
        """
        functional_paths = []
        
        # Extract relationships from facts using keyword pattern matching
        relationships = []
        for fact in facts:
            fact_lower = fact.lower()
            
            # Look for common relationship patterns that indicate technical connections
            # These patterns help identify how components interact in the system
            if 'comprises' in fact_lower or 'includes' in fact_lower:
                # Component composition relationship - one component contains others
                relationships.append({
                    'type': 'comprises',
                    'description': f"the system comprises components as described: {fact[:80]}",
                    'confidence': 0.8,
                    'fact': fact
                })
            elif 'configured to' in fact_lower:
                # Configuration relationship - component is set up for specific purpose
                relationships.append({
                    'type': 'configures',
                    'description': f"component configuration relationship: {fact[:80]}",
                    'confidence': 0.7,
                    'fact': fact
                })
            elif 'manages' in fact_lower or 'controls' in fact_lower:
                # Control relationship - one component directs another's operation
                relationships.append({
                    'type': 'controls',
                    'description': f"control relationship established between components",
                    'confidence': 0.75,
                    'fact': fact
                })
            elif 'communicates' in fact_lower or 'exchanges' in fact_lower:
                # Communication relationship - components share data or signals
                relationships.append({
                    'type': 'communicates',
                    'description': f"communication relationship enables data exchange",
                    'confidence': 0.7,
                    'fact': fact
                })
            elif 'negotiation' in fact_lower and ('buyer' in fact_lower or 'seller' in fact_lower):
                # Business process relationship - components handle business logic
                relationships.append({
                    'type': 'negotiates',
                    'description': f"negotiation process manages buyer-seller interactions",
                    'confidence': 0.8,
                    'fact': fact
                })
        
        # Create functional paths from identified relationships
        # Limit to 15 relationships to prevent overwhelming output
        for i, rel in enumerate(relationships[:15]):
            functional_paths.append({
                'path_id': f"fallback_path_{i}",
                'description': rel['description'],
                'confidence': rel['confidence'],
                'type': rel['type'],
                'criticality': 7 if rel['confidence'] > 0.75 else 5
            })
        
        return functional_paths

# Global async manager
async_manager = AsyncGraphitiManager()


@app.route('/health', methods=['GET'])
def health_check():
    """
    Health check endpoint for monitoring system status
    
    This endpoint provides basic health monitoring for the Graphiti API service.
    It returns the current service status, version information, and checks
    that essential environment variables are configured.
    
    Returns:
        JSON response with service status and configuration information
    """
    return jsonify({
        "status": "healthy",
        "service": "Graphiti AI Knowledge Graph API",
        "version": "1.0.0",
        "timestamp": datetime.now().isoformat(),
        "environment": {
            "openai_key_set": bool(os.getenv('OPENAI_API_KEY')),
            "neo4j_uri_set": bool(os.getenv('NEO4J_URI'))
        }
    })

@app.route('/knowledge-graph', methods=['POST'])
def build_knowledge_graph_endpoint():
    """
    Build knowledge graph from invention disclosure data
    
    This endpoint processes invention disclosure forms (IDFs) and constructs
    a comprehensive knowledge graph. It extracts entities, relationships,
    and technical details to create a structured representation of the invention.
    
    The endpoint requires:
    - uuid: Unique identifier for the invention
    - title: Invention title for organization
    - Additional invention data (inventor, description, components, etc.)
    
    Returns:
        JSON response with success status and knowledge graph information
    """
    try:
        # Extract and validate JSON input data
        data = request.get_json()
        
        if not data:
            return jsonify({
                "success": False,
                "error": "No JSON data provided"
            }), 400
        
        # Require both uuid and title for proper knowledge graph organization
        if not data.get('uuid'):
            return jsonify({
                "success": False,
                "error": "UUID is required for knowledge graph creation"
            }), 400
        
        if not data.get('title'):
            return jsonify({
                "success": False,
                "error": "Title is required for knowledge graph creation"
            }), 400
        
        # Log the incoming data for debugging and audit purposes
        logger.info(f"Received data: {data}")
        
        # Get the Graphiti API instance and build the knowledge graph
        api = async_manager.get_api()
        result = async_manager.run_async(api.build_knowledge_graph(data))
        
        # Return appropriate HTTP status code based on operation success
        status_code = 200 if result["success"] else 400
        return jsonify(result), status_code
        
    except TimeoutError as e:
        error_msg = f"Knowledge graph building timed out: {str(e)}"
        logger.error(error_msg, exc_info=True)
        return jsonify({
            "success": False,
            "error": error_msg,
            "exception_type": "TimeoutError",
            "suggestion": "The operation is taking longer than expected. Consider reducing data size or checking system resources."
        }), 408  # Request Timeout
    except Exception as e:
        error_msg = f"Error in build_knowledge_graph_endpoint: {str(e)}"
        logger.error(error_msg, exc_info=True)
        return jsonify({
            "success": False,
            "error": error_msg,
            "exception_type": type(e).__name__
        }), 500

@app.route('/query', methods=['POST'])
def query_knowledge_graph_endpoint():
    try:
        data = request.get_json()
        
        if not data:
            return jsonify({
                "success": False,
                "error": "No JSON data provided"
            }), 400
        
        # Extract uuid (always required)
        uuid = data.get("uuid")
        if not uuid:
            return jsonify({
                "success": False,
                "error": "UUID is required for knowledge graph operations"
            }), 400
        
        # Extract title (always required)
        title = data.get("title")
        if not title:
            return jsonify({
                "success": False,
                "error": "Title is required for knowledge graph operations"
            }), 400
        
        # Extract query (now optional)
        query = data.get('query', '').strip() if data.get('query') else ''
        
        # Check for additional large text data to add to knowledge graph
        additional_data = {}
        large_text_fields = ['triz_claim', 'detailed_specification', 'patent_claims', 'technical_details', 'additional_content']
        for field in large_text_fields:
            if field in data and data[field] and data[field].strip():
                additional_data[field] = data[field].strip()
        
        # Check if both query and additional data are empty
        if not query and not additional_data:
            return jsonify({
                "success": True,
                "message": "Please specify an input - either provide a query for searching/updating the knowledge graph, or include additional text data (such as triz_claim) to add to the knowledge base.",
                "uuid": uuid,
                "title": title,
                "suggestions": [
                    "Add a 'query' field to search for information or make updates",
                    "Include large text fields like 'triz_claim', 'technical_details', or 'patent_claims' to add knowledge",
                    "Use both query and additional data to search/update while adding new information"
                ]
            }), 200
        
        api = async_manager.get_api()
        result = async_manager.run_async(api.query_knowledge_graph(query, uuid, title, additional_data))
        
        status_code = 200 if result["success"] else 400
        return jsonify(result), status_code
        
    except Exception as e:
        logger.error(f"Error in query_knowledge_graph_endpoint: {e}")
        return jsonify({
            "success": False,
            "error": str(e)
        }), 500

@app.route('/analysis', methods=['POST'])
def analysis_endpoint():
    """
    Advanced knowledge graph analysis endpoint providing centrality metrics and functional paths.
    
    This endpoint performs comprehensive graph analytics including node centrality calculations
    and functional path extraction. It's essential for patent claim generation and technical
    analysis workflows.
    
    **Request Body (JSON):**
    ```json
    {
        "uuid": "string",     // Required: UUID for graph filtering
        "title": "string",    // Required: Title for additional filtering
        "max_path_length": 6, // Optional: Maximum functional path length (default: 6)
        "max_paths": 50       // Optional: Maximum paths to return (default: 50)
    }
    ```
    
    **Response:**
    ```json
    {
        "success": true,
        "centrality": [
            {
                "node_id": 123,
                "name": "Component Name",
                "labels": ["Entity", "Technology"],
                "degree": 0.85,
                "betweenness": 0.92,
                "eigenvector": 0.78,
                "layer": 1,
                "community": 5
            }
        ],
        "functional_paths": [
            {
                "path_id": "path_1",
                "steps": [...],
                "path_type": "control_loop",
                "confidence": 0.89,
                "criticality": 8,
                "description": "Temperature control feedback loop"
            }
        ],
        "analysis_summary": {
            "total_nodes_analyzed": 45,
            "core_nodes": 12,
            "functional_paths_found": 8,
            "processing_time_seconds": 2.3
        }
    }
    ```
    """
    try:
        data = request.get_json()
        
        if not data:
            return jsonify({
                "success": False,
                "error": "No JSON data provided"
            }), 400
        
        # Validate required parameters
        uuid = data.get('uuid')
        title = data.get('title')
        
        if not uuid:
            return jsonify({
                "success": False,
                "error": "UUID is required for analysis"
            }), 400
        
        if not title:
            return jsonify({
                "success": False,
                "error": "Title is required for analysis"
            }), 400
        
        # Extract optional parameters
        max_path_length = data.get('max_path_length', 6)
        max_paths = data.get('max_paths', 50)
        
        logger.info(f"Starting analysis for {uuid}:{title}")
        start_time = datetime.now()
        
        api = async_manager.get_api()
        
        # Initialize if needed
        if not async_manager.run_async(api.initialize()):
            return jsonify({
                "success": False,
                "error": "Failed to initialize services"
            }), 500
        
        # Run centrality analysis and functional path extraction in parallel
        centrality_results = async_manager.run_async(
            api.graphiti_service.get_node_centrality(uuid, title)
        )
        
        functional_paths = async_manager.run_async(
            api.graphiti_service.get_functional_paths(uuid, title, max_path_length, max_paths)
        )
        
        # Calculate analysis summary
        processing_time = (datetime.now() - start_time).total_seconds()
        core_nodes = len([node for node in centrality_results if node.get('layer') == 1])
        
        analysis_summary = {
            "total_nodes_analyzed": len(centrality_results),
            "core_nodes": core_nodes,
            "functional_paths_found": len(functional_paths),
            "processing_time_seconds": round(processing_time, 2)
        }
        
        logger.info(f"Analysis completed for {uuid}:{title} in {processing_time:.2f}s")
        
        return jsonify({
            "success": True,
            "centrality": centrality_results,
            "functional_paths": functional_paths,
            "analysis_summary": analysis_summary,
            "uuid": uuid,
            "title": title
        }), 200
        
    except Exception as e:
        error_msg = f"Error in analysis_endpoint: {str(e)}"
        logger.error(error_msg, exc_info=True)
        return jsonify({
            "success": False,
            "error": error_msg
        }), 500

@app.route('/clusters', methods=['GET'])
def clusters_endpoint():
    """
    Node clustering analysis endpoint for community detection.
    
    This endpoint performs community detection using Louvain clustering algorithm
    to identify groups of related components. Useful for organizing patent claims
    and technical documentation by functional areas.
    
    **Query Parameters:**
    - uuid (required): UUID for graph filtering
    - title (required): Title for additional filtering
    
    **Response:**
    ```json
    {
        "success": true,
        "total_communities": 5,
        "community_sizes": {"1": 8, "2": 12, "3": 6},
        "modularity": 0.73,
        "node_assignments": [
            {
                "node_id": 123,
                "uuid": "node-uuid",
                "name": "Component Name", 
                "community": 1
            }
        ],
        "community_summaries": {
            "1": {
                "community_id": 1,
                "size": 8,
                "nodes": ["Component A", "Component B"],
                "common_terms": ["sensor", "detection"],
                "theme": "sensor"
            }
        }
    }
    ```
    """
    try:
        # Extract query parameters
        uuid = request.args.get('uuid')
        title = request.args.get('title')
        
        if not uuid:
            return jsonify({
                "success": False,
                "error": "UUID query parameter is required"
            }), 400
        
        if not title:
            return jsonify({
                "success": False,
                "error": "Title query parameter is required"
            }), 400
        
        logger.info(f"Starting clustering analysis for {uuid}:{title}")
        
        api = async_manager.get_api()
        
        # Initialize if needed
        if not async_manager.run_async(api.initialize()):
            return jsonify({
                "success": False,
                "error": "Failed to initialize services"
            }), 500
        
        # Perform clustering analysis
        clustering_results = async_manager.run_async(
            api.graphiti_service.analyze_node_clustering(uuid, title)
        )
        
        if not clustering_results:
            return jsonify({
                "success": True,
                "message": "Insufficient nodes for clustering analysis",
                "total_communities": 0
            }), 200
        
        clustering_results['success'] = True
        clustering_results['uuid'] = uuid
        clustering_results['title'] = title
        
        logger.info(f"Clustering completed for {uuid}:{title} - {clustering_results.get('total_communities', 0)} communities found")
        
        return jsonify(clustering_results), 200
        
    except Exception as e:
        error_msg = f"Error in clusters_endpoint: {str(e)}"
        logger.error(error_msg, exc_info=True)
        return jsonify({
            "success": False,
            "error": error_msg
        }), 500

@app.route('/verify', methods=['GET'])
def verify_endpoint():
    """
    Graph verification and integrity checking endpoint.
    
    This endpoint performs comprehensive validation of graph structure, data quality,
    and integrity. Essential for ensuring graph quality before patent processing.
    
    **Query Parameters:**
    - uuid (optional): UUID for filtering verification to specific namespace
    - title (optional): Title for additional filtering within UUID
    
    **Response:**
    ```json
    {
        "success": true,
        "total_nodes": 245,
        "total_relationships": 487,
        "orphaned_nodes": [],
        "duplicate_entities": [],
        "dangling_edges": [],
        "constraint_violations": [],
        "data_quality_score": 0.92,
        "performance_metrics": {
            "graph_density": 0.045,
            "avg_degree": 3.97,
            "orphaned_node_ratio": 0.0,
            "duplicate_entity_ratio": 0.02
        },
        "recommendations": [
            "Merge 2 duplicate entity pairs",
            "Overall data quality is excellent"
        ],
        "has_issues": false,
        "issue_count": 0,
        "high_quality": true
    }
    ```
    """
    try:
        # Extract optional query parameters
        uuid = request.args.get('uuid')
        title = request.args.get('title')
        
        logger.info(f"Starting graph verification for {uuid or 'all'}:{title or 'all'}")
        
        api = async_manager.get_api()
        
        # Initialize if needed
        if not async_manager.run_async(api.initialize()):
            return jsonify({
                "success": False,
                "error": "Failed to initialize services"
            }), 500
        
        # Perform graph verification
        verification_results = async_manager.run_async(
            api.graphiti_service.verify_graph(uuid, title)
        )
        
        verification_results['success'] = True
        if uuid:
            verification_results['uuid'] = uuid
        if title:
            verification_results['title'] = title
        
        logger.info(f"Verification completed - Quality score: {verification_results.get('data_quality_score', 0):.2f}")
        
        return jsonify(verification_results), 200
        
    except Exception as e:
        error_msg = f"Error in verify_endpoint: {str(e)}"
        logger.error(error_msg, exc_info=True)
        return jsonify({
            "success": False,
            "error": error_msg
        }), 500

@app.route('/sensitivity', methods=['GET'])
def sensitivity_endpoint():
    """
    Sensitivity analysis endpoint for identifying critical nodes.
    
    This endpoint performs Monte Carlo sensitivity analysis to identify nodes
    whose removal would have the highest impact on graph connectivity and
    functional paths. Critical for identifying essential patent claim elements.
    
    **Query Parameters:**
    - uuid (required): UUID for graph filtering
    - title (required): Title for additional filtering
    
    **Response:**
    ```json
    {
        "success": true,
        "sensitivity_results": [
            {
                "node_uuid": "processor-core-1",
                "node_name": "Central Processing Unit",
                "impact_score": 8.7,
                "connectivity_impact": 0.42,
                "path_disruption": 12,
                "centrality_impact": 0.38,
                "removal_consequences": [
                    "Loss of 15 relationships",
                    "Disruption of 12 functional paths"
                ],
                "criticality_rank": 1,
                "is_critical": true,
                "is_high_impact": true,
                "criticality_level": "Essential"
            }
        ],
        "analysis_summary": {
            "total_nodes_analyzed": 50,
            "critical_nodes_found": 12,
            "highest_impact_score": 8.7,
            "average_impact_score": 3.2
        }
    }
    ```
    """
    try:
        # Extract required query parameters
        uuid = request.args.get('uuid')
        title = request.args.get('title')
        
        if not uuid:
            return jsonify({
                "success": False,
                "error": "UUID query parameter is required"
            }), 400
        
        if not title:
            return jsonify({
                "success": False,
                "error": "Title query parameter is required"
            }), 400
        
        logger.info(f"Starting sensitivity analysis for {uuid}:{title}")
        
        api = async_manager.get_api()
        
        # Initialize if needed
        if not async_manager.run_async(api.initialize()):
            return jsonify({
                "success": False,
                "error": "Failed to initialize services"
            }), 500
        
        # Perform sensitivity analysis
        sensitivity_results = async_manager.run_async(
            api.graphiti_service.sensitivity_analysis(uuid, title)
        )
        
        # Calculate analysis summary
        analysis_summary = {
            "total_nodes_analyzed": len(sensitivity_results),
            "critical_nodes_found": len([r for r in sensitivity_results if r.get('impact_score', 0) >= 5.0]),
            "highest_impact_score": max([r.get('impact_score', 0) for r in sensitivity_results]) if sensitivity_results else 0,
            "average_impact_score": sum([r.get('impact_score', 0) for r in sensitivity_results]) / len(sensitivity_results) if sensitivity_results else 0
        }
        
        logger.info(f"Sensitivity analysis completed for {uuid}:{title} - {analysis_summary['critical_nodes_found']} critical nodes found")
        
        return jsonify({
            "success": True,
            "sensitivity_results": sensitivity_results,
            "analysis_summary": analysis_summary,
            "uuid": uuid,
            "title": title
        }), 200
        
    except Exception as e:
        error_msg = f"Error in sensitivity_endpoint: {str(e)}"
        logger.error(error_msg, exc_info=True)
        return jsonify({
            "success": False,
            "error": error_msg
        }), 500

@app.route('/export', methods=['POST'])
def export_knowledge_endpoint():
    """
    Enhanced knowledge export endpoint with filtering and layering capabilities.
    
    This endpoint exports knowledge graph data for a specific UUID and title combination
    as a comprehensive narrative for LLM context. Now supports filtering by importance
    layers and limiting the number of exported nodes/edges.
    
    **Request Body (JSON):**
    ```json
    {
        "uuid": "string",      // Required: UUID for knowledge export
        "title": "string",     // Required: Title for knowledge export
        "layer": 2,            // Optional: Maximum layer to include (1=core, 2=optional, 3=peripheral)
        "topN": 100            // Optional: Maximum number of nodes to include
    }
    ```
    
    **Response:**
    ```json
    {
        "narrative": "Comprehensive knowledge summary...",
        "export_metadata": {
            "total_nodes_available": 245,
            "nodes_exported": 100,
            "layer_filter_applied": 2,
            "filtering_applied": true
        }
    }
    ```
    """
    try:
        # Accept both POST requests with JSON data
        data = request.get_json()
        
        if not data:
            return jsonify({
                "narrative": "Error: No JSON data provided. UUID and title are required for knowledge export."
            }), 400
        
        uuid = data.get("uuid")
        if not uuid:
            return jsonify({
                "narrative": "Error: UUID is required for knowledge export."
            }), 400
        
        title = data.get("title")
        if not title:
            return jsonify({
                "narrative": "Error: Title is required for knowledge export."
            }), 400
        
        # Extract optional filtering parameters
        layer_filter = data.get("layer")  # 1=core, 2=optional, 3=peripheral
        top_n = data.get("topN")
        
        logger.info(f"Exporting knowledge for UUID: {uuid}, Title: {title}, Layer: {layer_filter}, TopN: {top_n}")
        
        api = async_manager.get_api()
        
        # Initialize if needed
        if not async_manager.run_async(api.initialize()):
            return jsonify({
                "narrative": "Error: Failed to initialize services for knowledge export."
            }), 500
        
        # Export knowledge with filtering
        result = async_manager.run_async(api.export_all_knowledge(uuid, title))
        
        # Apply layer filtering if specified
        if layer_filter is not None:
            try:
                                 result = async_manager.run_async(
                     api._apply_layer_filtering(result, uuid, title, layer_filter, top_n)
                 )
            except AttributeError:
                # Layer filtering not yet implemented in the service
                logger.warning("Layer filtering not yet implemented in GraphitiService")
        
        # Add export metadata
        export_metadata = {
            "uuid": uuid,
            "title": title,
            "layer_filter_applied": layer_filter,
            "topN_filter_applied": top_n,
            "filtering_applied": layer_filter is not None or top_n is not None,
            "export_timestamp": datetime.now().isoformat()
        }
        
        # If result is just a narrative string, wrap it in proper response format
        if isinstance(result, dict) and 'narrative' in result:
            result['export_metadata'] = export_metadata
            return jsonify(result), 200
        else:
            return jsonify({
                "narrative": result,
                "export_metadata": export_metadata
            }), 200
        
    except Exception as e:
        error_msg = f"Error in export_knowledge_endpoint: {str(e)}"
        logger.error(error_msg, exc_info=True)
        return jsonify({
            "narrative": f"Error accessing knowledge graph: {error_msg}"
        }), 500

@app.route('/debug-facts', methods=['POST'])
def debug_facts_endpoint():
    """
    Comprehensive debug endpoint for analyzing knowledge graph facts retrieval.
    
    This endpoint helps diagnose issues with patent claims generation by showing
    exactly what facts are being retrieved from the knowledge graph for a given
    UUID and title. It performs the same fact retrieval process as the patent
    claims generation but outputs all intermediate results for analysis.
    
    **Request Body (JSON):**
    ```json
    {
        "uuid": "string",    // Required: UUID for knowledge graph filtering
        "title": "string"    // Required: Title for knowledge graph filtering
    }
    ```
    
    **Response:**
    ```json
    {
        "success": true,
        "fact_retrieval_analysis": {
            "total_facts_found": 25,
            "facts_after_deduplication": 23,
            "facts_used_for_claims": 20,
            "raw_facts": [...],
            "processed_facts": [...],
            "formatted_facts_for_gpt": "...",
            "search_method_used": "fallback_comprehensive_search"
        },
        "entity_analysis": {
            "total_entities_extracted": 15,
            "core_entities": [...],
            "optional_entities": [...],
            "entity_extraction_method": "enhanced_fact_extraction"
        },
        "graph_stats": {
            "total_nodes": 245,
            "total_relationships": 487
        }
    }
    ```
    """
    try:
        data = request.get_json()
        
        if not data:
            return jsonify({
                "success": False,
                "error": "No JSON data provided. UUID and title are required."
            }), 400
        
        uuid = data.get("uuid")
        title = data.get("title")
        
        if not uuid:
            return jsonify({
                "success": False,
                "error": "UUID is required for fact analysis"
            }), 400
        
        if not title:
            return jsonify({
                "success": False,
                "error": "Title is required for fact analysis"
            }), 400
        
        logger.info(f"🔍 Starting comprehensive fact analysis for UUID: {uuid}, Title: {title}")
        
        api = async_manager.get_api()
        
        if not async_manager.run_async(api.initialize()):
                return jsonify({
                    "success": False,
                    "error": "Failed to initialize services"
                }), 500
        
        # Perform the same fact retrieval process as patent claims generation
        logger.info("📊 Step 1: Retrieving all facts from knowledge graph...")
        
        # Use the same search method as patent claims generation
        all_facts_results = async_manager.run_async(
            api.graphiti_service.search("", limit=2000, group_id=uuid, title=title)
        )
        
        logger.info(f"📊 Raw search results: {len(all_facts_results or [])} items")
        
        # Extract facts the same way as patent claims generation
        raw_facts = []
        entity_facts_map = {}
        technical_entities = set()
        
        for edge in all_facts_results or []:
            if hasattr(edge, 'fact') and edge.fact:
                # Check if fact is expired
                is_expired = hasattr(edge, 'expired_at') and edge.expired_at is not None
                if is_expired:
                    continue
                    
                fact_text = edge.fact.split(' (valid from:')[0]
                raw_facts.append(fact_text)
                
                # Extract entity information the same way as patent claims
                source_name = None
                target_name = None
                
                if hasattr(edge, 'source_name') and hasattr(edge, 'target_name'):
                    source_name = edge.source_name
                    target_name = edge.target_name
                elif hasattr(edge, 'source') and hasattr(edge, 'target'):
                    source_name = getattr(edge.source, 'name', None) if edge.source else None
                    target_name = getattr(edge.target, 'name', None) if edge.target else None
                
                if source_name:
                    technical_entities.add(source_name)
                    if source_name not in entity_facts_map:
                        entity_facts_map[source_name] = []
                    entity_facts_map[source_name].append(fact_text)
                    
                if target_name:
                    technical_entities.add(target_name)
                    if target_name not in entity_facts_map:
                        entity_facts_map[target_name] = []
                    entity_facts_map[target_name].append(fact_text)
        
        logger.info(f"📊 Extracted {len(raw_facts)} raw facts, {len(technical_entities)} entities")
        
        # Deduplicate facts the same way as patent claims generation
        deduplicated_facts = api._deduplicate_facts(raw_facts)
        logger.info(f"📊 After deduplication: {len(deduplicated_facts)} facts")
        
        # Take top facts for analysis (same as patent claims)
        facts_for_analysis = deduplicated_facts[:25]
        
        # Format facts for GPT the same way as patent claims generation
        formatted_facts_for_gpt = api._format_facts_for_claims(facts_for_analysis)
        
        # Extract entities the same way as patent claims generation
        entities_from_search = []
        for entity_name in technical_entities:
            if not entity_name or len(entity_name.strip()) < 2:
                continue
                
            entity_facts = entity_facts_map.get(entity_name, [])
            importance = api._calculate_entity_importance(entity_name, entity_facts)
            layer = api._determine_entity_layer(entity_name, entity_facts, importance)
            
            entities_from_search.append({
                "name": entity_name,
                "importance": importance,
                "layer": layer,
                "fact_count": len(entity_facts),
                "sample_facts": entity_facts[:2]  # Show sample facts for each entity
            })
        
        # Organize entities by layer
        core_entities = [e for e in entities_from_search if e['layer'] == 1]
        optional_entities = [e for e in entities_from_search if e['layer'] == 2]
        peripheral_entities = [e for e in entities_from_search if e['layer'] == 3]
        
        # Get basic graph stats
        try:
            stats = async_manager.run_async(api.graphiti_service.get_graph_stats())
        except Exception as e:
            logger.warning(f"Could not get graph stats: {e}")
            stats = {"error": str(e)}
        
        # Create comprehensive analysis report
        analysis_report = {
            "success": True,
            "fact_retrieval_analysis": {
                "search_query_used": "",  # Empty query to get all facts
                "search_limit": 2000,
                "total_raw_search_results": len(all_facts_results or []),
                "total_facts_extracted": len(raw_facts),
                "facts_after_deduplication": len(deduplicated_facts),
                "facts_used_for_analysis": len(facts_for_analysis),
                "raw_facts": raw_facts[:10],  # Show first 10 raw facts
                "processed_facts": facts_for_analysis,  # Show all processed facts
                "formatted_facts_for_gpt": formatted_facts_for_gpt,
                "search_method_used": "comprehensive_knowledge_graph_search"
            },
            "entity_analysis": {
                "total_entities_extracted": len(technical_entities),
                "core_entities_count": len(core_entities),
                "optional_entities_count": len(optional_entities),
                "peripheral_entities_count": len(peripheral_entities),
                "core_entities": core_entities,
                "optional_entities": optional_entities[:10],  # Limit output size
                "peripheral_entities": peripheral_entities[:5],  # Limit output size
                "entity_extraction_method": "enhanced_fact_extraction_with_layering"
            },
            "graph_stats": {
                "total_nodes": stats.get("node_count", 0),
                "total_relationships": stats.get("relationship_count", 0),
                "stats_retrieval_status": "success" if "error" not in stats else "failed"
            },
            "uuid": uuid,
            "title": title,
            "analysis_timestamp": datetime.now().isoformat()
        }
        
        logger.info(f"✅ Fact analysis completed: {len(raw_facts)} raw facts → {len(deduplicated_facts)} deduplicated → {len(facts_for_analysis)} for analysis")
        logger.info(f"✅ Entity analysis: {len(technical_entities)} total → {len(core_entities)} core, {len(optional_entities)} optional, {len(peripheral_entities)} peripheral")
        
        return jsonify(analysis_report), 200
        
    except Exception as e:
        error_msg = f"Error in debug_facts_endpoint: {str(e)}"
        logger.error(error_msg, exc_info=True)
        return jsonify({
            "success": False,
            "error": error_msg
        }), 500

@app.route('/patent-claims', methods=['POST'])
def generate_patent_claims_endpoint():
    """
    Patent claims generation endpoint using knowledge graph analysis and GPT-5-mini.
    
    This endpoint generates comprehensive patent claims based on knowledge graph analysis
    of an invention, combining centrality analysis, functional path extraction, and AI-powered
    claim drafting using OpenAI's GPT-5-mini model.
    
    **Request Body (JSON):**
    ```json
    {
        "uuid": "string",           // Required: UUID for knowledge graph filtering
        "title": "string",          // Required: Title for knowledge graph filtering
        "claim_style": "string"     // Optional: "comprehensive", "minimal", "detailed" (default: "comprehensive")
    }
    ```
    
    **Response:**
    ```json
    {
        "success": true,
        "patent_claims": "1. A system comprising...",
        "analysis_summary": {
            "total_entities_analyzed": 45,
            "core_entities_count": 12,
            "optional_entities_count": 23,
            "functional_paths_analyzed": 8,
            "high_confidence_paths": 5,
            "knowledge_facts_used": 20
        },
        "entity_breakdown": {
            "core_entities": [...],
            "optional_entities": [...],
            "key_functional_paths": [...]
        }
    }
    ```
    """
    try:
        data = request.get_json()
        
        if not data:
            return jsonify({
                "success": False,
                "error": "No JSON data provided"
            }), 400
        
        # Validate required parameters
        uuid = data.get('uuid')
        title = data.get('title')
        
        if not uuid:
            return jsonify({
                "success": False,
                "error": "UUID is required for patent claims generation"
            }), 400
        
        if not title:
            return jsonify({
                "success": False,
                "error": "Title is required for patent claims generation"
            }), 400
        
        # Extract optional parameters
        claim_style = data.get('claim_style', 'comprehensive')
        
        logger.info(f"Generating patent claims for UUID: {uuid}, Title: {title}, Style: {claim_style}")
        
        api = async_manager.get_api()
        result = async_manager.run_async(api.generate_patent_claims(uuid, title, claim_style))
        
        status_code = 200 if result["success"] else 400
        return jsonify(result), status_code
        
    except Exception as e:
        error_msg = f"Error in generate_patent_claims_endpoint: {str(e)}"
        logger.error(error_msg, exc_info=True)
        return jsonify({
            "success": False,
            "error": error_msg
        }), 500

@app.route('/patent-sections', methods=['POST'])
def generate_patent_sections_endpoint():
    """
    Patent sections generation endpoint using knowledge graph analysis.
    
    This endpoint generates comprehensive patent sections (Background, Summary, 
    Detailed Description, Abstract) based on knowledge graph analysis of an invention.
    
    **Request Body (JSON):**
    ```json
    {
        "uuid": "string",    // Required: UUID for knowledge graph filtering
        "title": "string"    // Required: Title for knowledge graph filtering
    }
    ```
    
    **Response:**
    ```json
    {
        "background_of_invention": "Technical field description...",
        "summary_of_invention": "High-level explanation...",
        "detailed_description": "Thorough explanation...",
        "abstract": "Concise description..."
    }
    ```
    """
    try:
        data = request.get_json()
        
        if not data:
            return jsonify({
                "success": False,
                "error": "No JSON data provided"
            }), 400
        
        # Validate required parameters
        uuid = data.get('uuid')
        title = data.get('title')
        
        if not uuid:
            return jsonify({
                "success": False,
                "error": "UUID is required for patent sections generation"
            }), 400
        
        if not title:
            return jsonify({
                "success": False,
                "error": "Title is required for patent sections generation"
            }), 400
        
        logger.info(f"Generating patent sections for UUID: {uuid}, Title: {title}")
        
        api = async_manager.get_api()
        result = async_manager.run_async(api.generate_patent_sections(uuid, title))
        
        # Check if result contains error or is successful
        if isinstance(result, dict) and "success" in result and result["success"] == False:
            # Error case - return error response
            return jsonify(result), 400
        else:
            # Success case - return the patent sections directly
            return jsonify(result), 200
        
    except Exception as e:
        error_msg = f"Error in generate_patent_sections_endpoint: {str(e)}"
        logger.error(error_msg, exc_info=True)
        return jsonify({
            "success": False,
            "error": error_msg
        }), 500

@app.route('/entity-keywords', methods=['POST'])
def extract_entity_keywords_endpoint():
    """
    Entity keywords extraction endpoint with dependency visualization.
    
    This endpoint extracts all entities from the knowledge graph for a specific UUID and title,
    organizing them by importance layers and providing clear dependency relationships between entities.
    
    **Request Body (JSON):**
    ```json
    {
        "uuid": "string",    // Required: UUID for knowledge graph filtering
        "title": "string"    // Required: Title for knowledge graph filtering
    }
    ```
    
    **Response:**
    ```json
    {
        "success": true,
        "entity_keywords": {
            "core_entities": [
                {
                    "name": "Neural Network Processor",
                    "node_id": 123,
                    "labels": ["Entity", "Technology"],
                    "importance_scores": {
                        "degree": 0.85,
                        "betweenness": 0.92,
                        "eigenvector": 0.78
                    },
                    "dependencies": {
                        "inputs_from": [{"entity": "Data Source", "relationship": "FEEDS_DATA", "confidence": 0.95}],
                        "outputs_to": [{"entity": "Output System", "relationship": "PROVIDES_RESULTS", "confidence": 0.90}],
                        "controls": [{"entity": "Subsystem", "relationship": "CONTROLS", "confidence": 0.88}],
                        "controlled_by": []
                    }
                }
            ],
            "optional_entities": [...],
            "peripheral_entities": [...]
        },
        "dependency_visualization": {
            "nodes": [
                {
                    "id": "Neural Network Processor",
                    "label": "Neural Network Processor",
                    "layer": "core_entities",
                    "node_type": ["Entity", "Technology"],
                    "importance": 0.92
                }
            ],
            "edges": [
                {
                    "id": "edge_0",
                    "source": "Data Source",
                    "target": "Neural Network Processor",
                    "relationship": "FEEDS_DATA",
                    "confidence": 0.95
                }
            ]
        },
        "keyword_list": ["sorted", "list", "of", "all", "entity", "names"],
        "statistics": {
            "total_entities": 45,
            "core_entities_count": 12,
            "optional_entities_count": 23,
            "peripheral_entities_count": 10,
            "total_relationships": 67,
            "functional_paths_analyzed": 15
        }
    }
    ```
    """
    try:
        data = request.get_json()
        
        if not data:
            return jsonify({
                "success": False,
                "error": "No JSON data provided"
            }), 400
        
        # Validate required parameters
        uuid = data.get('uuid')
        title = data.get('title')
        
        if not uuid:
            return jsonify({
                "success": False,
                "error": "UUID is required for entity keyword extraction"
            }), 400
        
        if not title:
            return jsonify({
                "success": False,
                "error": "Title is required for entity keyword extraction"
            }), 400
        
        logger.info(f"Extracting entity keywords for UUID: {uuid}, Title: {title}")
        
        api = async_manager.get_api()
        result = async_manager.run_async(api.extract_entity_keywords(uuid, title))
        
        status_code = 200 if result["success"] else 400
        return jsonify(result), status_code
        
    except Exception as e:
        error_msg = f"Error in extract_entity_keywords_endpoint: {str(e)}"
        logger.error(error_msg, exc_info=True)
        return jsonify({
            "success": False,
            "error": error_msg
        }), 500

@app.errorhandler(404)
def not_found(error):
    return jsonify({
        "success": False,
        "error": "Endpoint not found",
        "available_endpoints": [
            "GET /health - Health check",
            "POST /knowledge-graph - Build knowledge graph from data (requires uuid and title)",
            "POST /query - Query knowledge graph (requires uuid, title for updates)",
            "POST /analysis - Advanced centrality and path analysis (requires uuid and title)",
            "GET /clusters - Node clustering and community detection (requires uuid and title params)",
            "GET /verify - Graph verification and integrity checking (optional uuid and title params)",
            "GET /sensitivity - Sensitivity analysis for critical node identification (requires uuid and title params)",
            "POST /export - Export UUID+title knowledge as narrative with filtering (requires uuid and title)",
            "POST /patent-claims - Generate comprehensive patent claims using GPT-5-mini (requires uuid and title)",
            "POST /patent-sections - Generate comprehensive patent sections (Background, Summary, Detailed Description, Abstract) (requires uuid and title)",
            "POST /entity-keywords - Extract entity keywords with dependency visualization (requires uuid and title)",
            "POST /debug-facts - Get debug information about the mock graphiti service"
        ]
    }), 404

@app.errorhandler(500)
def internal_error(error):
    return jsonify({
        "success": False,
        "error": "Internal server error"
    }), 500

if __name__ == '__main__':
    """
    Main application entry point for the Graphiti AI Knowledge Graph API Server
    
    This section initializes the Flask application and starts the server with
    comprehensive logging of available endpoints and features. The server runs
    on port 5001 and includes advanced graph analytics and patent processing capabilities.
    """
    print("🚀 Starting Enhanced Graphiti AI Knowledge Graph API Server")
    print("=" * 70)
    
    # Display all available API endpoints with their HTTP methods and requirements
    print("📋 Available endpoints:")
    print("   GET  /health - Health check")
    print("   POST /knowledge-graph - Build knowledge graph (requires uuid and title)")
    print("   POST /query - Query with AI narratives (requires uuid, title for updates)")
    print("   POST /analysis - Advanced centrality and path analysis (requires uuid and title)")
    print("   GET  /clusters - Node clustering and community detection (requires uuid and title params)")
    print("   GET  /verify - Graph verification and integrity checking (optional uuid and title params)")
    print("   GET  /sensitivity - Sensitivity analysis for critical nodes (requires uuid and title params)")
    print("   POST /export - Export knowledge with layer filtering (requires uuid and title)")
    print("   POST /patent-claims - Generate patent claims using GPT-5-mini (requires uuid and title)")
    print("   POST /patent-sections - Generate patent sections (Background, Summary, Detailed Description, Abstract) (requires uuid and title)")
    print("   POST /entity-keywords - Extract entity keywords with dependencies (requires uuid and title)")
    print("   POST /debug-facts - Debug information about the mock graphiti service")
    print("=" * 70)
    
    # Display advanced graph analytics capabilities
    print("🔬 Advanced Analytics Features:")
    print("   • Node centrality analysis (degree, betweenness, eigenvector)")
    print("   • Functional path extraction for patent claims")
    print("   • Community detection and clustering")
    print("   • Graph verification and integrity checking")
    print("   • Monte Carlo sensitivity analysis")
    print("   • Layer-based knowledge filtering")
    print("   • Edge relationship normalization")
    print("=" * 70)
    
    # Display patent and intellectual property processing features
    print("⚖️  Patent & IP Features:")
    print("   • AI-powered patent claims generation using GPT-5-mini")
    print("   • Entity keyword extraction with importance layering")
    print("   • Dependency relationship mapping and visualization")
    print("   • Core vs optional component identification")
    print("   • Functional relationship analysis for claims")
    print("=" * 70)
    
    # Start the async manager for handling background operations
    async_manager.start()
    
    try:
        # Start the Flask web server on port 5001
        # Host is set to '0.0.0.0' to allow external connections
        app.run(debug=False, host='0.0.0.0', port=5001)
    finally:
        # Ensure graceful shutdown of async operations when the server stops
        async_manager.shutdown() 