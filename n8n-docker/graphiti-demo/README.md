# Enhanced Graphiti Knowledge Graph Demo

A comprehensive demonstration of Graphiti's temporal knowledge graph capabilities with **enhanced supplemental information generation** for patent-ready knowledge bases.

## 🚀 Enhanced Features

This enhanced demo automatically generates **supplemental information** that goes beyond explicit input data:

- **🧠 Supplemental Information Generation**: Automatically expands knowledge graphs with implicit technical context
- **📋 Patent-Ready Content**: Generates manufacturing processes, material properties, standards, and alternatives
- **⚙️ Smart Entity Extraction**: Identifies materials, technologies, components, and processes for enhancement
- **🔍 Comprehensive Context**: Provides technical principles, industry standards, and regulatory information
- **📊 Alternative Implementations**: Explores variations and embodiments to broaden patent scope
- **🎯 5 Additional Episodes**: Materials, Technology Context, Standards, Alternatives, Prior Art Analysis

## Enhanced Entity Duplication Handling

**NEW:** The knowledge graph API now includes robust handling for entity duplication errors:

### Features Added:

1. **Graceful Constraint Violation Handling**: When entities already exist in the knowledge graph, the system now:

   - Detects constraint violations automatically
   - Retries with exponential backoff
   - Treats existing entities as success rather than failure
   - Continues processing instead of stopping

2. **Improved Entity Merging**: Enhanced duplicate entity cleanup that:

   - Preserves relationships when merging duplicates
   - Handles orphaned relationships
   - Prevents self-referential relationships
   - Cleans up malformed data

3. **Proactive Entity Checking**: Optional pre-processing that:

   - Checks for existing entities before creating episodes
   - Reduces likelihood of constraint violations
   - Provides better logging about entity reuse

4. **Enhanced Response Information**: API responses now include:
   - `episodes_reused_entities`: Count of episodes that reused existing entities
   - Detailed success messages explaining what happened
   - Distinction between errors and entity reuse

### Usage:

The enhanced handling is automatic and requires no changes to your API calls. When you submit the same or similar data multiple times:

- **Before**: Would fail with constraint violation errors
- **After**: Gracefully handles duplicates and continues processing

### Example Response:

```json
{
  "success": true,
  "episodes_processed": 5,
  "episodes_successful": 5,
  "episodes_reused_entities": 3,
  "message": "Successfully processed 5/5 episodes. 3 episodes reused existing entities. All episodes processed successfully.",
  "uuid": "your-uuid",
  "title": "Your Invention Title"
}
```

This means that 3 episodes found existing entities in the knowledge graph and reused them instead of creating duplicates, while all 5 episodes were processed successfully.

## Overview

This demo:

- Loads invention data from multiple formats (JSON, IDF)
- Creates enhanced knowledge graphs with supplemental information
- Provides semantic search capabilities using Graphiti's hybrid search
- Focuses on comprehensive patent-ready information retrieval

## Core Features

- **Enhanced Episode Processing**: 5 original + 5 supplemental episodes with rich technical context
- **Demo.json Input Format**: Accepts TRIZ-based invention data with dynamic semantic extraction
- **Enhanced Semantic Understanding**: Advanced intent classification and factuality analysis
- **Factual vs Speculative Filtering**: Automatically filters out uncertain or speculative content
- **Claim Extraction**: Semantically extracts concrete facts from complex statements
- **Temporal Knowledge Graphs**: Build knowledge graphs that track changes over time
- **Descriptive Relationships**: Creates meaningful entity connections (CREATED, SOLVES, ENABLES, etc.)
- **Hybrid Search**: Combines semantic similarity and full-text search using Graphiti
- **Entity-Focused Queries**: Uses Node Distance Reranking for entity-specific information
- **Interactive Interface**: Command-line interface for real-time graph exploration
- **Temporal Updates**: Handle corrections and invalidation of outdated facts

## Quick Start

### 1. Prerequisites

- Python 3.8+
- Neo4j Database (local or cloud)
- OpenAI API key

### 2. Installation

```bash
# Clone and setup
git clone <repository>
cd graphiti-demo

# Install dependencies
pip install -r requirements.txt
```

### 3. Configuration

Create `.env` file:

```env
NEO4J_URI=neo4j+s://your-neo4j-uri
NEO4J_USERNAME=neo4j
NEO4J_PASSWORD=your-password
OPENAI_API_KEY=your-openai-key
```

### 4. Prepare Data

Ensure `data/demo.json` exists with invention data in the expected format:

```json
{
  "title": "Your Invention Title",
  "inventor": "Inventor Name",
  "email": "inventor@email.com",
  "summary": "Brief description...",
  "problemSolved": "Problem description...",
  "innovation": "Key innovations...",
  "howItWorks": "Process description...",
  "mainComponents": "Main components...",
  "inventivePrinciples": {
    "name": "TRIZ Principle",
    "solution": "Solution description...",
    "justification": "Justification...",
    "totalScore": 100
  },
  "contradictions": {
    "parameterImproved": "Speed",
    "parameterWorsened": "Weight"
  }
}
```

### 5. Run Enhanced Demo

#### Option A: API Server (Recommended for Enhanced Features)

```bash
# Start the enhanced API server
python app.py

# In another terminal, test enhanced features
python test_enhanced_processor.py
python test_enhanced_api.py
```

#### Option B: Command Line Demo

```bash
python main.py
```

## Usage

### Enhanced API Mode

The enhanced demo will:

1. **Initialize** Graphiti service with Neo4j connection
2. **Load** invention data from API requests
3. **Process** data into **10 comprehensive episodes**:

   **Original Episodes (5):**

   - Invention Profile (inventor and creation relationships)
   - Technical System (component and process relationships)
   - Problem-Solution Analysis (cause-effect relationships)
   - IP Analysis (prior art and patent claims)
   - Market Analysis (applications and competition)

   **Enhanced Episodes (5):**

   - Materials & Manufacturing (processes, properties, standards)
   - Technology Context (principles, implementations, dependencies)
   - Standards & Regulations (compliance, safety, certification)
   - Alternative Implementations (variations, embodiments, substitutes)
   - Enhanced Prior Art Analysis (patent landscape, competitive intelligence)

4. **Build** enhanced knowledge graph with comprehensive technical context
5. **Provide** API endpoints for querying and export

### Example Queries

#### Basic Invention Queries

- "What did Jack Wang invent?"
- "How does methane pyrolysis work?"
- "What are the main components?"
- "What problem does this solve?"

#### Enhanced Technical Queries

- "What are the manufacturing processes for carbon fiber?"
- "What standards apply to piezoelectric materials?"
- "What are alternative materials to steel for this application?"
- "How do you handle safety requirements for this process?"
- "What are the patent landscape considerations?"
- "What regulatory approvals would be needed?"
- "What are the quality control procedures?"

### Factual Updates

The system can handle factual updates with semantic understanding:

**✅ Factual Statements (will be processed):**

- "Jack Wang is actually affiliated with University of Waterloo"
- "The catalyst operates at 900 degrees, not 800"
- "Jack Wang left Dasens Research in 2024"
- "The invention was patented in March 2024"

**❌ Speculative Statements (will be filtered out):**

- "I think Jack Wang is going back to Dasens Research"
- "Maybe the catalyst could work at higher temperatures"
- "Jack Wang might have invented other things too"
- "What if the invention used a different catalyst?"

The system automatically:

- Analyzes factuality and confidence levels
- Extracts concrete claims from complex statements
- Filters out uncertain or speculative content
- Provides helpful feedback for speculative inputs

## Key Components

### Files

- `main.py` - Main demo script
- `models.py` - Data models for demo.json format
- `graphiti_service.py` - Graphiti integration layer
- `episode_processor.py` - Converts data to episodes with descriptive relationships
- `config.py` - Configuration management

### Relationship Types

The demo creates descriptive relationships such as:

- **Creation**: CREATED, INVENTED, DEVELOPED
- **Functionality**: ENABLES, IMPLEMENTS, PROCESSES, CONVERTS
- **Problem-Solution**: SOLVES, ADDRESSES, PREVENTS, IMPROVES
- **Components**: CONTAINS, HOUSES, UTILIZES, INTEGRATES
- **Benefits**: PROVIDES, DELIVERS, SUPPORTS, MAXIMIZES

## Architecture

```
demo.json → InventionData → EpisodeProcessor → GraphitiEpisodes → Neo4j
                                                                    ↓
User Query → GraphitiService → Hybrid Search → Knowledge Graph → Results
```

## Graphiti Integration

This demo follows Graphiti documentation patterns:

- Uses `graphiti.add_episode()` for data ingestion
- Leverages `graphiti.search()` for hybrid semantic search
- Supports episodic processing with temporal awareness
- Creates structured knowledge graphs with entity relationships

## License

This demo is provided as-is for demonstration purposes.
