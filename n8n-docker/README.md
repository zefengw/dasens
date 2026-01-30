# IDF Knowledge Graph API

A FastAPI application that processes Invention Disclosure Form (IDF) submissions and builds dynamic knowledge graphs using [Graphiti](https://help.getzep.com/graphiti/) and Neo4j.

## Features

- **IDF Processing**: Automatically extracts and structures information from IDF form submissions
- **Knowledge Graph Creation**: Builds temporal knowledge graphs using Graphiti
- **Hybrid Search**: Combines semantic similarity and BM25 retrieval with optional node distance reranking
- **RESTful API**: FastAPI-based endpoints for form submission, querying, and updates
- **n8n Integration**: Webhook endpoints for workflow automation
- **Docker Support**: Complete containerized deployment with Neo4j

## Architecture

```
IDF Form → IDF Processor → Graphiti Episodes → Neo4j Knowledge Graph → Search & Query API
```

The system processes IDF submissions into structured episodes that Graphiti uses to extract entities, relationships, and build a temporal knowledge graph stored in Neo4j.

## Quick Start

### Prerequisites

- Python 3.10 or higher
- Neo4j 5.21 or higher (or use Docker Compose)
- OpenAI API key

### Setup

1. **Clone and Setup Environment**

   ```bash
   git clone <your-repo>
   cd n8n-docker
   pip install -r requirements.txt
   ```

2. **Configure Environment Variables**

   ```bash
   cp env.example .env
   # Edit .env with your configuration
   ```

   Required environment variables:

   ```env
   OPENAI_API_KEY=your_openai_api_key
   NEO4J_URI=bolt://localhost:7687
   NEO4J_USERNAME=neo4j
   NEO4J_PASSWORD=your_password
   ```

3. **Run with Docker Compose (Recommended)**

   ```bash
   docker-compose -f docker-compose.graphiti.yml up -d
   ```

   This starts:

   - Neo4j database (ports 7474, 7687)
   - Graphiti API (port 8000)
   - n8n workflow automation (port 5678)

4. **Or Run Locally**
   ```bash
   # Start Neo4j separately
   python run.py
   ```

## API Endpoints

### Health Check

```http
GET /
```

### Submit IDF Form

```http
POST /idf/submit
Content-Type: application/json

[
  {
    "fields": {
      "Full Name": "Simon Park",
      "Organization": "Dasens",
      "Role": "R&D Manager",
      "Invention Title": "Catalyst-Assisted Methane Pyrolysis...",
      "Invention Summary": "A solid-state reactor system...",
      // ... other IDF fields
    }
  }
]
```

### Query Knowledge Graph

```http
POST /query
Content-Type: application/json

{
  "query": "What inventions are related to hydrogen production?",
  "focal_node_uuid": "optional-node-uuid",
  "limit": 10
}
```

### Update Knowledge Graph

```http
POST /update
Content-Type: application/json

{
  "query": "The invention has been successfully patented on 2024-01-15"
}
```

### Get Entities and Relationships

```http
GET /entities
GET /relationships
```

### n8n Webhook Integration

```http
POST /webhook-test/Graphiti
Content-Type: application/json

{
  "body": {
    "operation": "executeQuery",
    "query": "Find all inventions by Simon Park"
  }
}
```

## IDF Form Structure

The system processes comprehensive IDF forms with fields including:

- **Inventor Information**: Name, organization, role, contact details
- **Invention Details**: Title, summary, problem solved, key innovations
- **Technical Information**: Components, how it works, uniqueness
- **IP Information**: Patent status, disclosure details, IP goals
- **Market Information**: Use cases, commercialization interest

See `app/models.py` for the complete field structure.

## Knowledge Graph Structure

The IDF processor creates five types of episodes for each submission:

1. **Inventor Profile**: Personal and organizational information
2. **Invention Details**: Core invention information and classification
3. **Technical Details**: Innovations, components, and methodology
4. **IP Information**: Patent status and intellectual property details
5. **Market Applications**: Use cases and commercialization potential

Each episode contains structured information that Graphiti processes to extract entities (people, organizations, inventions, technologies) and relationships (works_at, invented, uses, competes_with, etc.).

## Search Capabilities

### Hybrid Search

Combines semantic similarity and BM25 full-text search:

```python
results = await graphiti.search("renewable energy inventions")
```

### Node Distance Reranking

Prioritizes results based on proximity to a focal node:

```python
results = await graphiti.search("patent status", focal_node_uuid="inventor-uuid")
```

## Deployment on Hostinger VPS

1. **Prepare VPS**

   ```bash
   # Install Docker and Docker Compose
   sudo apt update
   sudo apt install docker.io docker-compose

   # Clone your repository
   git clone <your-repo>
   cd n8n-docker
   ```

2. **Configure Environment**

   ```bash
   cp env.example .env
   # Edit .env with production values
   ```

3. **Deploy**

   ```bash
   docker-compose -f docker-compose.graphiti.yml up -d
   ```

4. **Configure Reverse Proxy (optional)**
   Set up Nginx or similar to handle HTTPS and domain routing.

## Example Usage

### Processing an IDF Submission

```python
import requests

idf_data = [{
    "fields": {
        "Full Name": "Simon Park",
        "Organization": "Dasens",
        "Invention Title": "Catalyst-Assisted Methane Pyrolysis",
        "Invention Summary": "A solid-state reactor system...",
        # ... other fields
    }
}]

response = requests.post(
    "http://localhost:8000/idf/submit",
    json=idf_data
)
print(response.json())
```

### Querying the Knowledge Graph

```python
query_data = {
    "query": "What are the key innovations in methane pyrolysis?",
    "limit": 5
}

response = requests.post(
    "http://localhost:8000/query",
    json=query_data
)
print(response.json()["results"])
```

## Development

### Project Structure

```
├── app/
│   ├── main.py              # FastAPI application
│   ├── config.py            # Configuration management
│   ├── models.py            # Pydantic models
│   └── services/
│       ├── graphiti_service.py   # Graphiti integration
│       └── idf_processor.py      # IDF form processing
├── requirements.txt         # Python dependencies
├── run.py                  # Application entry point
├── Dockerfile.graphiti     # Docker configuration
├── docker-compose.graphiti.yml  # Full stack deployment
└── README.md
```

### Adding New Features

1. **Extend IDF Fields**: Update `IDFFields` model in `models.py`
2. **Custom Episode Types**: Modify `IDFProcessor` to create specialized episodes
3. **New Search Methods**: Extend `GraphitiService` with additional query capabilities

## Troubleshooting

### Common Issues

1. **Neo4j Connection Failed**

   - Verify Neo4j is running and accessible
   - Check connection credentials in `.env`

2. **OpenAI API Errors**

   - Verify API key is set correctly
   - Check API usage limits

3. **Import Errors**
   - Ensure all dependencies are installed: `pip install -r requirements.txt`
   - Verify Python version (3.10+ required)

### Logs

- Application logs: Docker logs or console output
- Neo4j logs: Available in Neo4j browser (http://localhost:7474)

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make changes with tests
4. Submit a pull request

## License

This project is licensed under the MIT License.

## Support

For issues and questions:

- Check the [Graphiti Documentation](https://help.getzep.com/graphiti/)
- Open an issue in this repository
- Review FastAPI documentation for API-related questions
