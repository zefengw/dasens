# Patentability Checker Backend

A production-grade backend service for patent claim-to-claim similarity analysis using FAISS vector search and transformer embeddings. Built with Flask, supports 100% open-source deployment.

## Features

- **Semantic Search**: Fast vector-based patent search using FAISS
- **Claim-to-Claim Matching**: Advanced similarity analysis between patent claims
- **Scalable Architecture**: Shard-based indexing for large patent datasets
- **Efficient Storage**: OPQ+IVF-PQ compression with memory mapping
- **REST API**: Complete JSON API with OpenAPI compatibility
- **Production Ready**: Docker support, monitoring, and robust error handling

## Quick Start

### Prerequisites

- Python 3.11+
- 8-16 GB RAM recommended
- 50-150 GB disk space for indexes

### Installation

```bash
# Clone and setup
git clone <repository>
cd patentability-backend

# Quick setup with Makefile
make quickstart

# Or manual setup
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp env.example .env
```

### Configuration

Edit `.env` file:

```bash
# API Configuration
API_KEY=your-secret-api-key-here
HOST=0.0.0.0
PORT=8080

# Embedding Model
EMBED_MODEL_NAME=sentence-transformers/all-MiniLM-L6-v2

# Storage Paths
INDEX_ROOT=./data/faiss
DOCSTORE_PATH=./data/docstore/patents.sqlite
EMBEDDING_CACHE_PATH=./data/cache/embeddings.lmdb
```

### Development Server

```bash
# Start the server
make dev
# or
source .venv/bin/activate
export FLASK_APP=app.server:create_app
flask run --host 0.0.0.0 --port 8080
```

## Usage

### 1. Data Ingestion

Ingest patent data from TSV files:

```bash
# Dry run to test
make ingest FILE=data/consolidated_patents_20250724_152720.tsv DRY_RUN=true MAX_ROWS=100

# Full ingestion
make ingest FILE=data/consolidated_patents_20250724_152720.tsv

# Target specific shard
make ingest FILE=data/patents.tsv SHARD=US_2024_ALL
```

### 2. Train Indexes

Train FAISS indexes on ingested data:

```bash
# Train all shards
make train

# Train specific shard
python scripts/train_shards.py --shard US_2024_ALL --sample 200000
```

### 3. Query API

#### Health Check

```bash
curl http://localhost:8080/health
```

#### Semantic Query

```bash
curl -X POST -H "X-API-Key: your-api-key" -H "Content-Type: application/json" \
  -d '{
    "query_text": "A method for detecting memory leaks in software",
    "k": 20,
    "filters": {"jurisdiction": ["US"]},
    "return_metadata": true
  }' \
  http://localhost:8080/query
```

#### Claim-to-Claim Matching

```bash
curl -X POST -H "X-API-Key: your-api-key" -H "Content-Type: application/json" \
  -d '{
    "user_claim": "A system for processing natural language queries...",
    "candidate_ids": ["US2024123456A1", "US2024789012A1"],
    "limit_per_patent": 5,
    "rerank": true,
    "top_n": 20
  }' \
  http://localhost:8080/claim_match
```

### 4. Demo

Run interactive demo:

```bash
make demo CLAIM="A method for detecting network intrusions using machine learning"
```

## API Reference

### Endpoints

| Endpoint        | Method | Description                       |
| --------------- | ------ | --------------------------------- |
| `/health`       | GET    | Service health (no auth required) |
| `/train`        | POST   | Train FAISS shard                 |
| `/upsert_batch` | POST   | Batch upload documents            |
| `/query`        | POST   | Semantic search                   |
| `/claim_match`  | POST   | Claim-to-claim similarity         |
| `/doc/get`      | POST   | Fetch documents by ID             |
| `/export_index` | GET    | Export shard archive              |
| `/import_index` | POST   | Import shard archive              |
| `/stats`        | GET    | Service statistics                |

### Authentication

All endpoints (except `/health`) require API key:

```bash
X-API-Key: your-api-key-here
```

### Request/Response Examples

#### Semantic Query

**Request:**

```json
{
  "query_text": "machine learning for patent analysis",
  "k": 10,
  "filters": {
    "jurisdiction": ["US"],
    "date_after": "2020-01-01"
  },
  "return_metadata": true
}
```

**Response:**

```json
{
  "results": [
    {
      "id": "US2024123456A1:abstract",
      "patent_id": "US2024123456A1",
      "text_type": "abstract",
      "similarity_score": 0.87,
      "patent_date": "2024-03-15"
    }
  ],
  "total_found": 10,
  "processing_time": 0.045,
  "shards_searched": ["US_2024_ALL"]
}
```

#### Claim Matching

**Request:**

```json
{
  "user_claim": "A method comprising: analyzing text data using neural networks...",
  "candidate_ids": ["US2024123456A1"],
  "limit_per_patent": 5,
  "rerank": true,
  "top_n": 10
}
```

**Response:**

```json
{
  "matches": [
    {
      "patent_id": "US2024123456A1",
      "claim_id": "US2024123456A1:ind-01",
      "similarity_score": 0.82,
      "rerank_score": 0.91,
      "claim_type": "independent_claim"
    }
  ],
  "total_claims_compared": 15,
  "processing_time": 0.234,
  "rerank_applied": true
}
```

## Docker Deployment

### Build and Run

```bash
# Build image
make docker-build

# Run with Docker Compose
make docker-run

# View logs
make docker-logs

# Stop services
make docker-stop
```

### Production Deployment

```bash
# Set production API key
export API_KEY=your-production-api-key

# Deploy
docker-compose up -d

# Monitor
docker-compose logs -f patentability-backend
```

## Architecture

### Components

- **Flask API**: REST endpoints with Pydantic validation
- **FAISS Indexes**: Vector storage with OPQ+IVF-PQ compression
- **SQLite Docstore**: Full document storage and metadata
- **LMDB Cache**: Embedding cache for performance
- **Sentence Transformers**: CPU-optimized embedding models

### Sharding Strategy

Documents are automatically sharded by:

- **Jurisdiction**: US, EP, JP, CN, etc.
- **Year**: Patent publication year
- **CPC Section**: Optional subdivision (A-H, Y)

Example shard IDs: `US_2024_ALL`, `EP_2023_A`, `CN_2024_G`

### Vector Pipeline

1. **Document Ingestion**: TSV → SQLite docstore
2. **Embedding**: Selected fields → 384d vectors
3. **Indexing**: Vectors → FAISS IVF-PQ index
4. **Search**: Query vector → Candidate documents
5. **Matching**: Claim-to-claim similarity analysis

## IVF-PQ Build & Deploy

This section covers building and deploying high-performance IVF-PQ FAISS indexes for production use.

### Local Build Pipeline

```bash
# 1) venv + deps
make venv

# 2) build embeddings (skip if you already have vectors.npy/ids.npy)
make embed

# 3) build IVF-PQ index
make build-index

# 4) sanity probe (optional)
python - <<'PY'
import faiss
i=faiss.read_index('US_2024_ALL.faiss')
base=getattr(i,'index',i)
print(type(i).__name__)
try:
    print('nlist=', base.nlist)
    print('pq.M=', base.pq.M, 'pq.nbits=', base.pq.nbits)
except Exception as e:
    print('note:', e)
PY

# 5) ship artifacts to VPS bind mount
export VPS_USER=<user>; export VPS_HOST=<host>
make ship
```

### VPS Deployment

```bash
# 6) confirm artifacts are present in the mounted dir
ls -lh /mnt/faiss_encrypted
# expect: US_2024_ALL.faiss  US_2024_ALL.json

# 7) ensure SQLite dir/file are writeable (avoids WAL readonly)
sudo chown -R 0:0 /mnt/docstore_encrypted
sudo chmod 775 /mnt/docstore_encrypted
sudo chmod 664 /mnt/docstore_encrypted/patents.sqlite

# 8) restart FAISS
docker compose restart faiss

# 9) check logs for shard load (no KeyErrors)
docker logs --tail=150 faiss-api

# 10) health check (internal container)
docker exec -i faiss-api python - <<'PY'
import urllib.request; print(urllib.request.urlopen("http://localhost:8080/health", timeout=5).read().decode())
PY
```

### Troubleshooting

**Problem: 400 {"error":"No shards available for query"}**

- Cause: Shard JSON doesn't match the FAISS file; loader skipped shard; or SHARDS doesn't include your shard
- Fix: Ensure both US_2024_ALL.faiss and US_2024_ALL.json exist in container; regenerate JSON to match IVF-PQ parameters; set SHARDS=US_2024_ALL

**Problem: attempt to write a readonly database (500 on query)**

- Cause: SQLite needs write access for WAL/SHM files
- Fix: `sudo chmod 775 /mnt/docstore_encrypted && sudo chmod 664 /mnt/docstore_encrypted/patents.sqlite`

**Problem: TLS or connection resets**

- Cause: Hitting https://<container>:8080 (port 8080 is HTTP)
- Fix: Use http://localhost:8080 (internal) or https://faiss.${SUBDOMAIN}.${DOMAIN_NAME} (external via Traefik)

**Problem: Low recall with IVF-PQ**

- Fix: Increase nprobe (64 → 128 → 256); ensure training used diverse ≥100k sample; tune nlist

**Important:** The shard JSON must exactly match the actual FAISS index parameters.

## Performance

### Benchmarks

- **Query Latency**: <50ms for 1M+ vectors
- **Indexing Speed**: ~1000 documents/second
- **Memory Usage**: ~16 bytes per vector (compressed)
- **Disk Storage**: ~20GB for 1M patents

### Tuning

Edit FAISS parameters in shard configs:

```json
{
  "faiss_params": {
    "m": 16, // PQ subvectors
    "bits": 8, // Bits per subvector
    "use_opq": true, // Optimized quantization
    "sample_size": 200000
  }
}
```

## Maintenance

### Backup

```bash
# Create backup
make backup

# Export indexes
make export
```

### Rebuild Indexes

```bash
# Rebuild from docstore
make rebuild

# Rebuild specific shard
python scripts/rebuild_index.py --shard US_2024_ALL --force
```

### Monitoring

```bash
# Service stats
make stats

# Health check
make health

# Detailed stats
curl -H "X-API-Key: your-key" http://localhost:8080/stats/detailed
```

## Development

### Project Structure

```
patentability-backend/
├── app/
│   ├── routes/         # API endpoints
│   ├── services/       # Core business logic
│   ├── schemas/        # Pydantic models
│   ├── config.py       # Configuration
│   └── server.py       # Flask app
├── scripts/            # Utility scripts
├── tests/              # Test suite
├── data/               # Data files
├── shards/             # Shard configurations
└── docker-compose.yml  # Docker setup
```

### Running Tests

```bash
make test
```

### Linting

```bash
make lint
```

### Adding New Features

1. Add Pydantic models in `app/schemas/`
2. Implement business logic in `app/services/`
3. Create API routes in `app/routes/`
4. Add tests in `tests/`
5. Update documentation

## Troubleshooting

### Common Issues

**API returns 401 Unauthorized**

- Check API key in `.env` file
- Ensure `X-API-Key` header is set

**No shards available for query**

- Run data ingestion: `make ingest FILE=your_data.tsv`
- Train indexes: `make train`

**Out of memory during training**

- Reduce `sample_size` in shard config
- Use smaller embedding model
- Increase system RAM

**Slow query performance**

- Check FAISS `nprobe` parameter
- Verify memory mapping is enabled
- Monitor cache hit rates

### Logs

```bash
# View application logs
tail -f app.log

# Docker logs
docker-compose logs -f

# Enable debug logging
export LOG_LEVEL=DEBUG
```

## Contributing

1. Fork the repository
2. Create feature branch (`git checkout -b feature/amazing-feature`)
3. Commit changes (`git commit -m 'Add amazing feature'`)
4. Push to branch (`git push origin feature/amazing-feature`)
5. Open Pull Request

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Support

- Documentation: See `/docs` directory
- Issues: GitHub Issues
- Discussions: GitHub Discussions

---

Built with ❤️ for the patent research community.
