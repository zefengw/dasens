# Makefile for Patentability Checker Backend

PY := python
VENV := .venv
ACT := source $(VENV)/bin/activate

.PHONY: help install dev run build test lint clean docker-build docker-run docker-stop ingest train demo venv embed build-index ship restart-faiss health-local probe-in-container

# Default target
help:
	@echo "Patentability Checker Backend - Available commands:"
	@echo ""
	@echo "Development:"
	@echo "  install       Install dependencies in virtual environment"
	@echo "  dev           Run development server"
	@echo "  run           Run production server with gunicorn"
	@echo "  test          Run test suite"
	@echo "  lint          Run linting checks"
	@echo "  clean         Clean temporary files"
	@echo ""
	@echo "Docker:"
	@echo "  docker-build  Build Docker image"
	@echo "  docker-run    Run with Docker Compose"
	@echo "  docker-stop   Stop Docker services"
	@echo "  docker-logs   View Docker logs"
	@echo ""
	@echo "Data Pipeline:"
	@echo "  ingest        Ingest sample data (requires TSV file)"
	@echo "  train         Train FAISS indexes"
	@echo "  demo          Run claim matching demo"
	@echo "  health        Check API health"
	@echo ""
	@echo "IVF-PQ Build Pipeline:"
	@echo "  venv          Create virtual environment and install dependencies"
	@echo "  embed         Build embeddings from TSV file"
	@echo "  build-index   Build IVF-PQ FAISS index"
	@echo "  ship          rsync FAISS artifacts to VPS (set VPS_USER and VPS_HOST)"
	@echo "  restart-faiss Restart FAISS service"
	@echo "  health-local  Check local health endpoint"
	@echo "  probe-in-container Probe FAISS index inside container"
	@echo ""
	@echo "Maintenance:"
	@echo "  rebuild       Rebuild indexes from docstore"
	@echo "  export        Export all indexes"
	@echo "  backup        Create backup of data"
	@echo "  stats         Show service statistics"

# Development setup
install:
	python -m venv .venv
	.venv/bin/pip install --upgrade pip
	.venv/bin/pip install -r requirements.txt
	mkdir -p ./data/faiss ./data/docstore ./data/cache
	cp env.example .env
	@echo "Setup complete. Activate with: source .venv/bin/activate"

# Development server
dev:
	@echo "Starting development server..."
	export FLASK_APP=app.server:create_app && \
	export FLASK_ENV=development && \
	.venv/bin/flask run --host 0.0.0.0 --port 8080

# Production server
run:
	@echo "Starting production server..."
	.venv/bin/gunicorn -w 4 -b 0.0.0.0:8080 --timeout 120 "app.server:create_app()"

# Testing
test:
	@echo "Running tests..."
	.venv/bin/python -m pytest tests/ -v

lint:
	@echo "Running linting checks..."
	.venv/bin/python -m flake8 app/ scripts/
	.venv/bin/python -m mypy app/ --ignore-missing-imports

# Docker commands
docker-build:
	@echo "Building Docker image..."
	docker build -t patentability-backend .

docker-run:
	@echo "Starting services with Docker Compose..."
	docker-compose up -d

docker-stop:
	@echo "Stopping Docker services..."
	docker-compose down

docker-logs:
	@echo "Viewing Docker logs..."
	docker-compose logs -f

# Data pipeline commands
ingest:
	@if [ -z "$(FILE)" ]; then \
		echo "Usage: make ingest FILE=path/to/patents.tsv"; \
		echo "Available options:"; \
		echo "  DRY_RUN=true  - Process but don't upload"; \
		echo "  MAX_ROWS=1000 - Limit rows for testing"; \
		echo "  SHARD=US_2024_ALL - Target specific shard"; \
		exit 1; \
	fi
	@echo "Ingesting patent data from $(FILE)..."
	.venv/bin/python scripts/ingest_tsv.py \
		--file $(FILE) \
		$(if $(DRY_RUN),--dry-run) \
		$(if $(MAX_ROWS),--max-rows $(MAX_ROWS)) \
		$(if $(SHARD),--shard $(SHARD))

train:
	@echo "Training FAISS indexes..."
	.venv/bin/python scripts/train_shards.py --all

demo:
	@if [ -z "$(CLAIM)" ]; then \
		echo "Usage: make demo CLAIM=\"Your patent claim text here\""; \
		echo "Example: make demo CLAIM=\"A method for detecting memory leaks...\""; \
		exit 1; \
	fi
	@echo "Running claim matching demo..."
	.venv/bin/python scripts/demo_claim_match.py --claim "$(CLAIM)"

health:
	@echo "Checking API health..."
	curl -s http://localhost:8080/health | python -m json.tool

# Maintenance commands
rebuild:
	@echo "Rebuilding indexes from docstore..."
	.venv/bin/python scripts/rebuild_index.py --all

export:
	@echo "Exporting all indexes..."
	mkdir -p exports
	.venv/bin/python scripts/export_indexes.py --all --output-dir exports

backup:
	@echo "Creating backup..."
	mkdir -p backups
	tar -czf backups/backup_$(shell date +%Y%m%d_%H%M%S).tar.gz \
		data/ shards/ .env

stats:
	@echo "Service statistics:"
	curl -s -H "X-API-Key: change-me" http://localhost:8080/stats | python -m json.tool

# Cleanup
clean:
	@echo "Cleaning temporary files..."
	find . -type f -name "*.pyc" -delete
	find . -type d -name "__pycache__" -delete
	find . -type f -name "*.log" -delete
	rm -rf .pytest_cache/
	rm -rf .mypy_cache/

# Setup for production VPS
vps-setup:
	@echo "Setting up for VPS deployment..."
	sudo apt-get update
	sudo apt-get install -y python3.11 python3.11-venv python3-pip docker.io docker-compose
	sudo usermod -aG docker $$USER
	make install
	@echo "VPS setup complete. Log out and back in for Docker permissions."

# Quick start for new users
quickstart:
	@echo "Quick start setup..."
	make install
	@echo ""
	@echo "Next steps:"
	@echo "1. Activate virtual environment: source .venv/bin/activate"
	@echo "2. Edit .env file with your settings"
	@echo "3. Start development server: make dev"
	@echo "4. In another terminal, ingest data: make ingest FILE=data/your_patents.tsv"
	@echo "5. Train indexes: make train"
	@echo "6. Run demo: make demo CLAIM=\"Your claim text\""

# IVF-PQ Build Pipeline targets
venv:
	python3 -m venv $(VENV)
	$(ACT) && pip install -U pip && pip install -r requirements.txt

embed: venv
	$(ACT) && $(PY) scripts/make_embeddings.py

build-index: venv
	$(ACT) && $(PY) scripts/build_ivfpq.py

ship:  ## rsync FAISS artifacts to VPS bind mount (set VPS_USER and VPS_HOST)
	rsync -avz US_2024_ALL.faiss US_2024_ALL.json $(VPS_USER)@$(VPS_HOST):/mnt/faiss_encrypted/

restart-faiss:
	docker compose restart faiss

health-local:
	curl -s http://localhost:8080/health || true

probe-in-container:
	docker exec -i faiss-api python - <<'PY'\nimport faiss\np='/srv/faiss/US_2024_ALL.faiss'\ni=faiss.read_index(p)\nbase=getattr(i,'index',i)\nprint(type(i).__name__)\nprint('nlist=',getattr(base,'niss',None))\ntry:\n    print('pq.M=',base.pq.M,'pq.nbits=',base.pq.nbits)\nexcept Exception:\n    pass\nPY

# Optimized ingestion and index rebuilding
ingest-optimized: venv
	@echo "Running optimized TSV ingestion..."
	$(ACT) && $(PY) scripts/ingest_optimized.py --file data/consolidated_patents_20250724_152720.tsv --dry-run
	@echo "Optimized ingestion completed!"

rebuild-aligned: venv
	@echo "Rebuilding aligned FAISS index..."
	$(ACT) && $(PY) scripts/rebuild_aligned_index.py --shard US_2024_ALL --force
	@echo "Index rebuilt with proper alignment!"

# Cleanup and optimization
cleanup-docstore: venv
	@echo "Cleaning up large text fields in docstore..."
	$(ACT) && $(PY) scripts/cleanup_docstore.py --dry-run
	@echo "Cleanup preview completed! Use --force to actually clean up"

cleanup-docstore-force: venv
	@echo "⚠️  FORCE CLEANUP - This will delete large text fields!"
	$(ACT) && $(PY) scripts/cleanup_docstore.py --force --optimize --verify
	@echo "Force cleanup completed!"

# Migration targets
migrate-schema: venv
	@echo "Migrating to optimized schema..."
	$(ACT) && $(PY) scripts/migrate_to_optimized.py --dry-run
	@echo "Schema migration preview completed! Use --force to actually migrate"

migrate-schema-force: venv
	@echo "⚠️  FORCE MIGRATION - This will migrate the schema!"
	$(ACT) && $(PY) scripts/migrate_to_optimized.py --force --cleanup
	@echo "Schema migration completed!"
