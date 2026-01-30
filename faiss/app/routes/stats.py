"""Statistics endpoint."""

import logging
import psutil
import time
from collections import defaultdict, deque
from flask import Blueprint, jsonify

from app.config import require_api_key
from app.schemas.models import StatsResponse
from app.schemas.errors import ErrorResponse
from app.services.embeddings import get_embedder
from app.services.faiss_index import get_faiss_manager
from app.services.shard_router import get_shard_router
from app.services.docstore import DocStore
from app.services.rankers import get_claim_ranker


logger = logging.getLogger(__name__)
bp = Blueprint('stats', __name__)


# Global statistics tracking
class StatsCollector:
    """Collect and track API statistics."""
    
    def __init__(self):
        self.request_times = deque(maxlen=1000)  # Keep last 1000 request times
        self.request_counts = defaultdict(int)
        self.error_counts = defaultdict(int)
        self.start_time = time.time()
    
    def record_request(self, endpoint: str, duration: float, status_code: int):
        """Record a request for statistics."""
        self.request_times.append(duration)
        self.request_counts[endpoint] += 1
        
        if status_code >= 400:
            self.error_counts[endpoint] += 1
    
    def get_qps(self) -> float:
        """Calculate queries per second over recent requests."""
        if not self.request_times:
            return 0.0
        
        # Calculate QPS based on total requests in the tracking window
        window_size = len(self.request_times)
        time_window = max(60, window_size)  # At least 60 seconds
        
        total_requests = sum(self.request_counts.values())
        elapsed_time = time.time() - self.start_time
        
        return total_requests / max(elapsed_time, 1.0) if elapsed_time > 0 else 0.0
    
    def get_p95_latency(self) -> float:
        """Calculate 95th percentile latency in milliseconds."""
        if not self.request_times:
            return 0.0
        
        sorted_times = sorted(self.request_times)
        p95_index = int(len(sorted_times) * 0.95)
        
        return sorted_times[p95_index] * 1000  # Convert to milliseconds
    
    def get_total_queries(self) -> int:
        """Get total number of queries."""
        return sum(self.request_counts.values())


# Global stats collector
stats_collector = StatsCollector()


@bp.route('/stats', methods=['GET'])
@require_api_key
def get_stats():
    """Get service statistics."""
    
    try:
        # Get services
        embedder = get_embedder()
        faiss_manager = get_faiss_manager()
        shard_router = get_shard_router()
        docstore = DocStore()
        
        # Calculate memory usage
        try:
            process = psutil.Process()
            memory_info = process.memory_info()
            memory_usage_mb = memory_info.rss / (1024 * 1024)
        except:
            memory_usage_mb = 0.0
        
        # Get embedding stats
        embedding_stats = embedder.get_stats()
        cache_hit_rate = embedding_stats.get('cache_hit_rate', 0.0)
        
        # Get shard sizes
        shard_stats = faiss_manager.get_shard_stats()
        shard_sizes = {}
        for shard_id, stats in shard_stats.items():
            shard_sizes[shard_id] = stats.get('total_vectors', 0)
        
        # Create response
        response = StatsResponse(
            qps=stats_collector.get_qps(),
            p95_latency_ms=stats_collector.get_p95_latency(),
            total_queries=stats_collector.get_total_queries(),
            shard_sizes=shard_sizes,
            cache_hit_rate=cache_hit_rate,
            memory_usage_mb=memory_usage_mb
        )
        
        return jsonify(response.model_dump())
    
    except Exception as e:
        logger.error(f"Stats collection failed: {e}", exc_info=True)
        return jsonify(ErrorResponse(
            error="Stats collection failed",
            details=[{"message": str(e)}]
        ).model_dump()), 500


@bp.route('/stats/detailed', methods=['GET'])
@require_api_key
def get_detailed_stats():
    """Get detailed service statistics."""
    
    try:
        # Get services
        embedder = get_embedder()
        faiss_manager = get_faiss_manager()
        shard_router = get_shard_router()
        docstore = DocStore()
        claim_ranker = get_claim_ranker()
        
        # Collect detailed statistics
        embedding_stats = embedder.get_stats()
        detailed_stats = {
            'system': {
                'memory_usage_mb': 0.0,
                'cpu_percent': 0.0,
                'disk_usage': {}
            },
            'embeddings': embedding_stats,
            'faiss': {
                'loaded_shards': faiss_manager.get_loaded_shards(),
                'shard_stats': faiss_manager.get_shard_stats()
            },
            'routing': shard_router.get_routing_stats(),
            'docstore': docstore.get_stats(),
            'ranker': claim_ranker.get_stats(),
            'api': {
                'total_requests': stats_collector.get_total_queries(),
                'qps': stats_collector.get_qps(),
                'p95_latency_ms': stats_collector.get_p95_latency(),
                'request_counts': dict(stats_collector.request_counts),
                'error_counts': dict(stats_collector.error_counts),
                'uptime_seconds': time.time() - stats_collector.start_time
            }
        }
        
        # Get system stats if available
        try:
            process = psutil.Process()
            memory_info = process.memory_info()
            detailed_stats['system']['memory_usage_mb'] = memory_info.rss / (1024 * 1024)
            detailed_stats['system']['cpu_percent'] = process.cpu_percent()
            
            # Disk usage for data directories
            from app.config import Config
            try:
                disk_usage = psutil.disk_usage(str(Config.INDEX_ROOT.parent))
                detailed_stats['system']['disk_usage'] = {
                    'total_gb': disk_usage.total / (1024**3),
                    'used_gb': disk_usage.used / (1024**3),
                    'free_gb': disk_usage.free / (1024**3),
                    'percent_used': (disk_usage.used / disk_usage.total) * 100
                }
            except:
                pass
        except:
            pass
        
        return jsonify(detailed_stats)
    
    except Exception as e:
        logger.error(f"Detailed stats collection failed: {e}", exc_info=True)
        return jsonify(ErrorResponse(
            error="Detailed stats collection failed",
            details=[{"message": str(e)}]
        ).model_dump()), 500


@bp.route('/stats/reset', methods=['POST'])
@require_api_key
def reset_stats():
    """Reset API statistics."""
    
    try:
        # Reset global stats
        global stats_collector
        stats_collector = StatsCollector()
        
        logger.info("API statistics reset")
        
        return jsonify({
            'status': 'success',
            'message': 'Statistics reset successfully'
        })
    
    except Exception as e:
        logger.error(f"Stats reset failed: {e}", exc_info=True)
        return jsonify(ErrorResponse(
            error="Stats reset failed",
            details=[{"message": str(e)}]
        ).model_dump()), 500
