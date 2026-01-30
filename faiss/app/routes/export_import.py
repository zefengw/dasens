"""Export and import endpoints for shard management."""

import logging
import tarfile
import hashlib
import tempfile
from pathlib import Path
from flask import Blueprint, request, jsonify, send_file
from pydantic import ValidationError

from app.config import require_api_key, Config
from app.schemas.models import ExportIndexResponse, ImportIndexRequest, ImportIndexResponse
from app.schemas.errors import ErrorResponse, ValidationErrorResponse
from app.services.faiss_index import get_faiss_manager
from app.services.shard_router import get_shard_router
from app.services.utils import Timer, get_file_size_mb, sanitize_filename


logger = logging.getLogger(__name__)
bp = Blueprint('export_import', __name__)


def compute_file_checksum(filepath: Path) -> str:
    """Compute SHA-256 checksum of a file."""
    hash_sha256 = hashlib.sha256()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(4096), b""):
            hash_sha256.update(chunk)
    return hash_sha256.hexdigest()


@bp.route('/export_index', methods=['GET'])
@require_api_key
def export_index():
    """Export a shard as a compressed archive."""
    
    try:
        # Get shard ID from query parameter
        shard_id = request.args.get('shard')
        if not shard_id:
            return jsonify(ErrorResponse(error="Missing 'shard' query parameter").model_dump()), 400
        
        logger.info(f"Exporting shard: {shard_id}")
        
        # Get FAISS manager
        faiss_manager = get_faiss_manager()
        
        # Check if shard exists
        if shard_id not in faiss_manager.shards:
            return jsonify(ErrorResponse(error=f"Shard {shard_id} not found").model_dump()), 404
        
        shard = faiss_manager.shards[shard_id]
        
        # Check if shard files exist
        if not shard.index_path.exists() or not shard.config_path.exists():
            return jsonify(ErrorResponse(
                error=f"Shard {shard_id} files not found on disk"
            ).model_dump()), 404
        
        # Create temporary archive
        with tempfile.NamedTemporaryFile(suffix='.tar.gz', delete=False) as temp_file:
            temp_path = Path(temp_file.name)
        
        try:
            with Timer(f"Creating archive for shard {shard_id}"):
                with tarfile.open(temp_path, 'w:gz') as tar:
                    # Add FAISS index file
                    tar.add(shard.index_path, arcname=f"{shard_id}.faiss")
                    
                    # Add config file
                    tar.add(shard.config_path, arcname=f"{shard_id}.json")
            
            # Compute checksum
            checksum = compute_file_checksum(temp_path)
            file_size_mb = get_file_size_mb(temp_path)
            
            # Create response
            response = ExportIndexResponse(
                shard_id=shard_id,
                file_size_mb=file_size_mb,
                checksum=checksum,
                export_path=str(temp_path)
            )
            
            logger.info(f"Export completed: {shard_id} ({file_size_mb:.1f}MB, checksum: {checksum[:16]}...)")
            
            # Send file
            safe_filename = sanitize_filename(f"{shard_id}_export.tar.gz")
            
            return send_file(
                temp_path,
                as_attachment=True,
                download_name=safe_filename,
                mimetype='application/gzip'
            )
        
        finally:
            # Clean up temp file after sending (Flask handles this)
            if temp_path.exists():
                try:
                    temp_path.unlink()
                except:
                    pass
    
    except Exception as e:
        logger.error(f"Export failed: {e}", exc_info=True)
        return jsonify(ErrorResponse(
            error="Export failed",
            details=[{"message": str(e)}]
        ).model_dump()), 500


@bp.route('/import_index', methods=['POST'])
@require_api_key
def import_index():
    """Import a shard from uploaded archive."""
    
    try:
        # Check if file was uploaded
        if 'file' not in request.files:
            return jsonify(ErrorResponse(error="No file uploaded").model_dump()), 400
        
        uploaded_file = request.files['file']
        if uploaded_file.filename == '':
            return jsonify(ErrorResponse(error="No file selected").model_dump()), 400
        
        # Get additional parameters from form data
        form_data = request.form.to_dict()
        
        try:
            import_request = ImportIndexRequest(**form_data)
        except ValidationError as e:
            return jsonify(ValidationErrorResponse(
                validation_errors=[{"field": str(err["loc"]), "message": err["msg"]} for err in e.errors()]
            ).model_dump()), 422
        
        logger.info(f"Importing shard: {import_request.shard_id}")
        
        # Get services
        faiss_manager = get_faiss_manager()
        shard_router = get_shard_router()
        
        # Check if shard already exists
        if (import_request.shard_id in faiss_manager.shards and 
            not import_request.force_overwrite):
            return jsonify(ErrorResponse(
                error=f"Shard {import_request.shard_id} already exists. Use force_overwrite=true to replace."
            ).model_dump()), 400
        
        # Save uploaded file to temporary location
        with tempfile.NamedTemporaryFile(suffix='.tar.gz', delete=False) as temp_file:
            uploaded_file.save(temp_file.name)
            temp_path = Path(temp_file.name)
        
        try:
            # Verify checksum if provided
            if import_request.checksum:
                actual_checksum = compute_file_checksum(temp_path)
                if actual_checksum != import_request.checksum:
                    return jsonify(ErrorResponse(
                        error=f"Checksum mismatch. Expected {import_request.checksum}, got {actual_checksum}"
                    ).model_dump()), 400
            
            # Extract archive
            with Timer(f"Extracting archive for shard {import_request.shard_id}"):
                with tarfile.open(temp_path, 'r:gz') as tar:
                    # Validate archive contents
                    members = tar.getnames()
                    expected_files = [f"{import_request.shard_id}.faiss", f"{import_request.shard_id}.json"]
                    
                    for expected_file in expected_files:
                        if expected_file not in members:
                            return jsonify(ErrorResponse(
                                error=f"Archive missing required file: {expected_file}"
                            ).model_dump()), 400
                    
                    # Extract to index root
                    tar.extractall(path=Config.INDEX_ROOT)
            
            # Load the imported shard
            with Timer(f"Loading imported shard {import_request.shard_id}"):
                shard = faiss_manager.get_or_create_shard(import_request.shard_id)
                load_result = shard.load(use_mmap=True)
            
            # Register shard with router
            shard_router.register_shard(import_request.shard_id)
            
            # Create response
            response = ImportIndexResponse(
                shard_id=import_request.shard_id,
                success=True,
                vectors_imported=load_result.get('total_vectors', 0),
                import_time=0  # TODO: track actual import time
            )
            
            logger.info(f"Import completed: {import_request.shard_id} ({response.vectors_imported} vectors)")
            
            return jsonify(response.model_dump())
        
        finally:
            # Clean up temp file
            if temp_path.exists():
                temp_path.unlink()
    
    except Exception as e:
        logger.error(f"Import failed: {e}", exc_info=True)
        return jsonify(ErrorResponse(
            error="Import failed",
            details=[{"message": str(e)}]
        ).model_dump()), 500


@bp.route('/shards', methods=['GET'])
@require_api_key
def list_shards():
    """List all available shards."""
    
    try:
        faiss_manager = get_faiss_manager()
        shard_router = get_shard_router()
        
        # Get shard statistics
        shard_stats = faiss_manager.get_shard_stats()
        available_shards = shard_router.get_available_shards()
        
        # Combine information
        shards_info = []
        for shard_id, stats in shard_stats.items():
            shard_info = {
                'shard_id': shard_id,
                'is_available': shard_id in available_shards,
                **stats
            }
            shards_info.append(shard_info)
        
        return jsonify({
            'shards': shards_info,
            'total_shards': len(shards_info),
            'available_shards': len(available_shards)
        })
    
    except Exception as e:
        logger.error(f"List shards failed: {e}", exc_info=True)
        return jsonify(ErrorResponse(
            error="Failed to list shards",
            details=[{"message": str(e)}]
        ).model_dump()), 500
