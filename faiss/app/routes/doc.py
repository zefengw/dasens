"""Document fetch endpoint."""

import logging
from flask import Blueprint, request, jsonify
from pydantic import ValidationError

from app.config import require_api_key
from app.schemas.models import DocumentGetRequest, DocumentGetResponse
from app.schemas.errors import ErrorResponse, ValidationErrorResponse
from app.services.docstore import DocStore
from app.services.utils import Timer


logger = logging.getLogger(__name__)
bp = Blueprint('doc', __name__)


@bp.route('/doc/get', methods=['POST'])
@require_api_key
def get_documents():
    """Fetch documents by their IDs."""
    
    try:
        # Parse and validate request
        request_data = request.get_json()
        if not request_data:
            return jsonify(ErrorResponse(error="No JSON data provided").model_dump()), 400
        
        # Handle both direct ID array and wrapped format
        if isinstance(request_data, list):
            # Direct array of IDs
            request_data = {"ids": request_data}
        
        try:
            doc_request = DocumentGetRequest(**request_data)
        except ValidationError as e:
            return jsonify(ValidationErrorResponse(
                validation_errors=[{"field": str(err["loc"]), "message": err["msg"]} for err in e.errors()]
            ).model_dump()), 422
        
        logger.info(f"Fetching {len(doc_request.ids)} documents")
        
        # Get docstore service
        docstore = DocStore()
        
        # Fetch documents
        with Timer("Fetching documents"):
            documents = docstore.get_documents_by_ids(doc_request.ids)
        
        # Find missing documents
        found_ids = {doc.id for doc in documents}
        missing_ids = [doc_id for doc_id in doc_request.ids if doc_id not in found_ids]
        
        # Create response
        response = DocumentGetResponse(
            documents=documents,
            found=len(documents),
            missing=missing_ids
        )
        
        logger.info(f"Document fetch completed: {len(documents)} found, {len(missing_ids)} missing")
        
        return jsonify(response.model_dump())
    
    except Exception as e:
        logger.error(f"Document fetch failed: {e}", exc_info=True)
        return jsonify(ErrorResponse(
            error="Document fetch failed",
            details=[{"message": str(e)}]
        ).model_dump()), 500


@bp.route('/doc/patent/<patent_id>', methods=['GET'])
@require_api_key
def get_patent_documents(patent_id: str):
    """Fetch all documents for a specific patent ID."""
    
    try:
        logger.info(f"Fetching all documents for patent {patent_id}")
        
        # Get optional query parameters
        text_types = request.args.getlist('text_type')
        include_vectors = request.args.get('include_vectors', 'false').lower() == 'true'
        
        # Get docstore service
        docstore = DocStore()
        
        # Fetch documents
        with Timer(f"Fetching documents for patent {patent_id}"):
            documents = docstore.get_documents_by_patent_ids(
                [patent_id],
                text_types=text_types if text_types else None
            )
        
        # Create response
        response = DocumentGetResponse(
            documents=documents,
            found=len(documents),
            missing=[] if documents else [patent_id]
        )
        
        logger.info(f"Patent document fetch completed: {len(documents)} documents found")
        
        return jsonify(response.model_dump())
    
    except Exception as e:
        logger.error(f"Patent document fetch failed: {e}", exc_info=True)
        return jsonify(ErrorResponse(
            error="Patent document fetch failed",
            details=[{"message": str(e)}]
        ).model_dump()), 500
