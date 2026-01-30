"""
================================================================================
ADVANCED PATENT PROCESSOR - GROBID + TRANSFORMER PIPELINE
================================================================================

OVERVIEW:
This is an advanced patent processing system that combines GROBID (GeneRation Of 
Bibliographic Data) for scholarly PDF parsing with Transformer models for 
entity and relationship extraction. It provides state-of-the-art text extraction
and semantic analysis for patent documents.

PRIMARY FUNCTION:
- Uses GROBID server for high-quality PDF text extraction with TEI XML structure
- Leverages Transformer models (FLAN-T5) for entity and relationship extraction
- Extracts structured sections: title, abstract, body, claims from patent PDFs
- Creates knowledge graph triples (subject, relation, object) in Neo4j
- Provides advanced text preprocessing and chunk-based analysis
- Focuses on technical relationship extraction with semantic understanding

RELATIONSHIP TO OTHER FILES:
- CORE GROUP: Part of the core knowledge graph builders along with:
  * label_json.py (structured JSON invention processing)
  * label.py (basic PDF patent processing with pdfplumber)
- ADVANCEMENT OVER: More sophisticated than label.py:
  * GROBID vs pdfplumber for better PDF parsing
  * Transformer models vs OpenAI API calls
  * TEI XML structure preservation vs plain text extraction
  * Semantic relationship focus vs general entity extraction
- SPECIALIZED USE: For high-volume patent processing requiring:
  * Better PDF text quality (GROBID)
  * Cost-effective processing (local Transformers vs API calls)
  * Structured document parsing (TEI format)

KEY TECHNICAL FEATURES:
- GROBID Integration: Connects to GROBID server for scholarly PDF processing
- TEI XML Parsing: Extracts structured content from GROBID's TEI output
- Transformer Pipeline: Uses google/flan-t5-large for local NLP processing
- Semantic Focus: Emphasizes meaningful technical relationships
- Chunk Processing: Optimized text chunking for transformer token limits
- Triple Extraction: Direct knowledge graph triple generation

TYPICAL WORKFLOW:
1. Connect to GROBID server for PDF processing
2. Extract structured TEI XML from patent PDF
3. Parse TEI to extract title, abstract, body, claims sections
4. Preprocess and chunk text for transformer processing
5. Extract semantic relationships using FLAN-T5 model
6. Parse relationships into (subject, relation, object) triples
7. Create knowledge graph nodes and relationships in Neo4j
8. Return processing statistics and relationship counts

RELATIONSHIP TYPES FOCUSED:
Physical: CONNECTED_TO, EMBEDDED_IN, ATTACHED_TO, COUPLED_TO
Compositional: HAS_COMPONENT, CONTAINS, MADE_OF, COATED_WITH  
Functional: CONTROLS, MONITORS, PROCESSES, GENERATES, DETECTS
Hierarchical: PART_OF, INCLUDES, COMPRISES

ADVANTAGES:
- Higher quality PDF text extraction than standard tools
- Local processing reduces API costs and improves privacy
- Structured document understanding via TEI format
- Semantic relationship focus improves knowledge graph quality
- Scalable for large patent portfolios

REQUIREMENTS:
- GROBID server running (default: http://localhost:8070)
- Sufficient GPU/CPU for transformer model inference
- Neo4j database for knowledge graph storage
- Patent PDF files with extractable text

USAGE SCENARIOS:
- Large-scale patent analysis projects
- Academic research requiring high-quality text extraction
- Scenarios where API costs or privacy concerns limit cloud usage
- When structured document parsing is essential

DEPENDENCIES:
- grobid_client for GROBID server communication
- transformers library for FLAN-T5 model
- Neo4j driver for database operations
- xml.etree.ElementTree for TEI parsing
- tqdm for progress tracking

================================================================================
"""

import os
import logging
import xml.etree.ElementTree as ET
import tempfile
import shutil
import re
from typing import List, Dict
from tqdm import tqdm

from grobid_client.grobid_client import GrobidClient
from transformers import pipeline
from neo4j import GraphDatabase

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class PatentProcessor:
    def __init__(self, grobid_server: str = "http://localhost:8070"):
        """Initialize the patent processor with necessary models and clients."""
        self.grobid_server = grobid_server
        self._init_grobid_client()
        
        # Initialize LLM for entity and relation extraction
        logger.info("Initializing LLM for entity and relation extraction")
        self.entity_relation_extractor = pipeline(
            "text2text-generation",
            model="google/flan-t5-large",
            max_length=512
        )
        
    def _init_grobid_client(self):
        """Initialize GROBID client."""
        try:
            logger.info("Connecting to GROBID server")
            self.grobid_client = GrobidClient(self.grobid_server)
            logger.info("Successfully connected to GROBID server")
        except Exception as e:
            logger.error(f"Failed to connect to GROBID server: {e}")
            raise

    def _extract_text_from_tei(self, tei_content: str) -> Dict[str, str]:
        """Extract text content from TEI XML string."""
        try:
            root = ET.fromstring(tei_content)
            ns = {'tei': 'http://www.tei-c.org/ns/1.0'}
            
            # Extract different sections
            title_elem = root.find('.//tei:titleStmt/tei:title', ns)
            title = title_elem.text if title_elem is not None else ''
            
            abstract_elem = root.find('.//tei:profileDesc/tei:abstract', ns)
            abstract = ''.join(abstract_elem.itertext()) if abstract_elem is not None else ''
            
            body_elem = root.find('.//tei:body', ns)
            body = ''.join(body_elem.itertext()) if body_elem is not None else ''
            
            claims_section = root.find('.//tei:div[@type="claims"]', ns)
            claims = ''.join(claims_section.itertext()) if claims_section is not None else ''
            
            return {
                'title': title,
                'abstract': abstract,
                'body': body,
                'claims': claims
            }
            
        except Exception as e:
            logger.error(f"Error parsing TEI XML: {e}")
            return {'title': '', 'abstract': '', 'body': '', 'claims': ''}

    def extract_text_from_pdf(self, pdf_path: str) -> Dict[str, str]:
        """Extract text from PDF using GROBID."""
        if not os.path.exists(pdf_path):
            logger.error(f"PDF file not found: {pdf_path}")
            return {}
            
        try:
            with tempfile.TemporaryDirectory() as temp_dir:
                # Copy PDF to temp directory
                temp_pdf = os.path.join(temp_dir, os.path.basename(pdf_path))
                shutil.copy2(pdf_path, temp_pdf)
                
                # Process with GROBID
                self.grobid_client.process(
                    "processFulltextDocument",
                    temp_dir,
                    output=temp_dir,
                    consolidate_citations=1,
                    tei_coordinates=True,
                    force=True
                )
                
                # Find TEI output file
                base_name = os.path.splitext(os.path.basename(pdf_path))[0]
                for ext in [".tei.xml", ".grobid.tei.xml"]:
                    output_file = os.path.join(temp_dir, base_name + ext)
                    if os.path.exists(output_file):
                        with open(output_file, 'r', encoding='utf-8') as f:
                            tei_content = f.read()
                            return self._extract_text_from_tei(tei_content)
                
                logger.warning("No TEI output file found")
                return {}
                
        except Exception as e:
            logger.error(f"Error processing PDF: {e}")
            return {}

    def preprocess_text(self, text: str) -> List[str]:
        """Split text into chunks suitable for LLM processing."""
        text = re.sub(r'\s+', ' ', text).strip()
        
        # Split into paragraphs
        paragraphs = re.split(r'\n\s*\n|\[\d+\]|\(\d+\)', text)
        cleaned_paragraphs = [p.strip() for p in paragraphs if p.strip()]
        
        # Chunk long paragraphs
        chunks = []
        max_chunk_size = 800  # Reduced for better LLM focus
        
        for paragraph in cleaned_paragraphs:
            if len(paragraph) <= max_chunk_size:
                chunks.append(paragraph)
            else:
                sentences = re.split(r'(?<=[.!?])\s+', paragraph)
                current_chunk = ""
                
                for sentence in sentences:
                    if len(current_chunk) + len(sentence) <= max_chunk_size:
                        current_chunk += " " + sentence if current_chunk else sentence
                    else:
                        if current_chunk:
                            chunks.append(current_chunk)
                        current_chunk = sentence
                
                if current_chunk:
                    chunks.append(current_chunk)
        
        return chunks

    def extract_entities_and_relations(self, text: str) -> List[Dict]:
        """Extract entities and their relationships using LLM with improved prompting."""
        try:
            # Improved prompt for semantic relationship extraction
            prompt = """Extract technical entities and their semantic relationships from this patent text.

Focus on meaningful relationships like:
- Physical connections: CONNECTED_TO, EMBEDDED_IN, ATTACHED_TO, COUPLED_TO
- Compositional: HAS_COMPONENT, CONTAINS, MADE_OF, COATED_WITH
- Functional: CONTROLS, MONITORS, PROCESSES, GENERATES, DETECTS
- Hierarchical: PART_OF, INCLUDES, COMPRISES

Format each relationship as: (entity1, RELATIONSHIP_TYPE, entity2)

Examples:
- "The sensor is embedded in the substrate" → (sensor, EMBEDDED_IN, substrate)
- "A lithium battery with silicon anode" → (lithium battery, HAS_COMPONENT, silicon anode)
- "Temperature sensor monitors the battery" → (temperature sensor, MONITORS, battery)

Text: """ + text + """

Relationships:"""

            # Generate response
            result = self.entity_relation_extractor(prompt)
            extracted_text = result[0]['generated_text']
            
            logger.debug(f"LLM output: {extracted_text}")
            
            # Parse relationships using improved regex
            relations = []
            pattern = r'\(([^,()]+),\s*([A-Z_]+),\s*([^,()]+)\)'
            matches = re.finditer(pattern, extracted_text, re.IGNORECASE)
            
            for match in matches:
                subject = match.group(1).strip()
                relation = match.group(2).strip().upper()
                object_ = match.group(3).strip()
                
                # Filter out invalid relationships
                if (len(subject) > 2 and len(object_) > 2 and 
                    len(relation) > 2 and relation != subject.upper() and relation != object_.upper()):
                    
                    relations.append({
                        'subject': subject,
                        'relation': relation,
                        'object': object_
                    })
                    logger.info(f"Extracted: ({subject}) -[{relation}]-> ({object_})")
            
            return relations
            
        except Exception as e:
            logger.error(f"Error in entity and relation extraction: {e}")
            return []

class KnowledgeGraphBuilder:
    def __init__(self, uri: str, user: str, password: str):
        """Initialize Neo4j connection."""
        self.driver = GraphDatabase.driver(uri, auth=(user, password))
        self._verify_connection()
    
    def close(self):
        """Close Neo4j connection."""
        self.driver.close()

    def _verify_connection(self):
        """Verify Neo4j connection and create constraints."""
        with self.driver.session() as session:
            session.run("RETURN 1").single()
            session.run("CREATE CONSTRAINT IF NOT EXISTS FOR (e:Entity) REQUIRE e.name IS UNIQUE")
            logger.info("Connected to Neo4j and created constraints")

    def create_triple(self, subject: str, relation: str, object_: str) -> bool:
        """Create a relationship between two entities in Neo4j."""
        try:
            # Clean relation name for Neo4j compatibility
            clean_relation = re.sub(r'[^A-Za-z0-9_]', '_', relation)
            if not re.match(r'^[A-Za-z]', clean_relation):
                clean_relation = "REL_" + clean_relation
                
            with self.driver.session() as session:
                query = (
                    "MERGE (s:Entity {name: $subject}) "
                    "MERGE (o:Entity {name: $object}) "
                    "MERGE (s)-[r:" + clean_relation + "]->(o) "
                    "RETURN s, r, o"
                )
                result = session.run(query, subject=subject, object=object_)
                if result.single():
                    logger.debug(f"Created: ({subject}) -[{clean_relation}]-> ({object_})")
                    return True
                return False
        except Exception as e:
            logger.error(f"Failed to create triple: {e}")
            return False

    def get_statistics(self) -> Dict[str, int]:
        """Get knowledge graph statistics."""
        with self.driver.session() as session:
            node_count = session.run("MATCH (n:Entity) RETURN count(n) as count").single()["count"]
            rel_count = session.run("MATCH ()-[r]->() RETURN count(r) as count").single()["count"]
            
            rel_types = session.run(
                "MATCH ()-[r]->() "
                "RETURN type(r) as type, count(r) as count "
                "ORDER BY count DESC"
            ).data()
            
            return {
                "total_nodes": node_count,
                "total_relationships": rel_count,
                "relationship_types": {r["type"]: r["count"] for r in rel_types}
            }

def process_patent(pdf_path: str, neo4j_uri: str, neo4j_user: str, neo4j_password: str):
    """Main function to process patent and build knowledge graph."""
    processor = PatentProcessor()
    
    # Extract text from PDF
    logger.info(f"Processing patent: {pdf_path}")
    patent_data = processor.extract_text_from_pdf(pdf_path)
    
    if not any(patent_data.values()):
        logger.error("No text extracted from PDF")
        return
    
    # Connect to Neo4j
    kg_builder = KnowledgeGraphBuilder(neo4j_uri, neo4j_user, neo4j_password)
    
    total_relations = 0
    unique_relations = set()
    
    # Process each section
    for section, text in patent_data.items():
        if not text:
            continue
            
        logger.info(f"Processing {section} section ({len(text)} characters)")
        chunks = processor.preprocess_text(text)
        
        for chunk in tqdm(chunks, desc=f"Processing {section}"):
            relations = processor.extract_entities_and_relations(chunk)
            
            for relation in relations:
                relation_key = (relation['subject'], relation['relation'], relation['object'])
                
                if relation_key not in unique_relations:
                    unique_relations.add(relation_key)
                    
                    if kg_builder.create_triple(
                        relation['subject'],
                        relation['relation'],
                        relation['object']
                    ):
                        total_relations += 1
    
    # Print final statistics
    stats = kg_builder.get_statistics()
    logger.info(f"\n=== Knowledge Graph Results ===")
    logger.info(f"Total entities: {stats['total_nodes']}")
    logger.info(f"Total relationships: {stats['total_relationships']}")
    logger.info(f"Relationship types:")
    for rel_type, count in stats['relationship_types'].items():
        logger.info(f"  {rel_type}: {count}")
    
    kg_builder.close()

if __name__ == "__main__":
    # Configuration
    PDF_PATH = "Patents/Patent_18844745_12.pdf"
    NEO4J_URI = "neo4j+s://1ed86571.databases.neo4j.io"
    NEO4J_USER = "neo4j"
    NEO4J_PASSWORD = "sqW2d6Y3BqOqvLFTG6N2cinabFLiVr5TaCmqj3RKgRE"
    
    process_patent(PDF_PATH, NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD)
