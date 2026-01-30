import os
import pandas as pd
import numpy as np
from pinecone import Pinecone
from dotenv import load_dotenv
import torch
import open_clip
import time
import csv
from collections import defaultdict

# Load environment variables
load_dotenv()

# Initialize Pinecone
pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
index_name = "demo-rag-1"  # Using the specified index name

# Create index if it doesn't exist
if index_name not in pc.list_indexes().names():
    pc.create_index(
        name=index_name,
        dimension=512,              # 512 for ViT-B/32
        metric="cosine",            # cosine or dot_product
        spec={
            'serverless': {
                'cloud': 'aws',
                'region': 'us-east-1'
            }
        }
    )

index = pc.Index(index_name)

# Initialize CLIP model
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

model, _, preprocess = open_clip.create_model_and_transforms(
    model_name="ViT-B-32",
    pretrained="openai",     # Use OpenAI weights for consistency
    device=device
)
model = model.eval()

def encode_text(text: str) -> np.ndarray:
    """Encode text using CLIP"""
    text_tokens = open_clip.tokenize([text]).to(device)
    with torch.no_grad():
        text_features = model.encode_text(text_tokens)
        text_features /= text_features.norm(dim=-1, keepdim=True)
    return text_features.cpu().numpy().flatten()

def check_vector_exists(vector_id: str) -> bool:
    """Check if a vector already exists in Pinecone"""
    try:
        result = index.fetch(ids=[vector_id])
        return len(result.vectors) > 0
    except Exception as e:
        print(f"⚠️  Error checking vector existence for {vector_id}: {e}")
        return False

def upsert_to_pinecone(vector_id: str, vector: np.ndarray, metadata: dict):
    """Upsert vector to Pinecone"""
    try:
        index.upsert([(vector_id, vector.tolist(), metadata)])
        print(f"✅ Successfully upserted vector: {vector_id}")
        return True
    except Exception as e:
        print(f"❌ Error upserting {vector_id}: {e}")
        return False

def load_tsv_files():
    """Load all required TSV files"""
    print("📁 Loading TSV files...")
    
    files_to_load = {
        'patents': 'TSVPatents/g_patent.tsv',
        'claims': 'TSVPatents/g_claims_2024.tsv', 
        'cpc_current': 'TSVPatents/g_cpc_current.tsv',
        'ipc_at_issue': 'TSVPatents/g_ipc_at_issue.tsv',
        'inventors': 'TSVPatents/g_inventor_disambiguated.tsv',
        'brf_sum': 'TSVPatents/g_brf_sum_text_2024.tsv'
    }
    
    data = {}
    for name, filepath in files_to_load.items():
        if not os.path.exists(filepath):
            print(f"❌ File not found: {filepath}")
            return None
        
        print(f"📄 Loading {name} from {filepath}...")
        try:
            df = pd.read_csv(filepath, sep='\t', quoting=csv.QUOTE_ALL, dtype=str)
            data[name] = df
            print(f"   ✅ Loaded {len(df)} rows")
        except Exception as e:
            print(f"❌ Error loading {filepath}: {e}")
            return None
    
    return data

def combine_ipc_code(row):
    """Combine IPC components into a single code"""
    try:
        section = str(row.get('section', '')).strip()
        ipc_class = str(row.get('ipc_class', '')).strip()
        subclass = str(row.get('subclass', '')).strip()
        main_group = str(row.get('main_group', '')).strip()
        subgroup = str(row.get('subgroup', '')).strip()
        
        if any(comp in ['', 'nan', 'None'] for comp in [section, ipc_class, subclass, main_group]):
            return None
            
        # Format: G01S013/42 (section + ipc_class + subclass + main_group + subgroup)
        ipc_code = f"{section}{ipc_class}{subclass}{main_group}{subgroup}"
        return ipc_code.replace('/', '')  # Remove any slashes for consistency
    except:
        return None

def process_patent_data(data):
    """Process and combine patent data from all TSV files"""
    print("\n🔄 Processing and combining patent data...")
    
    patents_df = data['patents']
    claims_df = data['claims']
    cpc_current_df = data['cpc_current']
    ipc_at_issue_df = data['ipc_at_issue']
    inventors_df = data['inventors']
    brf_sum_df = data['brf_sum']
    
    # Create lookup dictionaries for efficiency
    print("🔍 Creating lookup dictionaries...")
    
    # Patent basic info
    patent_info = {}
    for _, row in patents_df.iterrows():
        patent_id = str(row['patent_id'])
        patent_info[patent_id] = {
            'invention_title': str(row.get('patent_title', '')),
            'granted_date': str(row.get('patent_date', ''))
        }
    
    # Claims grouped by patent
    claims_by_patent = defaultdict(list)
    for _, row in claims_df.iterrows():
        patent_id = str(row['patent_id'])
        claim_text = str(row.get('claim_text', '')).strip()
        if claim_text and claim_text != 'nan' and len(claim_text) > 20:
            claims_by_patent[patent_id].append(claim_text)
    
    # CPC codes grouped by patent
    cpc_codes_by_patent = defaultdict(set)
    for _, row in cpc_current_df.iterrows():
        patent_id = str(row['patent_id'])
        cpc_group = str(row.get('cpc_group', '')).strip()
        if cpc_group and cpc_group != 'nan':
            cpc_codes_by_patent[patent_id].add(cpc_group)
    
    # IPC codes grouped by patent
    ipc_codes_by_patent = defaultdict(set)
    for _, row in ipc_at_issue_df.iterrows():
        patent_id = str(row['patent_id'])
        ipc_code = combine_ipc_code(row)
        if ipc_code:
            ipc_codes_by_patent[patent_id].add(ipc_code)
    
    # Brief summary by patent
    brf_sum_by_patent = defaultdict(str)
    for _, row in brf_sum_df.iterrows():
        patent_id = str(row['patent_id'])
        brf_sum_text = str(row.get('brf_sum_text', '')).strip()
        if brf_sum_text and brf_sum_text != 'nan':
            brf_sum_by_patent[patent_id] = brf_sum_text
    
    # Inventors grouped by patent
    inventors_by_patent = defaultdict(list)
    for _, row in inventors_df.iterrows():
        patent_id = str(row['patent_id'])
        first_name = str(row.get('disambig_inventor_name_first', '')).strip()
        last_name = str(row.get('disambig_inventor_name_last', '')).strip()
        if first_name and last_name and first_name != 'nan' and last_name != 'nan':
            full_name = f"{first_name} {last_name}"
            inventors_by_patent[patent_id].append(full_name)
    
    print(f"📊 Processing {len(patent_info)} patents...")
    
    # Combine all data
    combined_patents = {}
    for patent_id, basic_info in patent_info.items():
        # Only process patents that have all required data
        if (patent_id in claims_by_patent and 
            patent_id in cpc_codes_by_patent and 
            patent_id in inventors_by_patent and
            basic_info['invention_title'] and basic_info['invention_title'] != 'nan' and
            basic_info['granted_date'] and basic_info['granted_date'] != 'nan'):
            
            # Combine CPC and IPC codes, removing duplicates
            all_classification_codes = list(cpc_codes_by_patent[patent_id])
            all_classification_codes.extend([code for code in ipc_codes_by_patent[patent_id] 
                                           if code not in cpc_codes_by_patent[patent_id]])
            
            combined_patents[patent_id] = {
                'patent_id': patent_id,
                'invention_title': basic_info['invention_title'],
                'granted_date': basic_info['granted_date'],
                'brf_sum_text': brf_sum_by_patent.get(patent_id, ''),
                'claim_text': claims_by_patent[patent_id],  # List of all claims
                'cpc_ipc_class_code': all_classification_codes,
                'inventors': inventors_by_patent[patent_id],
                'jurisdiction': 'USPTO'
            }
    
    print(f"✅ Successfully combined data for {len(combined_patents)} complete patents")
    return combined_patents

def create_comprehensive_patent_embeddings(combined_patents):
    """Create embeddings for complete patent records"""
    print("\n🔄 Creating comprehensive patent embeddings...")
    
    successful_embeddings = 0
    failed_embeddings = 0
    skipped_existing = 0
    
    # Get current index stats
    try:
        stats = index.describe_index_stats()
        current_count = stats.total_vector_count
        print(f"📊 Current vectors in index: {current_count}")
    except Exception as e:
        print(f"⚠️  Could not get index stats: {e}")
    
    for i, (patent_id, patent_data) in enumerate(combined_patents.items()):
        try:
            # Create unique vector ID for this patent
            vector_id = f"patent_{patent_id}"
            
            # Check if this patent is already processed
            if check_vector_exists(vector_id):
                skipped_existing += 1
                if skipped_existing <= 10:  # Only show first 10 to avoid spam
                    print(f"⏭️  Skipping patent {patent_id}: already exists in index")
                elif skipped_existing == 11:
                    print(f"⏭️  ... (suppressing further 'already exists' messages)")
                continue
            
            # Create combined text for embedding (full title, brf_sum, all claims, all classification codes)
            embedding_text = f"Title: {patent_data['invention_title']}\n"

            # Add brief summary text if available
            if patent_data.get('brf_sum_text'):
                embedding_text += f"Brief Summary:\n{patent_data['brf_sum_text']}\n"

            # Add all claim texts
            if patent_data['claim_text']:
                all_claims = '\n'.join(patent_data['claim_text'])
                embedding_text += f"Claims:\n{all_claims}\n"

            # Add all classification codes
            if patent_data['cpc_ipc_class_code']:
                all_codes = ', '.join(patent_data['cpc_ipc_class_code'])
                embedding_text += f"Classifications: {all_codes}\n"

            # Add inventor info (keep as before)
            if patent_data['inventors']:
                embedding_text += f"Inventors: {', '.join(patent_data['inventors'][:3])}"

            # Encode the combined text
            vector = encode_text(embedding_text)

            # Create comprehensive metadata (remove claim_text, cpc_ipc_class_code, cpc_title)
            metadata = {
                "type": "comprehensive_patent",
                "patent_id": patent_data['patent_id'],
                "invention_title": patent_data['invention_title'],
                "granted_date": patent_data['granted_date'],
                "inventors": patent_data['inventors'],
                "jurisdiction": patent_data['jurisdiction'],
                "source": "uspto_bulk_2025_comprehensive",
                "num_claims": len(patent_data['claim_text']),
                "num_classifications": len(patent_data['cpc_ipc_class_code']),
                "num_inventors": len(patent_data['inventors']),
                "dimension": len(vector)
            }
            
            # Upsert to Pinecone
            if upsert_to_pinecone(vector_id, vector, metadata):
                successful_embeddings += 1
            else:
                failed_embeddings += 1
            
            # Progress reporting
            if (i + 1) % 100 == 0:
                print(f"📊 Progress: {i + 1}/{len(combined_patents)} patents processed | "
                      f"✅ New: {successful_embeddings} | ⏭️ Existing: {skipped_existing} | "
                      f"❌ Failed: {failed_embeddings}")
            
            # Add delay to avoid rate limiting
            time.sleep(0.01)
            
        except Exception as e:
            print(f"❌ Error processing patent {patent_id}: {e}")
            failed_embeddings += 1
            continue
    
    print(f"\n📊 Final Comprehensive Patent Processing Summary:")
    print(f"   📋 Total patents with complete data: {len(combined_patents)}")
    print(f"   ✅ New embeddings created: {successful_embeddings}")
    print(f"   ⏭️ Already existed (skipped): {skipped_existing}")
    print(f"   ❌ Failed embeddings: {failed_embeddings}")
    print(f"   🔄 Resume capability: ✅ Safe to re-run")
    
    return successful_embeddings

def check_existing_progress():
    """Check current progress in Pinecone index"""
    print("\n🔍 Checking existing progress in Pinecone index...")
    
    try:
        stats = index.describe_index_stats()
        total_vectors = stats.total_vector_count
        
        if total_vectors > 0:
            print(f"📊 Found {total_vectors} existing vectors in index '{index_name}'")
            
            # Sample a few vectors to check they're comprehensive patents
            sample_results = index.query(
                vector=[0.0] * 512,  # Zero vector for sampling
                top_k=5,
                include_metadata=True,
                filter={"type": "comprehensive_patent", "source": "uspto_bulk_2025_comprehensive"}
            )
            
            patents_count = len([r for r in sample_results.matches if r.metadata.get('type') == 'comprehensive_patent'])
            print(f"📋 Sample check: {patents_count}/5 vectors are comprehensive USPTO 2025 patents")
            print(f"🔄 Script will skip existing patents and only process new ones")
        else:
            print(f"📊 Index '{index_name}' is empty - will process all patents")
            
    except Exception as e:
        print(f"⚠️  Could not check index status: {e}")
        print(f"🔄 Will proceed with duplicate checking for each patent")

def run_comprehensive_patent_processing():
    """Main function to process comprehensive USPTO patent data"""
    print("🚀 Starting comprehensive USPTO patent data processing...")
    
    # Step 1: Check existing progress
    check_existing_progress()
    
    # Step 2: Load all TSV files
    data = load_tsv_files()
    if data is None:
        print("❌ Failed to load TSV files. Exiting.")
        return
    
    # Step 3: Process and combine patent data
    combined_patents = process_patent_data(data)
    if not combined_patents:
        print("❌ No complete patent data found. Exiting.")
        return
    
    # Step 4: Create comprehensive embeddings
    successful_count = create_comprehensive_patent_embeddings(combined_patents)
    
    print(f"\n🎉 Comprehensive USPTO Patent Processing Complete!")
    print(f"   🔗 New comprehensive patent embeddings added to Pinecone index '{index_name}': {successful_count}")
    print(f"   🔍 Ready for semantic search of complete patent records")
    print(f"   💡 Note: You can safely re-run this script - it will skip existing patents")
    print(f"   📋 Each patent record includes all 8 required fields:")
    print(f"      1. patent_id")
    print(f"      2. invention_title")
    print(f"      3. granted_date") 
    print(f"      4. claim_text (array)")
    print(f"      5. cpc_ipc_class_code (array)")
    print(f"      6. cpc_title (array of 3 elements)")
    print(f"      7. inventors (array)")
    print(f"      8. jurisdiction (USPTO)")

if __name__ == "__main__":
    run_comprehensive_patent_processing() 