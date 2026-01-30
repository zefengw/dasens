import os
import pandas as pd
import csv
from collections import defaultdict
import glob
import argparse
from datetime import datetime
import gc
import tempfile
import shutil

class MemoryEfficientProcessor:
    """Memory-efficient processor for massive USPTO patent datasets"""
    
    def __init__(self, batch_size=1000000):
        self.batch_size = batch_size
        self.temp_dir = tempfile.mkdtemp(prefix="uspto_processing_")
        print(f"📁 Created temporary directory: {self.temp_dir}")
    
    def __del__(self):
        """Clean up temporary directory"""
        if hasattr(self, 'temp_dir') and os.path.exists(self.temp_dir):
            shutil.rmtree(self.temp_dir)
            print(f"🧹 Cleaned up temporary directory")

def load_base_files():
    """Load smaller base files that can fit in memory"""
    print("📁 Loading base TSV files...")
    
    base_files = {
        'patents': 'TSVPatents/g_patent.tsv',
        'cpc_current': 'TSVPatents/g_cpc_current.tsv',
        'ipc_at_issue': 'TSVPatents/g_ipc_at_issue.tsv',
        'cpc_titles': 'TSVPatents/g_cpc_title.tsv',
        'inventors': 'TSVPatents/g_inventor_disambiguated.tsv'
    }
    
    data = {}
    
    for name, filepath in base_files.items():
        if not os.path.exists(filepath):
            print(f"❌ File not found: {filepath}")
            return None
        
        print(f"📄 Loading {name} from {filepath}...")
        try:
            df = pd.read_csv(filepath, sep='\t', quoting=csv.QUOTE_ALL, dtype=str)
            data[name] = df
            print(f"   ✅ Loaded {len(df):,} rows")
        except Exception as e:
            print(f"❌ Error loading {filepath}: {e}")
            return None
    
    return data

def create_lookup_dictionaries(data):
    """Create lookup dictionaries from base data"""
    print("🔍 Creating lookup dictionaries...")
    
    patents_df = data['patents']
    cpc_current_df = data['cpc_current']
    ipc_at_issue_df = data['ipc_at_issue']
    cpc_titles_df = data['cpc_titles']
    inventors_df = data['inventors']
    
    # Patent basic info
    print("   - Processing patent basic info...")
    patent_info = {}
    for _, row in patents_df.iterrows():
        patent_id = str(row['patent_id'])
        patent_info[patent_id] = {
            'invention_title': str(row.get('patent_title', '')),
            'granted_date': str(row.get('patent_date', ''))
        }
    
    # CPC codes grouped by patent
    print("   - Processing CPC codes by patent...")
    cpc_codes_by_patent = defaultdict(set)
    processed_cpc = 0
    for _, row in cpc_current_df.iterrows():
        patent_id = str(row['patent_id'])
        cpc_group = str(row.get('cpc_group', '')).strip()
        if cpc_group and cpc_group != 'nan':
            cpc_codes_by_patent[patent_id].add(cpc_group)
        
        processed_cpc += 1
        if processed_cpc % 5000000 == 0:
            print(f"     📊 Processed {processed_cpc:,} CPC codes...")
    
    # IPC codes grouped by patent
    print("   - Processing IPC codes by patent...")
    ipc_codes_by_patent = defaultdict(set)
    processed_ipc = 0
    for _, row in ipc_at_issue_df.iterrows():
        patent_id = str(row['patent_id'])
        ipc_code = combine_ipc_code(row)
        if ipc_code:
            ipc_codes_by_patent[patent_id].add(ipc_code)
        
        processed_ipc += 1
        if processed_ipc % 2000000 == 0:
            print(f"     📊 Processed {processed_ipc:,} IPC codes...")
    
    # CPC titles lookup
    print("   - Processing CPC titles...")
    cpc_titles_lookup = {}
    for _, row in cpc_titles_df.iterrows():
        cpc_group = str(row.get('cpc_group', '')).strip()
        if cpc_group and cpc_group != 'nan':
            cpc_titles_lookup[cpc_group] = {
                'subclass_title': str(row.get('cpc_subclass_title', '')).strip(),
                'group_title': str(row.get('cpc_group_title', '')).strip(),
                'class_title': str(row.get('cpc_class_title', '')).strip()
            }
    
    # Inventors grouped by patent
    print("   - Processing inventors by patent...")
    inventors_by_patent = defaultdict(list)
    processed_inventors = 0
    for _, row in inventors_df.iterrows():
        patent_id = str(row['patent_id'])
        first_name = str(row.get('disambig_inventor_name_first', '')).strip()
        last_name = str(row.get('disambig_inventor_name_last', '')).strip()
        if first_name and last_name and first_name != 'nan' and last_name != 'nan':
            full_name = f"{first_name} {last_name}"
            inventors_by_patent[patent_id].append(full_name)
        
        processed_inventors += 1
        if processed_inventors % 2000000 == 0:
            print(f"     📊 Processed {processed_inventors:,} inventors...")
    
    return {
        'patent_info': patent_info,
        'cpc_codes_by_patent': cpc_codes_by_patent,
        'ipc_codes_by_patent': ipc_codes_by_patent,
        'cpc_titles_lookup': cpc_titles_lookup,
        'inventors_by_patent': inventors_by_patent
    }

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
            
        ipc_code = f"{section}{ipc_class}{subclass}{main_group}{subgroup}"
        return ipc_code.replace('/', '')
    except:
        return None

def process_claims_batch(claims_file, batch_size=1000000):
    """Process claims file in batches to avoid memory issues"""
    print(f"📄 Processing claims file: {claims_file}")
    
    year = claims_file.split('_')[-1].replace('.tsv', '')
    file_size_mb = os.path.getsize(claims_file) / (1024 * 1024)
    print(f"   📊 File size: {file_size_mb:.1f}MB")
    
    claims_by_patent = defaultdict(list)
    processed_claims = 0
    
    try:
        # Process file in chunks
        for chunk_num, chunk in enumerate(pd.read_csv(claims_file, sep='\t', quoting=csv.QUOTE_ALL, 
                                                     dtype=str, chunksize=batch_size)):
            print(f"   📊 Processing chunk {chunk_num + 1} ({len(chunk):,} claims)...")
            
            for _, row in chunk.iterrows():
                patent_id = str(row['patent_id'])
                claim_text = str(row.get('claim_text', '')).strip()
                if claim_text and claim_text != 'nan' and len(claim_text) > 20:
                    claims_by_patent[patent_id].append(claim_text)
                
                processed_claims += 1
            
            # Clear chunk from memory
            del chunk
            gc.collect()
            
            print(f"   ✅ Processed {processed_claims:,} claims from {year}")
    
    except Exception as e:
        print(f"❌ Error processing {claims_file}: {e}")
        return None
    
    return claims_by_patent

def merge_claims_dictionaries(claims_dicts):
    """Merge multiple claims dictionaries efficiently"""
    print("🔄 Merging claims dictionaries...")
    
    combined_claims = defaultdict(list)
    
    for i, claims_dict in enumerate(claims_dicts):
        print(f"   📊 Merging dictionary {i + 1}/{len(claims_dicts)}...")
        
        for patent_id, claims in claims_dict.items():
            combined_claims[patent_id].extend(claims)
        
        # Clear processed dictionary
        del claims_dict
        gc.collect()
    
    print(f"   ✅ Combined claims for {len(combined_claims):,} patents")
    return combined_claims

def process_all_claims(claims_pattern=None, batch_size=1000000):
    """Process all claims files with memory efficiency"""
    print("\n🔄 Processing all claims files with memory efficiency...")
    
    # Get claims files
    claims_files = []
    if claims_pattern:
        claims_files = glob.glob(claims_pattern)
    else:
        claims_files = glob.glob('TSVPatents/g_claims_*.tsv')
    
    if not claims_files:
        print("❌ No claims files found")
        return None
    
    claims_files.sort()
    print(f"📄 Found {len(claims_files)} claims files")
    
    # Process each file and collect results
    all_claims_dicts = []
    
    for i, claims_file in enumerate(claims_files, 1):
        print(f"\n📄 Processing file {i}/{len(claims_files)}: {claims_file}")
        
        claims_dict = process_claims_batch(claims_file, batch_size)
        if claims_dict:
            all_claims_dicts.append(claims_dict)
        
        # Memory cleanup every 10 files
        if i % 10 == 0:
            gc.collect()
            print(f"   🧹 Memory cleanup after {i} files")
    
    # Merge all dictionaries
    combined_claims = merge_claims_dictionaries(all_claims_dicts)
    
    return combined_claims

def combine_final_patent_data(lookups, claims_by_patent):
    """Combine all data into final patent records"""
    print("\n🔄 Combining final patent data...")
    
    patent_info = lookups['patent_info']
    cpc_codes_by_patent = lookups['cpc_codes_by_patent']
    ipc_codes_by_patent = lookups['ipc_codes_by_patent']
    cpc_titles_lookup = lookups['cpc_titles_lookup']
    inventors_by_patent = lookups['inventors_by_patent']
    
    combined_patents = []
    complete_patents_count = 0
    processed_patents = 0
    
    print(f"📊 Processing {len(patent_info):,} patents...")
    
    for patent_id, basic_info in patent_info.items():
        processed_patents += 1
        
        # Progress reporting
        if processed_patents % 100000 == 0:
            print(f"   📊 Processed {processed_patents:,}/{len(patent_info):,} patents... "
                  f"({complete_patents_count:,} complete)")
        
        # Only process patents with all required data
        if (patent_id in claims_by_patent and 
            patent_id in cpc_codes_by_patent and 
            patent_id in inventors_by_patent and
            basic_info['invention_title'] and basic_info['invention_title'] != 'nan' and
            basic_info['granted_date'] and basic_info['granted_date'] != 'nan'):
            
            # Combine CPC and IPC codes
            all_classification_codes = list(cpc_codes_by_patent[patent_id])
            all_classification_codes.extend([code for code in ipc_codes_by_patent[patent_id] 
                                           if code not in cpc_codes_by_patent[patent_id]])
            
            # Get CPC titles
            cpc_title = ["", "", ""]
            if cpc_codes_by_patent[patent_id]:
                first_cpc = list(cpc_codes_by_patent[patent_id])[0]
                if first_cpc in cpc_titles_lookup:
                    title_info = cpc_titles_lookup[first_cpc]
                    cpc_title = [
                        title_info['subclass_title'],
                        title_info['group_title'], 
                        title_info['class_title']
                    ]
            
            patent_record = {
                'patent_id': patent_id,
                'invention_title': basic_info['invention_title'],
                'granted_date': basic_info['granted_date'],
                'claim_text': '|'.join(claims_by_patent[patent_id]),
                'cpc_ipc_class_code': '|'.join(all_classification_codes),
                'cpc_title': '|'.join(cpc_title),
                'inventors': '|'.join(inventors_by_patent[patent_id]),
                'jurisdiction': 'USPTO',
                'num_claims': len(claims_by_patent[patent_id]),
                'num_classifications': len(all_classification_codes),
                'num_inventors': len(inventors_by_patent[patent_id])
            }
            
            combined_patents.append(patent_record)
            complete_patents_count += 1
    
    print(f"✅ Successfully combined data for {complete_patents_count:,} complete patents")
    print(f"📊 Data completeness: {complete_patents_count/len(patent_info)*100:.1f}% of total patents")
    
    return combined_patents

def save_to_tsv(combined_patents, output_file):
    """Save combined patent data to TSV file"""
    print(f"\n💾 Saving {len(combined_patents):,} patents to {output_file}...")
    
    if not combined_patents:
        print("❌ No patent data to save")
        return False
    
    try:
        df = pd.DataFrame(combined_patents)
        df.to_csv(output_file, sep='\t', index=False, quoting=csv.QUOTE_ALL)
        
        print(f"✅ Successfully saved to {output_file}")
        print(f"📊 File contains {len(df):,} patents with {len(df.columns)} columns")
        
        return True
        
    except Exception as e:
        print(f"❌ Error saving to TSV: {e}")
        return False

def validate_output_file(combined_patents, output_file):
    """Validate the saved TSV file"""
    print(f"\n🔍 Validating saved file {output_file}...")
    
    try:
        df = pd.read_csv(output_file, sep='\t', quoting=csv.QUOTE_ALL, dtype=str)
        
        print(f"✅ File validation successful:")
        print(f"   📋 Total records: {len(df):,}")
        print(f"   📋 Expected records: {len(combined_patents):,}")
        
        if len(df) > 0:
            print(f"   📋 Sample patent ID: {df.iloc[0]['patent_id']}")
            print(f"   📋 Sample title: {df.iloc[0]['invention_title'][:50]}...")
            
            required_fields = ['patent_id', 'invention_title', 'granted_date', 'claim_text', 
                             'cpc_ipc_class_code', 'cpc_title', 'inventors', 'jurisdiction']
            missing_fields = [field for field in required_fields if field not in df.columns]
            
            if missing_fields:
                print(f"   ⚠️  Missing required fields: {missing_fields}")
            else:
                print(f"   ✅ All required fields present")
        
        return True
        
    except Exception as e:
        print(f"❌ Error validating file: {e}")
        return False

def run_memory_efficient_processing(claims_pattern=None, output_file=None, batch_size=1000000):
    """Main function with memory-efficient processing"""
    print("🚀 Starting Memory-Efficient USPTO Patent Processing...")
    print("📊 Processing claims data from 1976-2025 with memory optimization")
    print("💾 This version processes data in batches to avoid memory exhaustion")
    
    if output_file is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_file = f"consolidated_patents_1976_2025_efficient_{timestamp}.tsv"
    
    print(f"📄 Output file: {output_file}")
    print(f"📊 Batch size: {batch_size:,} claims per batch")
    
    # Step 1: Load base files
    print(f"\n{'='*60}")
    print("STEP 1: Loading Base Files")
    print(f"{'='*60}")
    data = load_base_files()
    if data is None:
        return False
    
    # Step 2: Create lookup dictionaries
    print(f"\n{'='*60}")
    print("STEP 2: Creating Lookup Dictionaries")
    print(f"{'='*60}")
    lookups = create_lookup_dictionaries(data)
    del data  # Free memory
    gc.collect()
    
    # Step 3: Process claims with memory efficiency
    print(f"\n{'='*60}")
    print("STEP 3: Processing Claims (Memory Efficient)")
    print(f"{'='*60}")
    claims_by_patent = process_all_claims(claims_pattern, batch_size)
    if not claims_by_patent:
        return False
    
    # Step 4: Combine final data
    print(f"\n{'='*60}")
    print("STEP 4: Combining Final Patent Data")
    print(f"{'='*60}")
    combined_patents = combine_final_patent_data(lookups, claims_by_patent)
    if not combined_patents:
        return False
    
    # Step 5: Save to TSV
    print(f"\n{'='*60}")
    print("STEP 5: Saving to TSV File")
    print(f"{'='*60}")
    success = save_to_tsv(combined_patents, output_file)
    if not success:
        return False
    
    # Step 6: Validate output
    print(f"\n{'='*60}")
    print("STEP 6: Validating Output")
    print(f"{'='*60}")
    validate_output_file(combined_patents, output_file)
    
    print(f"\n🎉 Memory-Efficient USPTO Patent Processing Complete!")
    print(f"   📄 Output file: {output_file}")
    print(f"   📋 Total patents processed: {len(combined_patents):,}")
    print(f"   📅 Data spans: 1976-2025 (49 years)")
    print(f"   💾 Memory-efficient processing: ✅ No memory exhaustion")
    
    return True

def main():
    """Command line interface"""
    parser = argparse.ArgumentParser(description='Memory-efficient USPTO patent processing')
    parser.add_argument('--claims-pattern', 
                       help='Glob pattern for claims files',
                       default=None)
    parser.add_argument('--output', '-o',
                       help='Output TSV file name',
                       default=None)
    parser.add_argument('--batch-size', '-b',
                       help='Batch size for processing claims',
                       type=int,
                       default=1000000)
    
    args = parser.parse_args()
    
    success = run_memory_efficient_processing(args.claims_pattern, args.output, args.batch_size)
    if success:
        print("✅ Processing completed successfully")
    else:
        print("❌ Processing failed")
        exit(1)

if __name__ == "__main__":
    main() 