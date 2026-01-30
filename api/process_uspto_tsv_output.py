import os
import pandas as pd
import csv
from collections import defaultdict
import glob
import argparse
from datetime import datetime
import gc  # For garbage collection

def load_tsv_files(claims_pattern=None):
    """Load all required TSV files, with optional claims pattern for multiple years"""
    print("📁 Loading TSV files...")
    
    # Base files (single files)
    base_files = {
        'patents': 'TSVPatents/g_patent.tsv',
        'cpc_current': 'TSVPatents/g_cpc_current.tsv',
        'ipc_at_issue': 'TSVPatents/g_ipc_at_issue.tsv',
        'cpc_titles': 'TSVPatents/g_cpc_title.tsv',
        'inventors': 'TSVPatents/g_inventor_disambiguated.tsv'
    }
    
    data = {}
    
    # Load base files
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
    
    # Load claims files (potentially multiple years)
    claims_files = []
    if claims_pattern:
        # Use provided pattern
        claims_files = glob.glob(claims_pattern)
        if not claims_files:
            print(f"❌ No claims files found matching pattern: {claims_pattern}")
            return None
    else:
        # Default: look for all g_claims files
        claims_files = glob.glob('TSVPatents/g_claims_*.tsv')
        if not claims_files:
            # Fallback to 2025 file
            claims_files = ['TSVPatents/g_claims_2025.tsv']
    
    # Sort files by year for better progress tracking
    claims_files.sort()
    
    print(f"📄 Found {len(claims_files)} claims file(s) spanning {len(claims_files)} years:")
    # Show first few and last few files
    if len(claims_files) <= 10:
        for file in claims_files:
            print(f"   - {file}")
    else:
        for file in claims_files[:3]:
            print(f"   - {file}")
        print(f"   - ... ({len(claims_files) - 6} more files) ...")
        for file in claims_files[-3:]:
            print(f"   - {file}")
    
    # Load and combine all claims files with memory optimization
    print(f"\n🔄 Loading and combining claims data from {len(claims_files)} files...")
    print("   ⚠️  This may take several minutes due to the large dataset size...")
    
    all_claims_dfs = []
    total_claims_loaded = 0
    
    for i, claims_file in enumerate(claims_files, 1):
        if not os.path.exists(claims_file):
            print(f"⚠️  Claims file not found: {claims_file}")
            continue
        
        # Extract year from filename for progress reporting
        year = claims_file.split('_')[-1].replace('.tsv', '')
        
        print(f"📄 Loading claims from {year} ({i}/{len(claims_files)})...")
        try:
            # Use chunksize for very large files to manage memory
            file_size_mb = os.path.getsize(claims_file) / (1024 * 1024)
            
            if file_size_mb > 1000:  # Files larger than 1GB
                print(f"   📊 Large file detected ({file_size_mb:.1f}MB) - using chunked loading...")
                chunks = []
                for chunk in pd.read_csv(claims_file, sep='\t', quoting=csv.QUOTE_ALL, 
                                       dtype=str, chunksize=50000):
                    chunks.append(chunk)
                claims_df = pd.concat(chunks, ignore_index=True)
                del chunks  # Free memory
            else:
                claims_df = pd.read_csv(claims_file, sep='\t', quoting=csv.QUOTE_ALL, dtype=str)
            
            all_claims_dfs.append(claims_df)
            total_claims_loaded += len(claims_df)
            print(f"   ✅ Loaded {len(claims_df):,} claims (Total so far: {total_claims_loaded:,})")
            
            # Force garbage collection for large datasets
            if i % 10 == 0:
                gc.collect()
                
        except Exception as e:
            print(f"❌ Error loading {claims_file}: {e}")
            continue
    
    if not all_claims_dfs:
        print("❌ No claims data loaded")
        return None
    
    # Combine all claims DataFrames
    print(f"\n🔄 Combining {len(all_claims_dfs)} claims DataFrames...")
    print("   ⚠️  This may take a few minutes for large datasets...")
    
    combined_claims = pd.concat(all_claims_dfs, ignore_index=True)
    
    # Clear individual DataFrames from memory
    del all_claims_dfs
    gc.collect()
    
    print(f"   ✅ Combined total: {len(combined_claims):,} claims")
    
    # Remove duplicates based on patent_id and claim_sequence
    print(f"🔄 Removing duplicate claims...")
    initial_count = len(combined_claims)
    combined_claims = combined_claims.drop_duplicates(subset=['patent_id', 'claim_sequence'], keep='first')
    final_count = len(combined_claims)
    print(f"   ✅ Removed {initial_count - final_count:,} duplicate claims")
    print(f"   ✅ Final unique claims count: {final_count:,}")
    
    data['claims'] = combined_claims
    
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
    cpc_titles_df = data['cpc_titles']
    inventors_df = data['inventors']
    
    print(f"📊 Dataset size overview:")
    print(f"   - Patents: {len(patents_df):,}")
    print(f"   - Claims: {len(claims_df):,}")
    print(f"   - CPC codes: {len(cpc_current_df):,}")
    print(f"   - IPC codes: {len(ipc_at_issue_df):,}")
    print(f"   - Inventors: {len(inventors_df):,}")
    
    # Create lookup dictionaries for efficiency
    print("🔍 Creating lookup dictionaries...")
    
    # Patent basic info
    patent_info = {}
    print("   - Processing patent basic info...")
    for _, row in patents_df.iterrows():
        patent_id = str(row['patent_id'])
        patent_info[patent_id] = {
            'invention_title': str(row.get('patent_title', '')),
            'granted_date': str(row.get('patent_date', ''))
        }
    
    # Claims grouped by patent
    claims_by_patent = defaultdict(list)
    print("   - Processing claims by patent...")
    processed_claims = 0
    for _, row in claims_df.iterrows():
        patent_id = str(row['patent_id'])
        claim_text = str(row.get('claim_text', '')).strip()
        if claim_text and claim_text != 'nan' and len(claim_text) > 20:
            claims_by_patent[patent_id].append(claim_text)
        
        processed_claims += 1
        if processed_claims % 500000 == 0:
            print(f"     📊 Processed {processed_claims:,} claims...")
    
    print(f"     ✅ Found claims for {len(claims_by_patent):,} patents")
    
    # CPC codes grouped by patent
    cpc_codes_by_patent = defaultdict(set)
    print("   - Processing CPC codes by patent...")
    for _, row in cpc_current_df.iterrows():
        patent_id = str(row['patent_id'])
        cpc_group = str(row.get('cpc_group', '')).strip()
        if cpc_group and cpc_group != 'nan':
            cpc_codes_by_patent[patent_id].add(cpc_group)
    
    # IPC codes grouped by patent
    ipc_codes_by_patent = defaultdict(set)
    print("   - Processing IPC codes by patent...")
    for _, row in ipc_at_issue_df.iterrows():
        patent_id = str(row['patent_id'])
        ipc_code = combine_ipc_code(row)
        if ipc_code:
            ipc_codes_by_patent[patent_id].add(ipc_code)
    
    # CPC titles lookup
    cpc_titles_lookup = {}
    print("   - Processing CPC titles...")
    for _, row in cpc_titles_df.iterrows():
        cpc_group = str(row.get('cpc_group', '')).strip()
        if cpc_group and cpc_group != 'nan':
            cpc_titles_lookup[cpc_group] = {
                'subclass_title': str(row.get('cpc_subclass_title', '')).strip(),
                'group_title': str(row.get('cpc_group_title', '')).strip(),
                'class_title': str(row.get('cpc_class_title', '')).strip()
            }
    
    # Inventors grouped by patent
    inventors_by_patent = defaultdict(list)
    print("   - Processing inventors by patent...")
    for _, row in inventors_df.iterrows():
        patent_id = str(row['patent_id'])
        first_name = str(row.get('disambig_inventor_name_first', '')).strip()
        last_name = str(row.get('disambig_inventor_name_last', '')).strip()
        if first_name and last_name and first_name != 'nan' and last_name != 'nan':
            full_name = f"{first_name} {last_name}"
            inventors_by_patent[patent_id].append(full_name)
    
    print(f"📊 Processing {len(patent_info):,} patents...")
    
    # Combine all data
    combined_patents = []
    complete_patents_count = 0
    processed_patents = 0
    
    for patent_id, basic_info in patent_info.items():
        processed_patents += 1
        
        # Progress reporting for large datasets
        if processed_patents % 100000 == 0:
            print(f"   📊 Processed {processed_patents:,}/{len(patent_info):,} patents... "
                  f"({complete_patents_count:,} complete)")
        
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
            
            # Get CPC titles for the first CPC code (if available)
            cpc_title = ["", "", ""]  # Default empty array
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
                'claim_text': '|'.join(claims_by_patent[patent_id]),  # Join claims with |
                'cpc_ipc_class_code': '|'.join(all_classification_codes),  # Join codes with |
                'cpc_title': '|'.join(cpc_title),  # Join titles with |
                'inventors': '|'.join(inventors_by_patent[patent_id]),  # Join inventors with |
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
    print(f"\n💾 Saving {len(combined_patents)} patents to {output_file}...")
    
    if not combined_patents:
        print("❌ No patent data to save")
        return False
    
    try:
        # Convert to DataFrame
        df = pd.DataFrame(combined_patents)
        
        # Save to TSV
        df.to_csv(output_file, sep='\t', index=False, quoting=csv.QUOTE_ALL)
        
        print(f"✅ Successfully saved to {output_file}")
        print(f"📊 File contains {len(df)} patents with {len(df.columns)} columns:")
        for col in df.columns:
            print(f"   - {col}")
        
        return True
        
    except Exception as e:
        print(f"❌ Error saving to TSV: {e}")
        return False

def validate_output_file(combined_patents, output_file):
    """Validate the saved TSV file"""
    print(f"\n🔍 Validating saved file {output_file}...")
    
    try:
        # Read back the saved file
        df = pd.read_csv(output_file, sep='\t', quoting=csv.QUOTE_ALL, dtype=str)
        
        print(f"✅ File validation successful:")
        print(f"   📋 Total records: {len(df)}")
        print(f"   📋 Total columns: {len(df.columns)}")
        print(f"   📋 Expected records: {len(combined_patents)}")
        
        # Sample a few records
        if len(df) > 0:
            print(f"   📋 Sample patent ID: {df.iloc[0]['patent_id']}")
            print(f"   📋 Sample title: {df.iloc[0]['invention_title'][:50]}...")
            
            # Check for required fields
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

def run_uspto_tsv_processing(claims_pattern=None, output_file=None):
    """Main function to process USPTO patent data and output to TSV"""
    print("🚀 Starting USPTO patent data processing for TSV output...")
    print("📊 This script will process claims data from 1976-2025 (49 years)")
    print("⚠️  Processing large datasets may take 30-60 minutes depending on your system")
    
    # Set default output file if not provided
    if output_file is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_file = f"consolidated_patents_1976_2025_{timestamp}.tsv"
    
    print(f"📄 Output file: {output_file}")
    
    # Step 1: Load all TSV files (including multi-year claims)
    print(f"\n{'='*60}")
    print("STEP 1: Loading TSV Files")
    print(f"{'='*60}")
    data = load_tsv_files(claims_pattern)
    if data is None:
        print("❌ Failed to load TSV files. Exiting.")
        return False
    
    # Step 2: Process and combine patent data
    print(f"\n{'='*60}")
    print("STEP 2: Processing and Combining Patent Data")
    print(f"{'='*60}")
    combined_patents = process_patent_data(data)
    if not combined_patents:
        print("❌ No complete patent data found. Exiting.")
        return False
    
    # Step 3: Save to TSV file
    print(f"\n{'='*60}")
    print("STEP 3: Saving to TSV File")
    print(f"{'='*60}")
    success = save_to_tsv(combined_patents, output_file)
    if not success:
        print("❌ Failed to save TSV file. Exiting.")
        return False
    
    # Step 4: Validate the output
    print(f"\n{'='*60}")
    print("STEP 4: Validating Output")
    print(f"{'='*60}")
    validate_output_file(combined_patents, output_file)
    
    print(f"\n🎉 USPTO Patent TSV Processing Complete!")
    print(f"   📄 Output file: {output_file}")
    print(f"   📋 Total patents processed: {len(combined_patents):,}")
    print(f"   📅 Data spans: 1976-2025 (49 years)")
    print(f"   📋 Each patent record includes all 8 required fields:")
    print(f"      1. patent_id")
    print(f"      2. invention_title")
    print(f"      3. granted_date") 
    print(f"      4. claim_text (pipe-separated)")
    print(f"      5. cpc_ipc_class_code (pipe-separated)")
    print(f"      6. cpc_title (pipe-separated: subclass|group|class)")
    print(f"      7. inventors (pipe-separated)")
    print(f"      8. jurisdiction (USPTO)")
    print(f"   💡 Arrays are stored as pipe-separated values for TSV compatibility")
    
    return True

def main():
    """Command line interface"""
    parser = argparse.ArgumentParser(description='Process USPTO patent data and output to TSV')
    parser.add_argument('--claims-pattern', 
                       help='Glob pattern for claims files (e.g., "TSVPatents/g_claims_*.tsv")',
                       default=None)
    parser.add_argument('--output', '-o',
                       help='Output TSV file name',
                       default=None)
    
    args = parser.parse_args()
    
    success = run_uspto_tsv_processing(args.claims_pattern, args.output)
    if success:
        print("✅ Processing completed successfully")
    else:
        print("❌ Processing failed")
        exit(1)

if __name__ == "__main__":
    main() 