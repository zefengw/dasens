import os
import pandas as pd
import csv
from collections import defaultdict
import glob
import argparse
from datetime import datetime
import gc

def find_existing_batch_files(output_prefix):
    """Find existing batch files and determine what's already been processed"""
    print("🔍 Checking for existing batch files...")
    
    pattern = f"{output_prefix}_batch_*.tsv"
    existing_files = glob.glob(pattern)
    existing_files.sort()
    
    if existing_files:
        print(f"📁 Found {len(existing_files)} existing batch files:")
        total_existing_patents = 0
        
        for batch_file in existing_files:
            try:
                # Count rows without loading full file
                with open(batch_file, 'r') as f:
                    row_count = sum(1 for line in f) - 1  # Subtract header
                total_existing_patents += row_count
                print(f"   - {batch_file}: {row_count:,} patents")
            except Exception as e:
                print(f"   ⚠️  Could not read {batch_file}: {e}")
        
        print(f"   ✅ Total patents in existing batches: {total_existing_patents:,}")
        return existing_files, total_existing_patents
    else:
        print("   📄 No existing batch files found")
        return [], 0

def stream_combine_batch_files(batch_files, final_output_file):
    """Combine batch files using streaming to avoid memory issues"""
    print(f"\n🔄 Stream-combining {len(batch_files)} batch files...")
    print("💾 Using streaming approach to avoid memory exhaustion")
    
    if not batch_files:
        print("❌ No batch files to combine")
        return False
    
    try:
        total_rows_written = 0
        header_written = False
        
        # Open final output file for writing
        with open(final_output_file, 'w', newline='', encoding='utf-8') as outfile:
            writer = None
            
            for i, batch_file in enumerate(batch_files, 1):
                print(f"   📄 Processing batch {i}/{len(batch_files)}: {batch_file}")
                
                # Read batch file in chunks to manage memory
                chunk_size = 50000  # Smaller chunks for streaming
                
                for chunk_num, chunk in enumerate(pd.read_csv(batch_file, sep='\t', 
                                                            quoting=csv.QUOTE_ALL, 
                                                            dtype=str, 
                                                            chunksize=chunk_size)):
                    
                    # Write header only once
                    if not header_written:
                        writer = csv.DictWriter(outfile, fieldnames=chunk.columns, 
                                              delimiter='\t', quoting=csv.QUOTE_ALL)
                        writer.writeheader()
                        header_written = True
                    
                    # Write chunk data
                    for _, row in chunk.iterrows():
                        writer.writerow(row.to_dict())
                        total_rows_written += 1
                    
                    # Progress for large batches
                    if chunk_num > 0 and chunk_num % 10 == 0:
                        print(f"     📊 Processed {chunk_num * chunk_size:,} rows from batch {i}")
                    
                    # Clear chunk from memory
                    del chunk
                    gc.collect()
                
                print(f"   ✅ Completed batch {i}: {total_rows_written:,} total rows written")
        
        print(f"✅ Successfully combined {total_rows_written:,} patents into {final_output_file}")
        print(f"📊 Final file size: {os.path.getsize(final_output_file) / 1024 / 1024:.1f} MB")
        
        return True
        
    except Exception as e:
        print(f"❌ Error during stream combination: {e}")
        return False

def validate_and_cleanup_batch_files(batch_files, final_output_file, expected_count):
    """Validate final file and optionally clean up batch files"""
    print(f"\n🔍 Validating final combined file...")
    
    try:
        # Count rows in final file without loading everything
        print(f"   📊 Counting rows in {final_output_file}...")
        with open(final_output_file, 'r') as f:
            final_row_count = sum(1 for line in f) - 1  # Subtract header
        
        print(f"✅ Validation results:")
        print(f"   📋 Final file rows: {final_row_count:,}")
        print(f"   📋 Expected rows: {expected_count:,}")
        print(f"   📋 Match: {'✅ Yes' if final_row_count == expected_count else '❌ No'}")
        
        if final_row_count == expected_count:
            # Optionally clean up batch files
            print(f"\n🗑️  Clean up batch files? (Recommended after successful combination)")
            print(f"   📁 Batch files to remove: {len(batch_files)}")
            
            # For safety, let's not auto-delete and just report
            print(f"   💡 To clean up manually, run:")
            for batch_file in batch_files:
                print(f"   rm \"{batch_file}\"")
        
        return final_row_count == expected_count
        
    except Exception as e:
        print(f"❌ Error validating final file: {e}")
        return False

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

def run_resume_and_combine(output_file=None):
    """Main function to resume processing and combine batches"""
    print("🚀 USPTO Resume and Combine Processing...")
    print("📊 This script will resume from existing batches and combine them")
    print("💾 Uses streaming combination to avoid memory exhaustion")
    
    if output_file is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_file = f"consolidated_patents_1976_2025_final_{timestamp}.tsv"
    
    # Extract prefix for batch files (assume same pattern as before)
    output_prefix = output_file.replace('_final_', '_batch_').replace('.tsv', '').replace(f'_{datetime.now().strftime("%Y%m%d_%H%M%S")}', '_20250710_171538')
    
    print(f"📄 Final output file: {output_file}")
    print(f"🔍 Looking for batch files with prefix: {output_prefix}")
    
    # Step 1: Find existing batch files
    print(f"\n{'='*60}")
    print("STEP 1: Finding Existing Batch Files")
    print(f"{'='*60}")
    
    existing_files, existing_count = find_existing_batch_files(output_prefix)
    
    if not existing_files:
        print("❌ No existing batch files found. Please run the batch processing script first.")
        return False
    
    # Step 2: Stream-combine all batch files
    print(f"\n{'='*60}")
    print("STEP 2: Stream-Combining Batch Files")
    print(f"{'='*60}")
    
    success = stream_combine_batch_files(existing_files, output_file)
    if not success:
        print("❌ Failed to combine batch files")
        return False
    
    # Step 3: Validate final output
    print(f"\n{'='*60}")
    print("STEP 3: Validating Final Output")
    print(f"{'='*60}")
    
    validation_success = validate_and_cleanup_batch_files(existing_files, output_file, existing_count)
    
    if validation_success:
        print(f"\n🎉 Resume and Combine Processing Complete!")
        print(f"   📄 Final output file: {output_file}")
        print(f"   📋 Total patents: {existing_count:,}")
        print(f"   📅 Data spans: 1976-2025 (49 years)")
        print(f"   💾 Stream combination: ✅ No memory exhaustion")
        print(f"   📦 Combined from {len(existing_files)} batch files")
    else:
        print(f"\n⚠️  Combination completed but validation failed")
        print(f"   📄 Output file: {output_file}")
        print(f"   💡 Please manually verify the file contents")
    
    return validation_success

def main():
    """Command line interface"""
    parser = argparse.ArgumentParser(description='Resume and combine USPTO patent batch files')
    parser.add_argument('--output', '-o',
                       help='Final output TSV file name',
                       default=None)
    
    args = parser.parse_args()
    
    success = run_resume_and_combine(args.output)
    if success:
        print("✅ Processing completed successfully")
    else:
        print("❌ Processing failed")
        exit(1)

if __name__ == "__main__":
    main() 