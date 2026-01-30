import os
import pandas as pd
import numpy as np
import csv
import glob
from collections import defaultdict
from datetime import datetime
import re

def find_yearly_files(base_pattern, directory):
    """Find all files matching a pattern with different years"""
    pattern = os.path.join(directory, base_pattern)
    files = glob.glob(pattern)
    return sorted(files)

def load_tsv_file(filepath, required_columns=None):
    """Load TSV file with error handling"""
    try:
        print(f"📄 Loading {os.path.basename(filepath)}...")
        df = pd.read_csv(filepath, sep='\t', quoting=csv.QUOTE_ALL, dtype=str, low_memory=False)
        
        if required_columns:
            missing_cols = [col for col in required_columns if col not in df.columns]
            if missing_cols:
                print(f"⚠️  Missing columns in {filepath}: {missing_cols}")
                return None
        
        print(f"   ✅ Loaded {len(df)} rows, {len(df.columns)} columns")
        return df
    except Exception as e:
        print(f"❌ Error loading {filepath}: {e}")
        return None

def process_application_data(directory):
    """Process g_application.tsv"""
    filepath = os.path.join(directory, 'g_application.tsv')
    df = load_tsv_file(filepath, ['patent_id', 'filing_date', 'application_id'])
    if df is None:
        return {}
    
    result = {}
    for _, row in df.iterrows():
        patent_id = str(row['patent_id'])
        result[patent_id] = {
            'filing_date': str(row.get('filing_date', '')),
            'application_id': str(row.get('application_id', ''))
        }
    return result

def process_summary_data(directory):
    """Process g_brf_sum_text_*.tsv files"""
    pattern = 'g_brf_sum_text_*.tsv'
    files = find_yearly_files(pattern, directory)
    
    result = {}
    for filepath in files:
        df = load_tsv_file(filepath, ['patent_id', 'summary_text'])
        if df is None:
            continue
            
        for _, row in df.iterrows():
            patent_id = str(row['patent_id'])
            summary_text = str(row.get('summary_text', '')).strip()
            if summary_text and summary_text != 'nan':
                result[patent_id] = summary_text
    
    return result

def process_claims_data(directory):
    """Process g_claims_*.tsv files"""
    pattern = 'g_claims_*.tsv'
    files = find_yearly_files(pattern, directory)
    
    claims_by_patent = defaultdict(list)
    for filepath in files:
        df = load_tsv_file(filepath, ['patent_id', 'claim_text', 'claim_sequence'])
        if df is None:
            continue
            
        for _, row in df.iterrows():
            patent_id = str(row['patent_id'])
            claim_text = str(row.get('claim_text', '')).strip()
            claim_sequence = row.get('claim_sequence', '')
            
            if claim_text and claim_text != 'nan':
                try:
                    sequence = int(claim_sequence) if claim_sequence != '' and claim_sequence != 'nan' else 0
                    claims_by_patent[patent_id].append((sequence, claim_text))
                except (ValueError, TypeError):
                    claims_by_patent[patent_id].append((0, claim_text))
    
    # Sort claims by sequence and return as arrays
    result = {}
    for patent_id, claims in claims_by_patent.items():
        sorted_claims = sorted(claims, key=lambda x: x[0])
        result[patent_id] = [claim[1] for claim in sorted_claims]
    
    return result

def process_cpc_data(directory):
    """Process g_cpc_current.tsv"""
    filepath = os.path.join(directory, 'g_cpc_current.tsv')
    df = load_tsv_file(filepath, ['patent_id', 'cpc_group', 'cpc_sequence'])
    if df is None:
        return {}
    
    cpc_by_patent = defaultdict(list)
    for _, row in df.iterrows():
        patent_id = str(row['patent_id'])
        cpc_group = str(row.get('cpc_group', '')).strip()
        cpc_sequence = row.get('cpc_sequence', '')
        
        if cpc_group and cpc_group != 'nan':
            try:
                sequence = int(cpc_sequence) if cpc_sequence != '' and cpc_sequence != 'nan' else 0
                cpc_by_patent[patent_id].append((sequence, cpc_group))
            except (ValueError, TypeError):
                cpc_by_patent[patent_id].append((0, cpc_group))
    
    # Sort CPC codes by sequence and return as arrays
    result = {}
    for patent_id, cpc_codes in cpc_by_patent.items():
        sorted_codes = sorted(cpc_codes, key=lambda x: x[0])
        result[patent_id] = [code[1] for code in sorted_codes]
    
    return result

def process_detail_desc_data(directory):
    """Process g_detail_desc_text_*.tsv files"""
    pattern = 'g_detail_desc_text_*.tsv'
    files = find_yearly_files(pattern, directory)
    
    result = {}
    for filepath in files:
        df = load_tsv_file(filepath, ['patent_id', 'description_text'])
        if df is None:
            continue
            
        for _, row in df.iterrows():
            patent_id = str(row['patent_id'])
            desc_text = str(row.get('description_text', '')).strip()
            if desc_text and desc_text != 'nan':
                result[patent_id] = desc_text
    
    return result

def process_draw_desc_data(directory):
    """Process g_draw_desc_text_*.tsv files"""
    pattern = 'g_draw_desc_text_*.tsv'
    files = find_yearly_files(pattern, directory)
    
    draw_desc_by_patent = defaultdict(list)
    for filepath in files:
        df = load_tsv_file(filepath, ['patent_id', 'draw_desc_text', 'draw_desc_sequence'])
        if df is None:
            continue
            
        for _, row in df.iterrows():
            patent_id = str(row['patent_id'])
            draw_desc_text = str(row.get('draw_desc_text', '')).strip()
            draw_desc_sequence = row.get('draw_desc_sequence', '')
            
            if draw_desc_text and draw_desc_text != 'nan':
                try:
                    sequence = int(draw_desc_sequence) if draw_desc_sequence != '' and draw_desc_sequence != 'nan' else 1
                    draw_desc_by_patent[patent_id].append((sequence, draw_desc_text))
                except (ValueError, TypeError):
                    draw_desc_by_patent[patent_id].append((1, draw_desc_text))
    
    # Sort drawing descriptions by sequence and return as arrays
    result = {}
    for patent_id, draw_descs in draw_desc_by_patent.items():
        sorted_descs = sorted(draw_descs, key=lambda x: x[0])
        result[patent_id] = [desc[1] for desc in sorted_descs]
    
    return result

def process_foreign_priority_data(directory):
    """Process g_foreign_priority.tsv"""
    filepath = os.path.join(directory, 'g_foreign_priority.tsv')
    df = load_tsv_file(filepath, ['patent_id', 'priority_claim_sequence', 'filing_date', 'foreign_country_filed', 'foreign_application_id'])
    if df is None:
        return {}
    
    priority_by_patent = defaultdict(list)
    for _, row in df.iterrows():
        patent_id = str(row['patent_id'])
        priority_claim_sequence = row.get('priority_claim_sequence', '')
        priority_claim_filing = str(row.get('filing_date', '')).strip()
        foreign_country_filed = str(row.get('foreign_country_filed', '')).strip()
        foreign_application_id = str(row.get('foreign_application_id', '')).strip()
        
        if any([priority_claim_filing != 'nan', foreign_country_filed != 'nan', foreign_application_id != 'nan']):
            try:
                sequence = int(priority_claim_sequence) if priority_claim_sequence != '' and priority_claim_sequence != 'nan' else 0
                priority_by_patent[patent_id].append((sequence, {
                    'priority_claim_sequence': sequence,
                    'priority_claim_filing': priority_claim_filing if priority_claim_filing != 'nan' else '',
                    'foreign_country_filed': foreign_country_filed if foreign_country_filed != 'nan' else '',
                    'foreign_application_id': foreign_application_id if foreign_application_id != 'nan' else ''
                }))
            except (ValueError, TypeError):
                priority_by_patent[patent_id].append((0, {
                    'priority_claim_sequence': 0,
                    'priority_claim_filing': priority_claim_filing if priority_claim_filing != 'nan' else '',
                    'foreign_country_filed': foreign_country_filed if foreign_country_filed != 'nan' else '',
                    'foreign_application_id': foreign_application_id if foreign_application_id != 'nan' else ''
                }))
    
    # Sort by priority_claim_sequence and return as arrays
    result = {}
    for patent_id, priorities in priority_by_patent.items():
        sorted_priorities = sorted(priorities, key=lambda x: x[0])
        result[patent_id] = [priority[1] for priority in sorted_priorities]
    
    return result

def process_inventor_data(directory):
    """Process g_inventor_disambiguated.tsv"""
    filepath = os.path.join(directory, 'g_inventor_disambiguated.tsv')
    df = load_tsv_file(filepath, ['patent_id', 'inventor_id', 'disambig_inventor_name_first', 'disambig_inventor_name_last', 'inventor_sequence'])
    if df is None:
        return {}
    
    inventors_by_patent = defaultdict(list)
    for _, row in df.iterrows():
        patent_id = str(row['patent_id'])
        inventor_id = str(row.get('inventor_id', '')).strip()
        first_name = str(row.get('disambig_inventor_name_first', '')).strip()
        last_name = str(row.get('disambig_inventor_name_last', '')).strip()
        inventor_sequence = row.get('inventor_sequence', '')
        
        if inventor_id and inventor_id != 'nan':
            inventor_string = f"{inventor_id}-{first_name}-{last_name}"
            try:
                sequence = int(inventor_sequence) if inventor_sequence != '' and inventor_sequence != 'nan' else 0
                inventors_by_patent[patent_id].append((sequence, inventor_string))
            except (ValueError, TypeError):
                inventors_by_patent[patent_id].append((0, inventor_string))
    
    # Sort inventors by sequence and return as arrays
    result = {}
    for patent_id, inventors in inventors_by_patent.items():
        sorted_inventors = sorted(inventors, key=lambda x: x[0])
        result[patent_id] = [inventor[1] for inventor in sorted_inventors]
    
    return result

def process_ipc_data(directory):
    """Process g_ipc_at_issue.tsv"""
    filepath = os.path.join(directory, 'g_ipc_at_issue.tsv')
    df = load_tsv_file(filepath, ['patent_id', 'section', 'ipc_class', 'subclass', 'main_group', 'subgroup', 'ipc_sequence'])
    if df is None:
        return {}
    
    ipc_by_patent = defaultdict(list)
    for _, row in df.iterrows():
        patent_id = str(row['patent_id'])
        section = str(row.get('section', '')).strip()
        ipc_class = str(row.get('ipc_class', '')).strip()
        subclass = str(row.get('subclass', '')).strip()
        main_group = str(row.get('main_group', '')).strip()
        subgroup = str(row.get('subgroup', '')).strip()
        ipc_sequence = row.get('ipc_sequence', '')
        
        # Concatenate IPC components
        if all(comp not in ['', 'nan'] for comp in [section, ipc_class, subclass, main_group]):
            # Add slash if subgroup doesn't start with '/'
            if subgroup and subgroup != 'nan' and not subgroup.startswith('/'):
                subgroup = '/' + subgroup
            elif subgroup == 'nan':
                subgroup = ''
            
            ipc_group = f"{section}{ipc_class}{subclass}{main_group}{subgroup}"
            
            try:
                sequence = int(ipc_sequence) if ipc_sequence != '' and ipc_sequence != 'nan' else 0
                ipc_by_patent[patent_id].append((sequence, ipc_group))
            except (ValueError, TypeError):
                ipc_by_patent[patent_id].append((0, ipc_group))
    
    # Sort IPC codes by sequence and return as arrays
    result = {}
    for patent_id, ipc_codes in ipc_by_patent.items():
        sorted_codes = sorted(ipc_codes, key=lambda x: x[0])
        result[patent_id] = [code[1] for code in sorted_codes]
    
    return result

def process_abstract_data(directory):
    """Process g_patent_abstract.tsv"""
    filepath = os.path.join(directory, 'g_patent_abstract.tsv')
    df = load_tsv_file(filepath, ['patent_id', 'patent_abstract'])
    if df is None:
        return {}
    
    result = {}
    for _, row in df.iterrows():
        patent_id = str(row['patent_id'])
        abstract = str(row.get('patent_abstract', '')).strip()
        if abstract and abstract != 'nan':
            result[patent_id] = abstract
    
    return result

def process_patent_data(directory):
    """Process g_patent.tsv"""
    filepath = os.path.join(directory, 'g_patent.tsv')
    df = load_tsv_file(filepath, ['patent_id', 'patent_type', 'patent_date', 'patent_title', 'withdrawn'])
    if df is None:
        return {}
    
    result = {}
    for _, row in df.iterrows():
        patent_id = str(row['patent_id'])
        result[patent_id] = {
            'patent_type': str(row.get('patent_type', '')),
            'patent_date': str(row.get('patent_date', '')),
            'patent_title': str(row.get('patent_title', '')),
            'withdrawn': str(row.get('withdrawn', ''))
        }
    
    return result

def process_rel_app_data(directory):
    """Process g_rel_app_text.tsv"""
    filepath = os.path.join(directory, 'g_rel_app_text.tsv')
    df = load_tsv_file(filepath, ['patent_id', 'rel_app_text'])
    if df is None:
        return {}
    
    result = {}
    for _, row in df.iterrows():
        patent_id = str(row['patent_id'])
        rel_app_text = str(row.get('rel_app_text', '')).strip()
        if rel_app_text and rel_app_text != 'nan':
            result[patent_id] = rel_app_text
    
    return result

def array_to_string(arr):
    """Convert array to pipe-separated string for TSV storage"""
    if not arr:
        return ''
    return '|'.join(str(item) for item in arr)

def dict_array_to_string(dict_arr):
    """Convert array of dictionaries to string for TSV storage"""
    if not dict_arr:
        return ''
    result = []
    for item in dict_arr:
        if isinstance(item, dict):
            parts = [f"{k}:{v}" for k, v in item.items()]
            result.append(';'.join(parts))
        else:
            result.append(str(item))
    return '|'.join(result)

def consolidate_patents(tsv_directory, output_filename):
    """Main function to consolidate all patent data"""
    print("🚀 Starting patent data consolidation...")
    print(f"📁 Source directory: {tsv_directory}")
    print(f"📄 Output file: {output_filename}")
    
    # Process all data sources
    print("\n📊 Processing data sources...")
    application_data = process_application_data(tsv_directory)
    summary_data = process_summary_data(tsv_directory)
    claims_data = process_claims_data(tsv_directory)
    cpc_data = process_cpc_data(tsv_directory)
    detail_desc_data = process_detail_desc_data(tsv_directory)
    draw_desc_data = process_draw_desc_data(tsv_directory)
    foreign_priority_data = process_foreign_priority_data(tsv_directory)
    inventor_data = process_inventor_data(tsv_directory)
    ipc_data = process_ipc_data(tsv_directory)
    abstract_data = process_abstract_data(tsv_directory)
    patent_data = process_patent_data(tsv_directory)
    rel_app_data = process_rel_app_data(tsv_directory)
    
    # Get all unique patent IDs
    all_patent_ids = set()
    for data_dict in [application_data, summary_data, claims_data, cpc_data, detail_desc_data,
                      draw_desc_data, foreign_priority_data, inventor_data, ipc_data,
                      abstract_data, patent_data, rel_app_data]:
        all_patent_ids.update(data_dict.keys())
    
    print(f"\n📊 Found {len(all_patent_ids)} unique patent IDs")
    
    # Consolidate data
    print("🔄 Consolidating data...")
    consolidated_data = []
    
    required_fields = [
        'summary_text',
        'claim_text',
        'description_text',
        'draw_desc_text',
        'rel_app_text'
    ]
    
    for i, patent_id in enumerate(sorted(all_patent_ids)):
        # Get basic patent info
        basic_info = patent_data.get(patent_id, {})
        app_info = application_data.get(patent_id, {})
        
        consolidated_record = {
            'patent_id': patent_id,
            'patent_type': basic_info.get('patent_type', ''),
            'patent_date': basic_info.get('patent_date', ''),
            'patent_title': basic_info.get('patent_title', ''),
            'withdrawn': basic_info.get('withdrawn', ''),
            'filing_date': app_info.get('filing_date', ''),
            'application_id': app_info.get('application_id', ''),
            'summary_text': summary_data.get(patent_id, ''),
            'claim_text': array_to_string(claims_data.get(patent_id, [])),
            'cpc_group': array_to_string(cpc_data.get(patent_id, [])),
            'description_text': detail_desc_data.get(patent_id, ''),
            'draw_desc_text': array_to_string(draw_desc_data.get(patent_id, [])),
            'foreign_priority': dict_array_to_string(foreign_priority_data.get(patent_id, [])),
            'inventor': array_to_string(inventor_data.get(patent_id, [])),
            'ipc_group': array_to_string(ipc_data.get(patent_id, [])),
            'patent_abstract': abstract_data.get(patent_id, ''),
            'rel_app_text': rel_app_data.get(patent_id, '')
        }
        
        # Only include if all required fields are non-empty
        if all(consolidated_record[field] for field in required_fields):
            consolidated_data.append(consolidated_record)
        
        # Progress reporting
        if (i + 1) % 10000 == 0:
            print(f"   📊 Processed {i + 1}/{len(all_patent_ids)} patents...")
    
    # Create DataFrame and save to TSV
    print("💾 Saving consolidated data...")
    df = pd.DataFrame(consolidated_data)
    
    # Save to TSV with proper quoting
    df.to_csv(output_filename, sep='\t', index=False, quoting=csv.QUOTE_ALL)
    
    print(f"✅ Consolidation complete!")
    print(f"📊 Total records: {len(consolidated_data)}")
    print(f"📄 Output file: {output_filename}")
    print(f"💾 File size: {os.path.getsize(output_filename) / (1024*1024):.1f} MB")

if __name__ == "__main__":
    # Configuration
    TSV_DIRECTORY = "TSVPatents"
    OUTPUT_FILENAME = f"consolidated_patents_{datetime.now().strftime('%Y%m%d_%H%M%S')}.tsv"
    
    # Validate directory exists
    if not os.path.exists(TSV_DIRECTORY):
        print(f"❌ Directory not found: {TSV_DIRECTORY}")
        exit(1)
    
    # Run consolidation
    consolidate_patents(TSV_DIRECTORY, OUTPUT_FILENAME) 