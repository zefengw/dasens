#!/usr/bin/env python3
"""
Patent PDF Text Extraction Script
This script processes all PDF files in patent directories and extracts text content.
"""

import os
import sys
from pathlib import Path
import json
from datetime import datetime
import traceback

def install_requirements():
    """Install required packages if not already installed."""
    import subprocess
    
    packages = [
        'pypdf',
        'pdfplumber', 
        'pymupdf',
        'python-magic'
    ]
    
    for package in packages:
        try:
            __import__(package.replace('-', '_'))
        except ImportError:
            print(f"Installing {package}...")
            subprocess.check_call([sys.executable, '-m', 'pip', 'install', package])

def extract_text_pypdf(pdf_path):
    """Extract text using pypdf library."""
    try:
        import pypdf
        with open(pdf_path, 'rb') as file:
            reader = pypdf.PdfReader(file)
            text = ""
            for page in reader.pages:
                text += page.extract_text() + "\n"
            return text.strip()
    except Exception as e:
        raise Exception(f"pypdf failed: {str(e)}")

def extract_text_pdfplumber(pdf_path):
    """Extract text using pdfplumber library."""
    try:
        import pdfplumber
        text = ""
        with pdfplumber.open(pdf_path) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text + "\n"
        return text.strip()
    except Exception as e:
        raise Exception(f"pdfplumber failed: {str(e)}")

def extract_text_pymupdf(pdf_path):
    """Extract text using pymupdf (fitz) library."""
    try:
        import fitz  # pymupdf
        doc = fitz.open(pdf_path)
        text = ""
        for page in doc:
            text += page.get_text() + "\n"
        doc.close()
        return text.strip()
    except Exception as e:
        raise Exception(f"pymupdf failed: {str(e)}")

def extract_pdf_text(pdf_path):
    """
    Extract text from PDF using multiple methods as fallbacks.
    Returns tuple: (success, text_or_error, method_used)
    """
    methods = [
        ("pdfplumber", extract_text_pdfplumber),
        ("pypdf", extract_text_pypdf),
        ("pymupdf", extract_text_pymupdf)
    ]
    
    for method_name, method_func in methods:
        try:
            text = method_func(pdf_path)
            if text and len(text.strip()) > 0:
                return True, text, method_name
        except Exception as e:
            continue
    
    return False, "All extraction methods failed", "none"

def process_patent_directory(patents_dir):
    """
    Process all PDF files in patent directories.
    Returns dictionary with results.
    """
    results = {
        "processed_at": datetime.now().isoformat(),
        "total_directories": 0,
        "total_pdfs": 0,
        "successful_extractions": 0,
        "failed_extractions": 0,
        "results": {},
        "failed_files": []
    }
    
    patents_path = Path(patents_dir)
    
    if not patents_path.exists():
        print(f"Error: Directory {patents_dir} does not exist")
        return results
    
    # Get all patent directories
    patent_dirs = [d for d in patents_path.iterdir() if d.is_dir() and d.name.startswith('Patent_')]
    results["total_directories"] = len(patent_dirs)
    
    print(f"Found {len(patent_dirs)} patent directories")
    
    for patent_dir in sorted(patent_dirs):
        print(f"\nProcessing directory: {patent_dir.name}")
        
        # Find all PDF files in this directory
        pdf_files = list(patent_dir.glob("*.pdf"))
        
        if not pdf_files:
            print(f"  No PDF files found in {patent_dir.name}")
            continue
        
        results["results"][patent_dir.name] = {
            "pdf_files": [],
            "extraction_count": 0
        }
        
        for pdf_file in pdf_files:
            # Only process Claims and Specification files
            filename_lower = pdf_file.name.lower()
            if not ('claims' in filename_lower or 'specification' in filename_lower):
                print(f"  Skipping: {pdf_file.name} (not a Claims or Specification document)")
                continue
                
            results["total_pdfs"] += 1
            print(f"  Processing: {pdf_file.name}")
            
            # Try to extract text
            success, content, method = extract_pdf_text(pdf_file)
            
            pdf_result = {
                "filename": pdf_file.name,
                "file_size": pdf_file.stat().st_size,
                "success": success,
                "extraction_method": method,
                "text_length": len(content) if success else 0,
                "preview": content[:500] + "..." if success and len(content) > 500 else content[:500] if success else content
            }
            
            if success:
                results["successful_extractions"] += 1
                results["results"][patent_dir.name]["extraction_count"] += 1
                print(f"    ✓ Success with {method} - {len(content)} characters extracted")
                
                # Save full text to separate file
                output_dir = Path("extracted_texts") / patent_dir.name
                output_dir.mkdir(parents=True, exist_ok=True)
                
                text_file = output_dir / f"{pdf_file.stem}.txt"
                with open(text_file, 'w', encoding='utf-8') as f:
                    f.write(f"Extracted from: {pdf_file}\n")
                    f.write(f"Method: {method}\n")
                    f.write(f"Extraction date: {datetime.now().isoformat()}\n")
                    f.write("=" * 80 + "\n\n")
                    f.write(content)
                
                pdf_result["text_file"] = str(text_file)
                
            else:
                results["failed_extractions"] += 1
                results["failed_files"].append({
                    "directory": patent_dir.name,
                    "filename": pdf_file.name,
                    "error": content,
                    "file_size": pdf_file.stat().st_size
                })
                print(f"    ✗ Failed: {content}")
            
            results["results"][patent_dir.name]["pdf_files"].append(pdf_result)
    
    return results

def main():
    """Main function to run the patent PDF processing."""
    print("Patent PDF Text Extraction Script")
    print("Extracting text from Claims and Specification documents only")
    print("=" * 50)
    
    # Install required packages
    print("Checking and installing required packages...")
    try:
        install_requirements()
        print("✓ All packages are available")
    except Exception as e:
        print(f"✗ Error installing packages: {e}")
        return
    
    # Set up paths
    patents_dir = "Patents"
    
    if not os.path.exists(patents_dir):
        print(f"Error: {patents_dir} directory not found in current directory")
        print(f"Current directory: {os.getcwd()}")
        return
    
    # Process all patents
    print(f"\nStarting processing of patents in: {os.path.abspath(patents_dir)}")
    results = process_patent_directory(patents_dir)
    
    # Save results summary
    summary_file = f"patent_extraction_summary_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    with open(summary_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    # Print summary
    print("\n" + "=" * 50)
    print("PROCESSING SUMMARY")
    print("=" * 50)
    print(f"Total directories processed: {results['total_directories']}")
    print(f"Total PDF files found: {results['total_pdfs']}")
    print(f"Successful extractions: {results['successful_extractions']}")
    print(f"Failed extractions: {results['failed_extractions']}")
    
    if results['failed_files']:
        print(f"\nFailed files ({len(results['failed_files'])}):")
        for failed in results['failed_files']:
            print(f"  - {failed['directory']}/{failed['filename']} ({failed['file_size']} bytes)")
            print(f"    Error: {failed['error']}")
    
    print(f"\nDetailed results saved to: {summary_file}")
    print(f"Extracted texts saved to: extracted_texts/ directory")
    
    if results['successful_extractions'] > 0:
        print(f"\n✓ Successfully processed {results['successful_extractions']} PDF files")
    else:
        print(f"\n✗ No PDF files could be processed successfully")

if __name__ == "__main__":
    main() 