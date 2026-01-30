#!/usr/bin/env python3
"""
Patent Drawing Extraction Script
This script extracts drawing documents from patent PDFs and converts them to JPG images.
"""

import os
import sys
from pathlib import Path
import json
from datetime import datetime
import traceback
import tempfile
import shutil

def install_requirements():
    """Install required packages if not already installed."""
    import subprocess
    
    packages = [
        'pdf2image',
        'pillow',
        'pypdf'
    ]
    
    for package in packages:
        try:
            if package == 'pdf2image':
                import pdf2image
            elif package == 'pillow':
                import PIL
            elif package == 'pypdf':
                import pypdf
        except ImportError:
            print(f"Installing {package}...")
            subprocess.check_call([sys.executable, '-m', 'pip', 'install', package])



def convert_pdf_to_jpg(pdf_path, output_dir, patent_name):
    """
    Convert PDF pages to JPG images.
    """
    try:
        from pdf2image import convert_from_path
        
        # Convert PDF to images with better error handling
        try:
            images = convert_from_path(
                pdf_path, 
                dpi=200, 
                fmt='jpeg',
                poppler_path='/opt/homebrew/bin'  # Specify poppler path for macOS
            )
        except Exception as e:
            # Fallback without specifying poppler path
            images = convert_from_path(pdf_path, dpi=200, fmt='jpeg')
        
        converted_files = []
        
        for i, image in enumerate(images):
            # Create filename for each page
            if len(images) == 1:
                jpg_filename = f"{patent_name}.jpg"
            else:
                jpg_filename = f"{patent_name}_page_{i+1}.jpg"
            
            jpg_path = output_dir / jpg_filename
            
            # Save as JPG
            image.save(jpg_path, 'JPEG', quality=95, optimize=True)
            converted_files.append(str(jpg_path))
            
        return True, converted_files
        
    except Exception as e:
        # More detailed error reporting
        error_msg = f"Error converting {pdf_path} to JPG: {e}"
        print(error_msg)
        
        # Try alternative method using pypdf to check if PDF is readable
        try:
            import pypdf
            with open(pdf_path, 'rb') as file:
                reader = pypdf.PdfReader(file)
                pages = len(reader.pages)
                error_msg += f" (PDF has {pages} pages and is readable by pypdf)"
        except Exception as pdf_error:
            error_msg += f" (PDF also unreadable by pypdf: {pdf_error})"
            
        return False, [error_msg]

def process_patent_drawings(patents_dir):
    """
    Process all patent directories to extract and convert drawing documents.
    """
    results = {
        "processed_at": datetime.now().isoformat(),
        "total_directories": 0,
        "total_pdfs_analyzed": 0,
        "drawing_pdfs_found": 0,
        "successful_conversions": 0,
        "failed_conversions": 0,
        "results": {},
        "failed_files": []
    }
    
    patents_path = Path(patents_dir)
    
    if not patents_path.exists():
        print(f"Error: Directory {patents_dir} does not exist")
        return results
    
    # Create output directory
    output_base_dir = Path("extracted_drawings")
    output_base_dir.mkdir(exist_ok=True)
    
    # Get all patent directories
    patent_dirs = [d for d in patents_path.iterdir() if d.is_dir() and d.name.startswith('Patent_')]
    results["total_directories"] = len(patent_dirs)
    
    print(f"Found {len(patent_dirs)} patent directories")
    print(f"Output directory: {output_base_dir.absolute()}")
    
    for patent_dir in sorted(patent_dirs):
        print(f"\nProcessing directory: {patent_dir.name}")
        
        # Find all PDF files in this directory
        pdf_files = list(patent_dir.glob("*.pdf"))
        
        if not pdf_files:
            print(f"  No PDF files found in {patent_dir.name}")
            continue
        
        results["results"][patent_dir.name] = {
            "pdf_files": [],
            "drawing_files_found": 0,
            "conversions_successful": 0
        }
        
        # Create output directory for this patent
        patent_output_dir = output_base_dir / patent_dir.name
        patent_output_dir.mkdir(exist_ok=True)
        
        for pdf_file in pdf_files:
            # Only process Drawing files based on filename
            filename_lower = pdf_file.name.lower()
            if 'drawing' not in filename_lower:
                print(f"  Skipping: {pdf_file.name} (not a Drawing document)")
                continue
                
            results["total_pdfs_analyzed"] += 1
            print(f"  Processing Drawing: {pdf_file.name}")
            
            pdf_result = {
                "filename": pdf_file.name,
                "file_size": pdf_file.stat().st_size,
                "is_drawing": True,  # We know it's a drawing from the filename
                "converted_files": []
            }
            
            results["drawing_pdfs_found"] += 1
            results["results"][patent_dir.name]["drawing_files_found"] += 1
            print(f"    ✓ Identified as drawing document from filename")
            
            # Convert to JPG
            base_name = pdf_file.stem  # filename without extension
            success, converted_files = convert_pdf_to_jpg(pdf_file, patent_output_dir, base_name)
            
            if success:
                results["successful_conversions"] += 1
                results["results"][patent_dir.name]["conversions_successful"] += 1
                pdf_result["converted_files"] = converted_files
                print(f"    ✓ Converted to {len(converted_files)} JPG file(s)")
            else:
                results["failed_conversions"] += 1
                results["failed_files"].append({
                    "directory": patent_dir.name,
                    "filename": pdf_file.name,
                    "error": "Conversion to JPG failed"
                })
                print(f"    ✗ Failed to convert to JPG")
            
            results["results"][patent_dir.name]["pdf_files"].append(pdf_result)
    
    return results

def main():
    """Main function to run the patent drawing extraction."""
    print("Patent Drawing Extraction Script")
    print("Processing only files with 'Drawing' in filename")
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
    print(f"\nStarting processing of patent drawings in: {os.path.abspath(patents_dir)}")
    results = process_patent_drawings(patents_dir)
    
    # Save results summary
    summary_file = f"drawing_extraction_summary_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    with open(summary_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    # Print summary
    print("\n" + "=" * 50)
    print("DRAWING EXTRACTION SUMMARY")
    print("=" * 50)
    print(f"Total directories processed: {results['total_directories']}")
    print(f"Total PDF files analyzed: {results['total_pdfs_analyzed']}")
    print(f"Drawing PDFs identified: {results['drawing_pdfs_found']}")
    print(f"Successful conversions: {results['successful_conversions']}")
    print(f"Failed conversions: {results['failed_conversions']}")
    
    if results['failed_files']:
        print(f"\nFailed files ({len(results['failed_files'])}):")
        for failed in results['failed_files']:
            print(f"  - {failed['directory']}/{failed['filename']}")
            print(f"    Error: {failed['error']}")
    
    print(f"\nDetailed results saved to: {summary_file}")
    print(f"Extracted drawings saved to: extracted_drawings/ directory")
    
    if results['successful_conversions'] > 0:
        print(f"\n✓ Successfully converted {results['successful_conversions']} drawing documents to JPG")
    else:
        print(f"\n✗ No drawing documents could be converted successfully")

if __name__ == "__main__":
    main() 