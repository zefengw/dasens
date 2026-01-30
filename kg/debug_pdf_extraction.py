"""
================================================================================
PDF TEXT EXTRACTION DIAGNOSTIC TOOL
================================================================================

OVERVIEW:
This debugging utility analyzes PDF files to diagnose text extraction issues
that may prevent successful knowledge graph processing. It tests multiple PDF
extraction methods and provides detailed analysis of extraction quality to
help troubleshoot document processing problems.

PRIMARY FUNCTION:
- Tests PDF text extraction with multiple tools (pdfplumber, PyPDF2)
- Analyzes text extraction quality and character counts per page
- Identifies common PDF processing issues (scanned documents, encryption, etc.)
- Provides sample text output for quality verification
- Reports detailed statistics for troubleshooting decisions
- Helps determine optimal extraction method for different PDF types

RELATIONSHIP TO OTHER FILES:
- DIAGNOSTIC FOR: label.py (PDF patent processing)
- SUPPORTS: Any PDF-based knowledge graph processing
- IDENTIFIES ISSUES FOR: PDF documents that fail in main processing pipeline
- COMPLEMENTS: extract.py (advanced GROBID-based processing)

KEY DIAGNOSTIC FEATURES:
- Multi-Tool Testing: Tests both pdfplumber and PyPDF2 extraction
- Quality Analysis: Character count analysis and text quality assessment
- Sample Output: Shows extracted text samples for manual verification
- Issue Identification: Identifies common problems preventing text extraction
- File Validation: Checks file existence, size, and basic accessibility
- Comprehensive Reporting: Detailed output for each document analyzed

COMMON ISSUES DETECTED:
1. Scanned PDFs (images without OCR text layer)
2. Encrypted or password-protected documents
3. Corrupted PDF files
4. Non-standard text encoding
5. Text stored as graphics/images
6. Empty or minimal text content

TYPICAL WORKFLOW:
1. Configure list of PDF files to analyze
2. For each PDF file:
   - Check file existence and size
   - Test extraction with pdfplumber
   - Test extraction with PyPDF2  
   - Analyze character counts per page
   - Show sample extracted text
   - Report extraction quality assessment
3. Provide summary and recommendations

OUTPUT ANALYSIS:
- Character counts per page and total
- Text samples for quality verification
- Warnings for problematic extractions
- Success indicators for good extractions
- Recommendations for handling issues

SOLUTION RECOMMENDATIONS:
- OCR processing for scanned documents
- Alternative PDF processing tools
- Password handling for encrypted files
- File integrity verification
- Text preprocessing requirements

CONFIGURATION:
Currently configured to test patent documents from specific directories.
Can be easily modified to test any set of PDF files by updating the
pdf_paths list with target file locations.

USAGE SCENARIOS:
- Before processing large batches of PDFs
- When encountering unexpected zero-entity extractions
- To determine optimal extraction method for document sets
- For quality assurance of PDF processing pipeline
- When troubleshooting specific document processing failures

DEPENDENCIES:
- pdfplumber for primary PDF text extraction
- PyPDF2 for alternative extraction method
- Standard Python libraries for file handling

INTERPRETATION:
- 0 characters extracted: Likely scanned PDF or extraction failure
- <100 characters: Very poor extraction, investigate further
- >100 characters: Probably acceptable for processing
- Review sample text to verify extraction quality

================================================================================
"""

import pdfplumber
import os
import PyPDF2

# Test all PDF documents from the label.py configuration
pdf_paths = [
    "Patents/18844745/Patent_18844745_12.pdf", # specification
    "Patents/18844745/Patent_18844745_11.pdf", # drawing
    "Patents/Patent_PCTUS2379670/Patent_PCTUS2379670_2.pdf", # specification
    "Patents/Patent_PCTUS2379670/Patent_PCTUS2379670_4.pdf", # drawing
    "Patents/Patent_18367007/Patent_18367007_2.pdf", #drawing
    "Patents/Patent_18367007/Patent_18367007_4.pdf", #specification
]

print("PDF TEXT EXTRACTION ANALYSIS")
print("="*80)

for i, pdf_path in enumerate(pdf_paths, 1):
    print(f"\n{i}. Analyzing: {pdf_path}")
    print("-" * 60)
    
    # Check if file exists
    if not os.path.exists(pdf_path):
        print(f"❌ ERROR: File not found: {pdf_path}")
        continue
    
    file_size = os.path.getsize(pdf_path)
    print(f"✅ File exists (Size: {file_size:,} bytes)")
    
    # Try with pdfplumber
    print("\n📄 Testing with pdfplumber:")
    try:
        with pdfplumber.open(pdf_path) as pdf:
            total_chars = 0
            print(f"   Pages: {len(pdf.pages)}")
            
            for page_num, page in enumerate(pdf.pages):
                text = page.extract_text()
                char_count = len(text) if text else 0
                total_chars += char_count
                
                if page_num < 3:  # Show first 3 pages
                    print(f"   Page {page_num + 1}: {char_count} characters")
                    if text and char_count > 0:
                        # Show first 100 characters as sample
                        sample = text.replace('\n', ' ').strip()[:100]
                        print(f"   Sample: {sample}...")
            
            if len(pdf.pages) > 3:
                print(f"   ... (showing first 3 pages)")
            
            print(f"   📊 Total characters extracted: {total_chars}")
            
            if total_chars == 0:
                print("   ⚠️  WARNING: No text extracted with pdfplumber")
            elif total_chars < 100:
                print("   ⚠️  WARNING: Very little text extracted")
            else:
                print("   ✅ Good text extraction")
                
    except Exception as e:
        print(f"   ❌ pdfplumber error: {e}")
    
    # Try with PyPDF2 as backup
    print("\n📄 Testing with PyPDF2:")
    try:
        with open(pdf_path, 'rb') as file:
            pdf_reader = PyPDF2.PdfReader(file)
            total_chars = 0
            print(f"   Pages: {len(pdf_reader.pages)}")
            
            for page_num in range(min(3, len(pdf_reader.pages))):  # Check first 3 pages
                text = pdf_reader.pages[page_num].extract_text()
                char_count = len(text) if text else 0
                total_chars += char_count
                print(f"   Page {page_num + 1}: {char_count} characters")
                
                if text and char_count > 0:
                    sample = text.replace('\n', ' ').strip()[:100]
                    print(f"   Sample: {sample}...")
            
            if len(pdf_reader.pages) > 3:
                # Quick check of remaining pages
                for page_num in range(3, len(pdf_reader.pages)):
                    text = pdf_reader.pages[page_num].extract_text()
                    total_chars += len(text) if text else 0
                print(f"   ... (checked all {len(pdf_reader.pages)} pages)")
            
            print(f"   📊 Total characters extracted: {total_chars}")
            
            if total_chars == 0:
                print("   ⚠️  WARNING: No text extracted with PyPDF2")
            elif total_chars < 100:
                print("   ⚠️  WARNING: Very little text extracted")
            else:
                print("   ✅ Good text extraction")
                
    except Exception as e:
        print(f"   ❌ PyPDF2 error: {e}")

print(f"\n{'='*80}")
print("SUMMARY:")
print("Documents with 0 entities likely have PDF text extraction issues.")
print("Common causes:")
print("1. Scanned PDFs (images) without OCR text layer")
print("2. Encrypted or password-protected PDFs")
print("3. Corrupted PDF files")
print("4. PDFs with non-standard encoding")
print("5. PDFs with text stored as images/graphics")
print("\nSolutions:")
print("1. Use OCR tools like Tesseract for scanned PDFs")
print("2. Convert PDFs to text using other tools")
print("3. Check if PDFs need password/decryption")
print("4. Verify PDF integrity")
print(f"{'='*80}") 