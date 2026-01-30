import pdfplumber
import os
import PyPDF2

# Test with Claims document
pdf_path = "Patents/Patent_18844745_9.pdf"  # Claims document

print(f"Checking PDF: {pdf_path}")
print("="*60)

# Check if file exists
if not os.path.exists(pdf_path):
    print(f"ERROR: File not found: {pdf_path}")
else:
    print(f"File exists: {pdf_path}")
    
    # Try with pdfplumber
    print("\nAttempting extraction with pdfplumber:")
    try:
        with pdfplumber.open(pdf_path) as pdf:
            print(f"PDF has {len(pdf.pages)} pages")
            for i, page in enumerate(pdf.pages):
                text = page.extract_text()
                print(f"Page {i+1}: {len(text) if text else 0} characters")
                if text:
                    print(f"Sample: {text[:100]}...")
    except Exception as e:
        print(f"pdfplumber error: {e}")
    
    # Try with PyPDF2
    print("\nAttempting extraction with PyPDF2:")
    try:
        with open(pdf_path, 'rb') as file:
            pdf_reader = PyPDF2.PdfReader(file)
            print(f"PDF has {len(pdf_reader.pages)} pages")
            for i in range(len(pdf_reader.pages)):
                text = pdf_reader.pages[i].extract_text()
                print(f"Page {i+1}: {len(text) if text else 0} characters")
                if text:
                    print(f"Sample: {text[:100]}...")
    except Exception as e:
        print(f"PyPDF2 error: {e}") 