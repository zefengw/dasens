# Import necessary libraries
import requests
from dotenv import load_dotenv
import os

# Load environment variables from .env file
load_dotenv()

# Initialize global variables
arr = []  # Array to store application numbers
limit = 50  # Limit for number of results per request

def search_patents(keyword):
    """
    Search for patent applications using a keyword.
    Args:
        keyword (str): Search term to find relevant patent applications
    """
    # USPTO API endpoint for searching patent applications
    url = "https://api.uspto.gov/api/v1/patent/applications/search" 

    # Get API key from environment variables be sure to define it in the .env file
    api_key = os.getenv("API_KEY")

    # Set up request headers with API key
    headers = {
        "X-API-KEY": api_key,
    }

    # Set up query parameters
    # The keyword is wrapped in quotes to search for exact phrase
    params = {
        "q" : f'"{keyword}"',
        "limit": limit
    }

    # Make API request to search for patents
    response = requests.get(url, params=params, headers=headers)

    # Process the response
    if response.status_code == 200:
        data = response.json()
        if data:
            print(f"Count: {data['count']}")
            # Iterate through found patent applications
            for app in data["patentFileWrapperDataBag"]:
                print(f"Application Number: {app.get('applicationNumberText')}")
                print(f"Invention Title: {app['applicationMetaData'].get('inventionTitle')}")
                print(f"Filing Date: {app['applicationMetaData'].get('filingDate')}\n")
                arr.append(app.get("applicationNumberText"))
            download_patents(arr)
        else:
            print("No applications found for the given keyword")
    else:
        print(f"Request failed with status code {response.status_code}")

def clean_document_type(document_description):
    """
    Clean and normalize document type from documentCodeDescriptionText for use in filename.
    Args:
        document_description (str): The document description text from API
    Returns:
        str: Cleaned document type suitable for filename
    """
    # Convert to lowercase for processing
    desc_lower = document_description.lower()
    
    # Map common document types to clean names
    type_mappings = {
        'description': 'Description',
        'abstract': 'Abstract', 
        'claims': 'Claims',
        'drawing': 'Drawings',
        'drawings': 'Drawings',
        'specification': 'Specification',
        'disclosure': 'Disclosure',
        'art': 'Art',
        'charts': 'Charts',
        'summary': 'Summary'
    }
    
    # Find the document type in the description
    for key, clean_name in type_mappings.items():
        if key in desc_lower:
            return clean_name
    
    # If no specific type found, create a clean version from the description
    # Remove common words and clean up
    clean_desc = document_description.replace(" ", "_").replace("-", "_")
    # Remove special characters and keep only alphanumeric and underscores
    clean_desc = ''.join(c for c in clean_desc if c.isalnum() or c == '_')
    # Capitalize first letter
    return clean_desc.title()

def download_patents(numberArr):
    """
    Download patent documents for given application numbers.
    Args:
        numberArr (list): List of patent application numbers
    """
    # Define document types to filter
    forms = ["Description", "Abstract", "Claims", "Drawing", "Specification", "Disclosure", "Art", "Charts", "Summary"]

    # Create main Patents directory if it doesn't exist
    if not os.path.exists("Patents"):
        os.mkdir("Patents")
        
    # Process each patent application
    for i in numberArr:
        # Create individual directory for each patent
        patent_dir = os.path.join("Patents", f"Patent_{i}")
        if not os.path.exists(patent_dir):
            os.mkdir(patent_dir)
            
        # USPTO API endpoint for getting documents of a specific patent
        url = f"https://api.uspto.gov/api/v1/patent/applications/{i}/documents"
        api_key = os.getenv("API_KEY")
        headers = {
            "X-API-KEY": api_key,
        }

        # Request documents for the patent
        response = requests.get(url, headers=headers)
        if response.status_code == 200:
            data = response.json()
            if data:
                # Keep track of document types to handle duplicates
                doc_type_counts = {}
                
                # Process each document
                for app in data["documentBag"]:
                    # Filter documents based on predefined forms
                    for form in forms:
                        if form.lower() in app["documentCodeDescriptionText"].lower() and "claims worksheet" not in app["documentCodeDescriptionText"].lower():
                            # Download the document 
                            """
                            Need to just output the file content once you integrate this code into n8n
                            """
                            response = requests.get(url=app["downloadOptionBag"][0]["downloadUrl"], headers=headers)
                            
                            # Get clean document type for filename
                            doc_type = clean_document_type(app["documentCodeDescriptionText"])
                            
                            # Handle multiple documents of the same type
                            if doc_type in doc_type_counts:
                                doc_type_counts[doc_type] += 1
                                doc_type_suffix = f"_{doc_type_counts[doc_type]}"
                            else:
                                doc_type_counts[doc_type] = 1
                                doc_type_suffix = ""
                            
                            # Determine file type and create filename with document type
                            file_type = app["downloadOptionBag"][0]["mimeTypeIdentifier"]
                            if file_type == "PDF":
                                file_path = os.path.join(patent_dir, f"Patent_{i}_{doc_type}{doc_type_suffix}.pdf")
                            elif file_type == "XML":
                                file_path = os.path.join(patent_dir, f"Patent_{i}_{doc_type}{doc_type_suffix}.xml")
                            else:
                                file_path = os.path.join(patent_dir, f"Patent_{i}_{doc_type}{doc_type_suffix}.dox")
                            
                            # Save the document
                            with open(file_path, "wb") as file:
                                file.write(response.content)
                            
                            # Print download confirmation
                            print(f"Document Type: {app['documentCodeDescriptionText']}")
                            print(f"Downloaded: {os.path.basename(file_path)}")
                            break  # Exit the form loop once we find a match
            else:
                print("No applications found for the given keyword")
        else:
            print(f"Request failed with status code {response.status_code}")

# Main execution block
if __name__ == "__main__":
    keyword = input("Enter a keyword to search in USPTO: ")
    search_patents(keyword)
