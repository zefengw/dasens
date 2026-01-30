from requests_oauthlib import OAuth2Session
from oauthlib.oauth2 import BackendApplicationClient
import os
from dotenv import load_dotenv
import requests
import json

load_dotenv()

consumer_key = os.getenv("PATENT_CLIENT_EPO_API_KEY")
consumer_secret = os.getenv("PATENT_CLIENT_EPO_SECRET")
SUPPORTED_FULLTEXT_COUNTRIES = {"EP", "WO", "DE", "FR", "GB", "ES"}


# Step 1: Get OAuth token
def get_access_token(consumer_key, consumer_secret):
    token_url = "https://ops.epo.org/3.2/auth/accesstoken"
    client = BackendApplicationClient(client_id=consumer_key)
    oauth = OAuth2Session(client=client)
    token = oauth.fetch_token(
        token_url=token_url,
        client_id=consumer_key,
        client_secret=consumer_secret,
    )
    return token['access_token']

def search_patents(access_token, keyword):
    headers = {
        "Authorization": f"Bearer {access_token}",
        "Accept": "application/json",
        "Range": "1-100"
    }

    # Example: Search by keyword (e.g., AI)
    search_url = "https://ops.epo.org/3.2/rest-services/published-data/search"
    query = {"q": f'ti="{keyword}" OR ab="{keyword}" OR in="{keyword}" OR pn="{keyword}" OR ap="{keyword}" OR ct="{keyword}"'}

    response = requests.get(search_url, headers=headers, params=query)
    data = response.json()
    
    # Write formatted JSON to file
    with open("data.json", "w") as file:
        json.dump(data, file, indent=2)

    with open("data.json", "r") as f:
        json_data = json.load(f)
        documents = json_data['ops:world-patent-data']['ops:biblio-search']['ops:search-result']['ops:publication-reference']
        patent_numbers = [documents[i]['document-id']['country']['$'] + documents[i]['document-id']['doc-number']['$'] for i in range(len(documents))]
        for i in patent_numbers:
            print(i)
            if is_supported_country(i):
                download_patent(access_token, i)

def download_patent(access_token, publication_number):
    # Try to get claims first
    url = f'https://ops.epo.org/3.2/rest-services/published-data/publication/epodoc/{publication_number}/claims'
    headers = {
        "Authorization": f"Bearer {access_token}",
        "Accept": "application/xml"
    }

    response = requests.get(url, headers=headers)
    
    if response.status_code == 404:
        print(f"{publication_number}: Claims not available (404)")
        return None

    if response.status_code != 200:
        print(f"Failed to fetch claims: {response.status_code}")
        print(response.text)
        return None
        
    with open(f"{publication_number}.xml", "wb") as file:
        file.write(response.content)
        print(f"Downloaded {publication_number}.xml")


def is_supported_country(pub_number):
    return pub_number[:2].upper() in SUPPORTED_FULLTEXT_COUNTRIES


if __name__ == "__main__":
    access_token = get_access_token(consumer_key, consumer_secret)
    print(access_token)
    keyword = input("Enter a keyword: ")
    search_patents(access_token, keyword)