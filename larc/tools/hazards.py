from .base import Tool
from ..utils.canonicalize import canonicalize
import json
import os

import requests
import json

class Hazards(Tool):
    def __init__(self):
        self.hazard_cache = {}

    def __call__(self, agent, *args):
        if len(args) != 1:
            raise ValueError("Invalid number of arguments. Expected exactly 1 SMILES.")
        return self.get_hazard_statement_count(args)

    def get_hazard_statement_count(self, smiles):
        # Check if result is already cached
        if smiles in self.hazard_cache:
            return self.hazard_cache[smiles]

        # Step 1: Get CID from input SMILES
        cid_url = f'https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/smiles/{smiles}/cids/JSON'
        cid_resp = requests.get(cid_url)
        if cid_resp.status_code != 200:
            print("Failed to fetch CID from PubChem")
            return 0
            raise ValueError("Failed to fetch CID from PubChem")
        
        cids = cid_resp.json().get('IdentifierList', {}).get('CID', [])
        if not cids:
            return 0
            print("No compound found for the given SMILES")
            raise ValueError("No compound found for the given SMILES")
        
        cid = cids[0]

        # Step 2: Get hazard information
        hazard_url = f'https://pubchem.ncbi.nlm.nih.gov/rest/pug_view/data/compound/{cid}/JSON/?heading=GHS+Classification'
        hazard_resp = requests.get(hazard_url)
        if hazard_resp.status_code != 200:
            print("Failed to fetch hazard information from PubChem")
            return 0 
            raise ValueError("Failed to fetch hazard information from PubChem")
        
        data = hazard_resp.json()
        hazard_count = 0

        try:
            sections = data['Record']['Section']
            print(json.dumps(sections, indent=1))
            for section in sections:
                if section.get('TOCHeading') == 'Safety and Hazards':
                    for subsec in section.get('Section', []):
                        if subsec.get('TOCHeading') == 'Hazards Identification':
                            for subsubsec in subsec.get('Section', []):
                                for info in subsubsec.get('Information', []):
                                    if 'GHS Hazard Statements' in info.get('Name', ''):
                                        # print(json.dumps(info, indent=1))
                                        hazard_count += len(info.get('Value', {}).get('StringWithMarkup', []))
        except Exception as e:
            print("Error parsing hazard data")
            return 0
            raise ValueError(f"Error parsing hazard data: {e}")

        # Step 3: Get all SMILES synonyms for the CID
        smiles_synonyms_url = f'https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/cid/{cid}/property/CanonicalSMILES,IsomericSMILES/JSON'
        syn_resp = requests.get(smiles_synonyms_url)
        if syn_resp.status_code != 200:
            # Still cache under original if synonym lookup fails
            self.hazard_cache[smiles] = hazard_count
            return hazard_count

        props = syn_resp.json().get('PropertyTable', {}).get('Properties', [])
        for prop in props:
            for smiles_key in ['CanonicalSMILES', 'IsomericSMILES']:
                smi = prop.get(smiles_key)
                if smi:
                    self.hazard_cache[smi] = hazard_count

        # Also cache under the original input SMILES
        self.hazard_cache[smiles] = hazard_count

        return hazard_count