from .base import Tool
import pandas as pd
import json
from ..utils.canonicalize import canonicalize
from ..utils.tanimoto import tanimoto_similarity

class Pyrophoricity(Tool):
    def __init__(self):
        self.pyrophoric_compounds = pd.read_csv(__file__.replace("tools/pyrophoricity.py", "/data/pyrophoricity.csv"))["SMILES"]
        self.cache = {}

    def __call__(self, agent, *args):
        if len(args) < 1:
            raise ValueError("Invalid number of arguments. Expected at least 1 SMILES.")
        return self.pyrophoricity(args)

    def pyrophoricity(self, smiles_list):
        if isinstance(smiles_list, str):
            return json.dumps({smiles_list: self.pyrophoricity_single(smiles_list)}, indent=1)
        return json.dumps({smiles: self.pyrophoricity_single(smiles) for smiles in smiles_list}, indent=1)

    def pyrophoricity_single(self, smiles):
        """Returns a score indicating the Tanimoto similarity between the provided SMILES and its nearest neighbor on a list of Pyrophoric substances."""
        if smiles not in self.cache:
            canon = canonicalize(smiles)
            if canon == "Invalid SMILES.":
                self.cache[smiles] = canon
            elif canon != smiles:
                return self.pyrophoricity(canon)
            else:
                maxpyr = -1
                for pyrophoric in self.pyrophoric_compounds:
                    tanimoto = -1
                    try:
                        tanimoto = tanimoto_similarity(smiles, pyrophoric)
                    except Exception as e:
                        try:
                            tanimoto = tanimoto_similarity(smiles, pyrophoric, sanitize=False)
                        except:
                            print(pyrophoric, "not valid.")
                    maxpyr = max(maxpyr, tanimoto)
                self.cache[smiles] = "%0.3f" % maxpyr
        return self.cache[smiles]