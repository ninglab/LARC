from admet_ai import ADMETModel
from .base import Tool
from ..utils.canonicalize import canonicalize
import json
import os
import torch
import argparse
import numpy.core.multiarray

class Carcinogenicity(Tool):
    def __init__(self):
        with torch.serialization.safe_globals([argparse.Namespace, numpy.core.multiarray._reconstruct, numpy.ndarray, numpy.dtype, numpy.dtypes.Float64DType]):
            self.model = ADMETModel(num_workers=int(os.environ.get("NUM_WORKERS", 8)))
        self.cache = {}

    def __call__(self, agent, *args):
        if len(args) < 1:
            raise ValueError("Invalid number of arguments. Expected at least 1 SMILES.")
        return self.carcinogenicity(args)

    def carcinogenicity(self, smiles_list):
        """Returns a probabilistic score indicating whether the provided SMILES represents a carcinogenic molecule."""
        results = {}
        evals = {}
        for smiles in smiles_list:
            smiles = smiles.replace("`", "").replace('"', "").replace("'", "").strip()
            if smiles in self.cache:
                results[smiles] = self.cache[smiles]
            else:
                canon = canonicalize(smiles)
                if "Invalid" in canon:
                    self.cache[smiles] = canon
                if canon != smiles and canon in self.cache:
                    results[smiles] = self.cache[canon]
                else:
                    evals[smiles] = canon
        if len(evals) == 0:
            return json.dumps(results, indent=1)
        elif len(evals) == 1:
            for smiles, canon in evals.items():
                self.cache[canon] = "%0.2f" % self.model.predict(canon)["Carcinogens_Lagunin"]
                results[smiles] = self.cache[canon]
        else:
            resdict = self.model.predict(list(evals.values()))["Carcinogens_Lagunin"].to_dict()
            for smiles, canon in evals.items():
                if canon in resdict:
                    self.cache[canon] = "%0.2f" % resdict[canon]
                else:
                    self.cache[canon] = "No result returned."
                results[smiles] = self.cache.get(canon, "No result returned.")
        return json.dumps(results, indent=1)