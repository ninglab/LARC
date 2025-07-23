from admet_ai import ADMETModel
from .base import Tool
from ..utils.tanimoto import tanimoto_similarity

class Similarity(Tool):
    def __init__(self):
        pass

    def __call__(self, agent, *args):
        arglen = len(args)
        if arglen != 2:
            raise ValueError(f"Invalid number of arguments. Expected 2 SMILES to compare, but got {arglen:d}.")
        try:
            return "%0.3f" % tanimoto_similarity(args[0], args[1])
        except Exception as e:
            return "Error"