import rdkit

fpsim_cache = {}

def tanimoto_similarity(smi1, smi2, sanitize=True):
    """Calculate the Tanimoto similarity between two SMILES strings."""
    if (smi1, smi2) in fpsim_cache:
        return fpsim_cache[(smi1, smi2)]
    elif (smi2, smi1) in fpsim_cache:
        return fpsim_cache[(smi2, smi1)]
    else:
        mol1 = rdkit.Chem.MolFromSmiles(smi1, sanitize=sanitize)
        mol2 = rdkit.Chem.MolFromSmiles(smi2, sanitize=sanitize)
        if mol1 is not None and mol2 is not None:
            if len(mol1.GetBonds()) == len(mol2.GetBonds()) \
              and len(mol2.GetBonds()) == 0 \
              and smi1 != smi2:
                fpsim_cache[(smi1, smi2)] = 0.0
                return fpsim_cache[(smi1, smi2)]
        fps = [rdkit.Chem.RDKFingerprint(mol) for mol in [mol1, mol2]]
        fpsim_cache[(smi1, smi2)] = rdkit.DataStructs.FingerprintSimilarity(fps[0], fps[1])
        return fpsim_cache[(smi1, smi2)]