import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem


def morgan_fps(smiles, radius=2, n_bits=1024):
    """MOSES-style Morgan fingerprints; invalid SMILES are dropped."""
    gen = AllChem.GetMorganGenerator(radius=radius, fpSize=n_bits)
    fps, kept = [], []
    for smi in smiles:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        fps.append(np.asarray(gen.GetFingerprintAsNumPy(mol), dtype=np.uint8))
        kept.append(smi)
    return np.array(fps, dtype=np.uint8), kept


def internal_diversity(fps, p=1, exclude_self=False):
    """1 - mean pairwise Tanimoto. p=1 -> IntDiv, p=2 -> IntDiv2."""
    x = fps.astype(np.float32)
    inter = x @ x.T
    norm = (x * x).sum(axis=1, keepdims=True)
    tanimoto = inter / (norm + norm.T - inter)

    if exclude_self:
        n = len(x)
        off = ~np.eye(n, dtype=bool)
        agg = (tanimoto ** p * off).sum(axis=1) / (n - 1)
    else:
        agg = (tanimoto ** p).mean(axis=1)          # MOSES: diagonal included

    return 1.0 - (agg ** (1.0 / p)).mean()