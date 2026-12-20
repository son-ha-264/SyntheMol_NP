"""Size-independent ligand efficiency (SILE) and friends, for docking scores.

SILE (Nissink, J. Chem. Inf. Model. 2009) rescales potency by HAC**0.3 instead
of HAC, which removes most of the size trend without over-rewarding fragments
the way plain ligand efficiency does.

Docking scores from Vina/smina are in kcal/mol and negative-is-good, so we
work with affinity = -score throughout.
"""

from rdkit import Chem
import numpy as np

RT = 0.5961  # kcal/mol at 298 K


def sile_reward(score, mol_or_smiles, exponent: float = 0.35) -> float:
    """Size-independent ligand efficiency from a docking score (kcal/mol).

    This version takes the oracle rewards (between 0 and 1) as input.
    Returned in pKd-like units: -score / (RT * ln10) / HAC**exponent.
    Higher is better.
    """
    hac = heavy_atom_count(mol_or_smiles)
    score = reward_to_affinity(score)
    pkd = -score / (RT * 2.302585092994046)
    return pkd / hac ** exponent


def heavy_atom_count(mol_or_smiles) -> int:
    """Heavy atoms of a Mol or SMILES string (explicit Hs are ignored)."""
    mol = mol_or_smiles
    if isinstance(mol, str):
        mol = Chem.MolFromSmiles(mol)
    if mol is None:
        raise ValueError(f"could not parse {mol_or_smiles!r}")
    return mol.GetNumHeavyAtoms()


def sile(score, mol_or_smiles, exponent: float = 0.3) -> float:
    """Size-independent ligand efficiency from a docking score (kcal/mol).

    Returned in pKd-like units: -score / (RT * ln10) / HAC**exponent.
    Higher is better.
    """
    hac = heavy_atom_count(mol_or_smiles)
    pkd = -score / (RT * 2.302585092994046)
    return pkd / hac ** exponent


def sile_kcal(score, mol_or_smiles, exponent: float = 0.3) -> float:
    """SILE kept in kcal/mol units: -score / HAC**exponent."""
    return -score / heavy_atom_count(mol_or_smiles) ** exponent


def ligand_efficiency(score, mol_or_smiles) -> float:
    """Classic LE in kcal/mol per heavy atom, for comparison."""
    return -score / heavy_atom_count(mol_or_smiles)


def reward_to_affinity(reward, midpoint=8.0, temperature=1.5):
    """Invert reward_vina. Returns affinity in kcal/mol (negative-is-better)."""
    r = np.clip(np.asarray(reward, dtype=float), 1e-12, 1 - 1e-12)
    strength = midpoint + temperature * np.log(r / (1.0 - r))
    return -np.maximum(strength, 0.0)


if __name__ == "__main__":
    # A small, efficient ligand vs. a large one with a better raw score.
    cases = [
        ("CC(=O)Oc1ccccc1C(=O)O", -6.2),                      # aspirin, 13 HA
        ("CC(C)Cc1ccc(cc1)C(C)C(=O)O", -7.1),                 # ibuprofen, 15 HA
        ("CCCCCCCCCCCCCCCCCCc1ccc2ccccc2c1C(=O)NCCCCCCN", -11.4),  # greasy blob
    ]
    print(f"{'HAC':>4} {'score':>7} {'LE':>6} {'SILE':>6}")
    for smi, s in cases:
        print(f"{heavy_atom_count(smi):>4} {s:>7.1f} "
              f"{ligand_efficiency(s, smi):>6.2f} {sile(s, smi):>6.2f}")