"""Contains a class for scoring molecules during generation."""
from abc import ABC, abstractmethod
from pathlib import Path

import torch
from chemfunc import compute_fingerprint
from rdkit import Chem
from rdkit.Chem.Crippen import MolLogP
from rdkit.Chem.QED import qed


from synthemol.constants import FINGERPRINT_TYPES, SCORE_TYPES, WAVELENGTH_COLORS, WAVELENGTH_DICT
from synthemol.generate.score_weights import ScoreWeights
from synthemol.models import (
    chemprop_load,
    chemprop_load_scaler,
    chemprop_predict_on_molecule_ensemble,
    sklearn_load,
    sklearn_predict_on_molecule_ensemble,
)
from synthemol.docking_oracle.hsp90_oracle import make_oracle
from synthemol.docking_oracle.docking import DockingVina, reward_vina
from synthemol.generate.gsk3b_oracle import gsk3b
from synthemol.generate.drd2_oracle import drd2
from synthemol.generate.jnk3_oracle import jnk3
import sys, os
from rdkit.Chem import RDConfig
sys.path.append(os.path.join(RDConfig.RDContribDir, 'NP_Score'))
import npscorer


class Scorer(ABC):
    """Base class for scoring molecules."""

    @abstractmethod
    def __call__(self, smiles: str) -> float:
        """Scores a molecule.

        :param smiles: A SMILES string.
        :return: The score of the molecule.
        """
        pass


class NPScorer(Scorer):
    """Scores molecules using NPScore."""

    def __init__(self):
        self.fscore = npscorer.readNPModel()
        
    def __call__(self, smiles: str) -> float:
        """Scores a molecule using NPScore.

        :param smiles: A SMILES string.
        :return: The score of the molecule.
        """
        m = Chem.MolFromSmiles(smiles)
        return (npscorer.scoreMol(m,self.fscore)+5)/10


class GSK3BScorer(Scorer):
    """Scores molecules using GSK3Beta Oracle."""

    def __init__(self):
        self.score = gsk3b
        
    def __call__(self, smiles: str) -> float:
        """
        :param smiles: A SMILES string.
        return: The score of the molecule.
        """
        return gsk3b(smiles)   


class JNK3Scorer(Scorer):
    """Scores molecules using c-Jun N-terminal Kinase 3 Oracle."""
    def __init__(self):
        self.score = jnk3
        
    def __call__(self, smiles: str) -> float:
        """
        :param smiles: A SMILES string.
        return: The score of the molecule.
        """
        return jnk3(smiles)   


class DRD2Scorer(Scorer):
    """Scores molecules using Dopamine Receptor D2 Oracle."""
    def __init__(self):
        self.score = drd2
        
    def __call__(self, smiles: str) -> float:
        """
        :param smiles: A SMILES string.
        return: The score of the molecule.
        """
        return drd2(smiles)       

    
class HSP90Scorer(Scorer):
    """Scores molecules using Vina docking on HSP90 protein.
    Reward range [0,1]"""

    def __init__(self, n_workers=1):
        self.oracle = make_oracle(receptor="np", n_workers=n_workers)
        
    def __call__(self, smiles: str) -> float:
        """Scores a molecule using QED.

        :param smiles: A SMILES string.
        :return: The score of the molecule.
        """
        return self.oracle([smiles])[0]


class DockingScorerFA7(Scorer):
    """Scores molecules using Vina Docking on FA7 Oracle."""

    def __init__(self):
        self.predictor = DockingVina('fa7')

    def __call__(self, smiles: str) -> float:
        """
        :param smiles: A SMILES string.
        return: The score of the molecule.
        """
        return reward_vina([smiles], self.predictor)[0]


class DockingScorerPARP1(Scorer):
    """Scores molecules using Vina Docking on PARP1 Oracle."""

    def __init__(self):
        self.predictor = DockingVina('parp1')

    def __call__(self, smiles: str) -> float:
        """
        :param smiles: A SMILES string.
        return: The score of the molecule.
        """
        return reward_vina([smiles], self.predictor)[0]


class DockingScorer5HT1B(Scorer):
    """Scores molecules using Vina Docking on 5HT1B Oracle."""

    def __init__(self):
        self.predictor = DockingVina('5ht1b')

    def __call__(self, smiles: str) -> float:
        """
        :param smiles: A SMILES string.
        return: The score of the molecule.
        """
        return reward_vina([smiles], self.predictor)[0]


class DockingScorerJAK2(Scorer):
    """Scores molecules using Vina Docking on JAK2 Oracle."""

    def __init__(self):
        self.predictor = DockingVina('jak2')

    def __call__(self, smiles: str) -> float:
        """
        :param smiles: A SMILES string.
        return: The score of the molecule.
        """
        return reward_vina([smiles], self.predictor)[0]


class DockingScorerBRAF(Scorer):
    """Scores molecules using Vina Docking on BRAF Oracle."""

    def __init__(self):
        self.predictor = DockingVina('braf')

    def __call__(self, smiles: str) -> float:
        """
        :param smiles: A SMILES string.
        return: The score of the molecule.
        """
        return reward_vina([smiles], self.predictor)[0]

    
class QEDScorer(Scorer):
    """Scores molecules using QED."""

    def __call__(self, smiles: str) -> float:
        """Scores a molecule using QED.

        :param smiles: A SMILES string.
        :return: The score of the molecule.
        """
        return qed(Chem.MolFromSmiles(smiles))


class CLogPScorer(Scorer):
    """Scores molecules using CLogP."""

    def __call__(self, smiles: str) -> float:
        """Scores a molecule using CLogP.

        :param smiles: A SMILES string.
        :return: The score of the molecule.
        """
        return MolLogP(Chem.MolFromSmiles(smiles))

class sp2NetworkScorer(Scorer):
    """Scores molecules by measuring their longest connected path of sp2 atoms"""

    def __call__(self, smiles: str) -> float:
        """Scores a molecule with the largest sp2 network of atoms. 

        :param smiles: A SMILES string.
        :return: The score of the molecule.
        """
        mol = Chem.MolFromSmiles(smiles)
        sp2_atoms_idxs = {
            atom.GetIdx() for atom in mol.GetAtoms() if atom.GetHybridization() == Chem.rdchem.HybridizationType.SP2
        }

        # Store neighbors of each SP2 atom to reduce the number of method calls
        sp2_neighbors = {
            idx: [
                neighbor.GetIdx()
                for neighbor in mol.GetAtomWithIdx(idx).GetNeighbors()
                if neighbor.GetIdx() in sp2_atoms_idxs
            ]
            for idx in sp2_atoms_idxs
        }

        visited_global = set()
        max_count = 0

        def dfs(atom_idx: int, visited_local: set) -> int:
            visited_local.add(atom_idx)
            visited_global.add(atom_idx)

            for neighbor_idx in sp2_neighbors[atom_idx]:
                if neighbor_idx not in visited_local:
                    dfs(neighbor_idx, visited_local)

            return len(visited_local)

        for atom_idx in sp2_atoms_idxs:
            if atom_idx not in visited_global:
                max_count = max(max_count, dfs(atom_idx, set()))

        return max_count

class SKLearnScorer(Scorer):
    """Scores molecules using a scikit-learn model or ensemble of models."""

    def __init__(self, model_path: Path, fingerprint_type: FINGERPRINT_TYPES) -> None:
        """Initialize the scorer.

        :param model_path: Path to a directory of model checkpoints (ensemble) or to a specific PT file.
        :param fingerprint_type: The type of fingerprint to use as input features for the model.
        """
        # Get model paths
        if model_path.is_dir():
            model_paths = list(model_path.glob("**/*.pkl"))

            if len(model_paths) == 0:
                raise ValueError(
                    f"Could not find any models in directory {model_path}."
                )
        else:
            model_paths = [model_path]

        # Save fingerprint type
        self.fingerprint_type = fingerprint_type

        # Load scikit-learn models
        self.models = [
            sklearn_load(model_path=model_path) for model_path in model_paths
        ]

    def __call__(self, smiles: str) -> float:
        """Scores a molecule using a scikit-learn model or ensemble of models.

        :param smiles: A SMILES string.
        :return: The score of the molecule.
        """
        # Compute fingerprint
        fingerprint = compute_fingerprint(
            smiles, fingerprint_type=self.fingerprint_type
        )

        # Make prediction
        return sklearn_predict_on_molecule_ensemble(
            models=self.models, fingerprint=fingerprint
        )


class ChempropScorer(Scorer):
    """Scores molecules using a Chemprop model or ensemble of models."""

    def __init__(
        self,
        model_path: Path,
        fingerprint_type: FINGERPRINT_TYPES | None = None,
        device: torch.device = torch.device("cpu"),
        h2o_solvents: bool = False,
    ) -> None:
        """Initialize the scorer.

        :param model_path: Path to a directory of model checkpoints (ensemble) or to a specific PT file.
        :param fingerprint_type: The type of fingerprint to use as input features for the model.
        :param device: The device on which to run the model.
        """
        # Get model paths
        if model_path.is_dir():
            model_paths = list(model_path.glob("**/*.pt"))

            if len(model_paths) == 0:
                raise ValueError(
                    f"Could not find any models in directory {model_path}."
                )
        else:
            model_paths = [model_path]

        # Save fingerprint type
        self.fingerprint_type = fingerprint_type

        # Save solvents
        self.h2o_solvents = h2o_solvents

        # Ensure reproducibility
        torch.manual_seed(0)

        if device.type == "cpu":
            torch.use_deterministic_algorithms(True)

        # Load models
        self.models = [
            chemprop_load(model_path=model_path, device=device)
            for model_path in model_paths
        ]
        self.scalers = [
            chemprop_load_scaler(model_path=model_path) for model_path in model_paths
        ]

    def __call__(self, smiles: str) -> float:
        """Scores a molecule using a Chemprop model or ensemble of models.

        :param smiles: A SMILES string.
        :return: The score of the molecule.
        """
        # Compute fingerprint
        if self.fingerprint_type is not None:
            fingerprint = compute_fingerprint(
                smiles, fingerprint_type=self.fingerprint_type
            )
        else:
            fingerprint = None

        # Make prediction
        return chemprop_predict_on_molecule_ensemble(
            models=self.models,
            smiles=smiles,
            fingerprint=fingerprint,
            scalers=self.scalers,
            h2o_solvents=self.h2o_solvents,
        )

class WaveLengthScorer(ChempropScorer):
    def __init__(
        self,
        model_path: Path,
        fingerprint_type: FINGERPRINT_TYPES | None = None,
        device: torch.device = torch.device("cpu"),
        wavelength_min: int = 420,
        wavelength_max: int = 750,
        h2o_solvents: bool = False,
    ) -> None:
        super().__init__(
            model_path=model_path,
            fingerprint_type=fingerprint_type,
            device=device,
            h2o_solvents=h2o_solvents,
        )
        self.wavelength_min = wavelength_min
        self.wavelength_max = wavelength_max

    def __call__(self, smiles: str) -> float:
        wavelength = super().__call__(smiles=smiles)

        if wavelength >= self.wavelength_min and wavelength <= self.wavelength_max:
            score = 1
        else:
            score = 0

        return score


def create_scorer(
    score_type: SCORE_TYPES,
    model_path: Path | None = None,
    fingerprint_type: FINGERPRINT_TYPES | None = None,
    device: torch.device = torch.device("cpu"),
    wavelength_color: WAVELENGTH_COLORS | None = None,
    h2o_solvents: bool = False,
) -> Scorer:
    """Creates a scorer object that scores a molecule.

    :param score_type: The type of score to use.
    :param model_path: For score types that are model-based ("random_forest" and "chemprop"), the corresponding
            model path should be a path to a directory of model checkpoints (ensemble)
            or to a specific PKL or PT file containing a trained model with a single output.
            For score types that are not model-based, the corresponding model path must be None.
    :param fingerprint_type: For score types that are model-based and require fingerprints as input, the corresponding
            fingerprint type should be the type of fingerprint (e.g., "rdkit").
            For model-based scores that don't require fingerprints or non-model-based scores,
            the corresponding fingerprint type must be None.
    :param device: The device on which to run the scorer.
    """
    if score_type == "qed":
        if model_path is not None:
            raise ValueError("QED does not use a model path.")

        if fingerprint_type is not None:
            raise ValueError("QED does not use fingerprints.")

        scorer = QEDScorer()
    if score_type == "clogp":
        if model_path is not None:
            raise ValueError("CLogP does not use a model path.")

        if fingerprint_type is not None:
            raise ValueError("CLogP does not use fingerprints.")

        scorer = CLogPScorer()
    elif score_type == "sp2_network":
        if model_path is not None:
            raise ValueError("sp2 length does not use a model path.")

        if fingerprint_type is not None:
            raise ValueError("sp2 length does not use fingerprints.")
        
        scorer = sp2NetworkScorer()

    elif score_type == "wavelength":
        if model_path is None:
            raise ValueError("Wavelength requires a model path.")
        if wavelength_color is None:
            scorer = WaveLengthScorer(model_path=model_path, fingerprint_type=fingerprint_type, device=device, h2o_solvents=h2o_solvents)
        else:
            wavelength_min, wavelength_max = WAVELENGTH_DICT[wavelength_color]
            scorer = WaveLengthScorer(model_path=model_path, fingerprint_type=fingerprint_type, device=device, wavelength_min=wavelength_min, wavelength_max=wavelength_max, h2o_solvents=h2o_solvents)

    elif score_type == "chemprop":
        if model_path is None:
            raise ValueError("Chemprop requires a model path.")

        scorer = ChempropScorer(
            model_path=model_path, fingerprint_type=fingerprint_type, device=device, h2o_solvents=h2o_solvents
        )
    elif score_type == "random_forest":
        if model_path is None:
            raise ValueError("Random forest requires a model path.")

        if fingerprint_type is None:
            raise ValueError("Random forest requires a fingerprint type.")

        scorer = SKLearnScorer(model_path=model_path, fingerprint_type=fingerprint_type)

    elif score_type == "npscore":
        if model_path is not None:
            raise ValueError("npscore does not use a model path.")

        if fingerprint_type is not None:
            raise ValueError("npscore does not use fingerprints.")

        scorer = NPScorer()

    elif score_type == "hsp90":
        if model_path is not None:
            raise ValueError("hsp90 does not use a model path.")

        if fingerprint_type is not None:
            raise ValueError("hsp90 does not use fingerprints.")

        scorer = HSP90Scorer()

    elif score_type == "gsk3b":
        if model_path is not None:
            raise ValueError("gsk3b does not use a model path.")

        if fingerprint_type is not None:
            raise ValueError("gsk3b does not use fingerprints.")

        scorer = GSK3BScorer()

    elif score_type == "gsk3b":
        if model_path is not None:
            raise ValueError("gsk3b does not use a model path.")

        if fingerprint_type is not None:
            raise ValueError("gsk3b does not use fingerprints.")

        scorer = GSK3BScorer()

    elif score_type == "jnk3":
        if model_path is not None:
            raise ValueError("jnk3 does not use a model path.")

        if fingerprint_type is not None:
            raise ValueError("jnk3 does not use fingerprints.")

        scorer = JNK3Scorer()

    elif score_type == "drd2":
        if model_path is not None:
            raise ValueError("drd2 does not use a model path.")

        if fingerprint_type is not None:
            raise ValueError("drd2 does not use fingerprints.")

        scorer = DRD2Scorer()

    elif score_type == "docking_fa7":
        if model_path is not None:
            raise ValueError("fa7 does not use a model path.")

        if fingerprint_type is not None:
            raise ValueError("fa7 does not use fingerprints.")

        scorer = DockingScorerFA7()

    elif score_type == "docking_parp1":
        if model_path is not None:
            raise ValueError("parp1 does not use a model path.")

        if fingerprint_type is not None:
            raise ValueError("parp1 does not use fingerprints.")

        scorer = DockingScorerPARP1()

    elif score_type == "docking_5ht1b":
        if model_path is not None:
            raise ValueError("5ht1b does not use a model path.")

        if fingerprint_type is not None:
            raise ValueError("5ht1b does not use fingerprints.")

        scorer = DockingScorer5HT1B()

    elif score_type == "docking_jak2":
        if model_path is not None:
            raise ValueError("jak2 does not use a model path.")

        if fingerprint_type is not None:
            raise ValueError("jak2 does not use fingerprints.")

        scorer = DockingScorerJAK2()

    elif score_type == "docking_braf":
        if model_path is not None:
            raise ValueError("braf does not use a model path.")

        if fingerprint_type is not None:
            raise ValueError("braf does not use fingerprints.")

        scorer = DockingScorerBRAF()

    else:
        raise ValueError(f"Score type {score_type} is not supported.")
    return scorer


class MoleculeScorer:
    def __init__(
        self,
        score_types: list[SCORE_TYPES],
        score_weights: ScoreWeights,
        model_paths: list[Path | None] | None = None,
        fingerprint_types: list[FINGERPRINT_TYPES | None] | None = None,
        h2o_solvents: bool = False,
        device: torch.device = torch.device("cpu"),
        smiles_to_scores: dict[str, list[float]] | None = None,
        wavelength_color: str | None = None,
    ) -> None:
        """Initialize the MoleculeScorer, which contains a collection of one or more individual scorers.

        :param score_types: List of types of scores to score molecules.
        :param score_weights: Weights for each scorer for defining the reward function.
        :param model_paths: For score types that are model-based ("random_forest" and "chemprop"), the corresponding
            model path should be a path to a directory of model checkpoints (ensemble)
            or to a specific PKL or PT file containing a trained model with a single output.
            For score types that are not model-based, the corresponding model path must be None.
            If all score types are not model-based, this argument can be None.
        :param fingerprint_types: For score types that are model-based and require fingerprints as input, the corresponding
            fingerprint type should be the type of fingerprint (e.g., "rdkit").
            For model-based scores that don't require fingerprints or non-model-based scores,
            the corresponding fingerprint type must be None.
            If all score types do not require fingerprints, this argument can be None.
        :param h2o_solvents: Whether to concatenate H2O solvent features with the molecule features during prediction.
        :param device: The device on which to run the scorer.
        :param smiles_to_scores: An optional dictionary mapping SMILES to precomputed scores.
        """
        # Save parameters
        self.score_weights = score_weights
        self.smiles_to_individual_scores = smiles_to_scores

        # Handle None model_paths and fingerprint_types
        if model_paths is None:
            model_paths = [None] * len(score_types)

        if fingerprint_types is None:
            fingerprint_types = [None] * len(score_types)

        # Create individual scorers
        self.scorers = [
            create_scorer(
                score_type=score_type,
                model_path=model_path,
                fingerprint_type=fingerprint_type,
                device=device,
                wavelength_color=wavelength_color,
                h2o_solvents=h2o_solvents,
            )
            for score_type, model_path, fingerprint_type in zip(
                score_types, model_paths, fingerprint_types
            )
        ]

        # Initialize a cache for molecule scores
        self.smiles_to_score: dict[str, float] = {}

    @property
    def num_scores(self) -> int:
        """Returns the number of scores."""
        return self.score_weights.num_weights

    def compute_individual_scores(self, smiles: str) -> list[float]:
        """Computes the individual scores of a molecule (with caching).

        :param smiles: A SMILES string.
        :return: A list of individual scores.
        """
        if smiles in self.smiles_to_individual_scores:
            individual_scores = self.smiles_to_individual_scores[smiles]
        else:
            individual_scores = [scorer(smiles) for scorer in self.scorers]
            self.smiles_to_individual_scores[smiles] = individual_scores

        return individual_scores

    def __call__(self, smiles: str) -> float:
        """Scores a molecule using a collection of scorers.

        :param smiles: A SMILES string.
        :return: The score of the molecule.
        """
        # Check if score is cached
        if smiles in self.smiles_to_score:
            return self.smiles_to_score[smiles]

        # Look up individual scores or compute the scores and cache them
        individual_scores = self.compute_individual_scores(smiles=smiles)

        # Compute weighted average score
        score = sum(
            individual_score * signed_weight
            for individual_score, signed_weight in zip(
                individual_scores, self.score_weights.signed_weights
            )
        )

        # Cache score
        self.smiles_to_score[smiles] = score

        return score
