"""Contains constants shared throughout synthemol."""
from importlib import resources
from typing import Literal

from rdkit.Chem import Mol
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor


CHEMICAL_SPACES = Literal["real", "wuxi", "custom"]
CHEMBL_SMILES_COL = "Smiles"
REAL_SPACE_SIZE = 31507987117  # As of August 30, 2022, in the 2022 q1-2 REAL space
REAL_REACTION_COL = "reaction"
REAL_BUILDING_BLOCK_COLS = ["reagent1", "reagent2", "reagent3", "reagent4"]
REAL_BUILDING_BLOCK_ID_COL = "reagent_id"
REAL_TYPE_COL = "Type"
REAL_SMILES_COL = "smiles"
REAL_ID_COL = "id"
WUXI_GALAXI_SIZE = 16146071436  # As of the December 31, 2022, version of WuXi GalaXi
WUXI_SMILES_COL = "smiles"
WUXI_ID_COL = "id"
WUXI_BUILDING_BLOCK_SMILES_COL = "smiles"
WUXI_BUILDING_BLOCK_ID_COL = "wxid"
WUXI_BUILDING_BLOCK_SUBSET_COL = "subset"
WUXI_CORES_CORE_COL = "CORE"
WUXI_CORES_SMILES_COL = "SMILES"
WUXI_CORES_ID_COL = "WXID"
ID_COL = "reagent_id"
SMILES_COL = "smiles"
ACTIVITY_COL = "activity"
SCORE_COL = "score"
ROLLOUT_COL = "rollout_num"
FINGERPRINT_TYPES = Literal["rdkit", "morgan"]
MOLECULE_TYPE = str | Mol  # Either a SMILES string or an RDKit Mol object
SKLEARN_MODEL_TYPES = RandomForestClassifier | RandomForestRegressor
SKLEARN_MODEL_NAME_TYPES = Literal["random_forest"]
MODEL_TYPES = Literal["random_forest", "chemprop"]
SCORE_TYPES = Literal["random_forest", "chemprop", "qed", "clogp", "wavelength", "sp2_network", "npscore", "hsp90", "gsk3b", "drd2", "jnk3", "docking_fa7", "docking_parp1", "docking_5ht1b", "docking_jak2", "docking_braf"]
DATASET_TYPES = Literal["classification", "regression"]
RL_MODEL_TYPES = Literal["mlp", "chemprop"]
RL_PREDICTION_TYPES = Literal["classification", "regression"]
FEATURES_SIZE_MAPPING = {"rdkit": 200, "morgan": 2048}
OPTIMIZATION_TYPES = Literal["maximize", "minimize"]
WAVELENGTH_COLORS = Literal["blue", "green", "orange"]
WAVELENGTH_DICT = {'blue': [450, 495], 'green': [495, 570], 'yellow': [570, 590], 'orange': [590, 620]}
H2O_FEATURES = [0.681, 0.997, 1.062, 0.025] # SP, SdP, SA, SB from https://pubs.acs.org/doi/10.1021/acs.jcim.0c01203
OLD_REACTION_ORDER = [
    275592,
    22,
    11,
    527,
    2430,
    2708,
    240690,
    2230,
    2718,
    40,
    1458,
    271948,
    27,
]
OLD_REACTIONS = set(OLD_REACTION_ORDER)

# Path where data files are stored
with resources.path("synthemol", "resources") as resources_dir:
    DATA_DIR = resources_dir

# If using custom building blocks, replace BUILDING_BLOCKS_PATH and set REACTION_TO_BUILDING_BLOCKS_PATH to None
BUILDING_BLOCKS_PATH = None # DATA_DIR / "real" / "building_blocks.csv"
REACTION_TO_BUILDING_BLOCKS_PATH = None #DATA_DIR / "real" / "reaction_to_building_blocks.pkl"

# Path to t5 forward reaction model
import torch
T5_REACTION_MODEL_PATH = "/home/sonh/MAINCE_project/SyntheMol_NP/pretrained/rt5_ft_uspto_npl_custom_replay01_kl05/best"
T5_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
RETROFORMER_MODEL_PATH = "/home/sonh/MAINCE_project/SyntheMol_NP/pretrained/retroformer_10000reg"
FILTERED_LAMBDA = 0.1 # Higher lamb, more importance on scores, less importance on products difference
FILTERED_K = 5 # Limit to a certain number of products based on a filtering scheme
TOPK = 10
NUM_BEAMS = 10