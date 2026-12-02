"""
Standalone DRD2 (Dopamine Receptor D2) oracle.

Extracted from PyTDC (https://github.com/mims-harvard/TDC) so you can score
molecules without installing `PyTDC` -- and, unlike PyTDC, without needing a
compatible scikit-learn either.

Faithful to TDC's implementation:
  * tdc/chem_utils/oracle/oracle.py  ->  drd2() / fingerprints_from_mol()
  * tdc/oracles.py                   ->  Oracle.__call__ semantics
  * tdc/utils/load.py                ->  oracle_download_wrapper()

The model is the DRD2 activity classifier from Olivecrona et al., "Molecular
de-novo design through deep reinforcement learning" (the REINVENT `clf.pkl`):
an RBF-kernel SVM with Platt-scaled probabilities, returning P(active) in
[0, 1].

Note this oracle differs from TDC's GSK3B/JNK3 oracles in BOTH halves:

  * Fingerprint: feature-based Morgan *counts* (FCFP6) -- radius 3,
    useCounts=True, useFeatures=True -- hash-folded into 2048 bins modulo
    2048, with collisions summed. Not the plain 2048-bit ECFP those two use,
    and the entries are counts (up to ~15), not bits.
  * Model: a support-vector machine, not a random forest.

Usage
-----
    from drd2_oracle import drd2

    drd2("CC(=O)Oc1ccccc1C(=O)O")        # -> 0.001
    drd2(["CCO", "c1ccccc1", "bad!!!"])  # -> [0.0, 0.0, 0.0]

or, keeping TDC's object-style call sites unchanged:

    from drd2_oracle import Oracle
    oracle = Oracle("DRD2")
    oracle(smiles_list)

The checkpoint is downloaded once from Harvard Dataverse (the same place
PyTDC fetches it from) into ./oracle/, the path PyTDC uses -- so an existing
TDC cache is reused rather than re-downloaded. Override the location with the
TDC_ORACLE_PATH environment variable.
"""

from __future__ import annotations

import contextlib
import os
import pickle
import sys
from typing import Iterable, Iterator, List, Sequence, Union

import numpy as np

__all__ = [
    "drd2",
    "DRD2Oracle",
    "Oracle",
    "download_drd2_model",
    "load_svm",
    "disable_rdkit_logging",
]


# --------------------------------------------------------------------------- #
# Checkpoint download (mirrors tdc/utils/load.py + tdc/metadata.py)
# --------------------------------------------------------------------------- #

DATAVERSE_URL = "https://dataverse.harvard.edu/api/access/datafile/"

# tdc/metadata.py :: oracle2id. The two files are the same model; "_current"
# is TDC's re-pickle for scikit-learn >= 0.24. We can read either one, and
# prefer whichever is already cached.
_ORACLE2ID = {
    "drd2_current": 6413411,
    "drd2": 4178625,
}

ORACLE_PATH = os.environ.get("TDC_ORACLE_PATH", "oracle")


def download_drd2_model(path: str = None) -> str:
    """Return a local path to the DRD2 checkpoint, downloading it if needed."""
    import urllib.request

    path = ORACLE_PATH if path is None else path
    os.makedirs(path, exist_ok=True)

    # Reuse an existing copy (including one left by a PyTDC install).
    for name in _ORACLE2ID:
        local = os.path.join(path, name + ".pkl")
        if os.path.exists(local) and os.path.getsize(local) > 0:
            return local

    name = "drd2_current"
    local = os.path.join(path, name + ".pkl")
    url = DATAVERSE_URL + str(_ORACLE2ID[name])
    print(f"Downloading DRD2 oracle from {url} ...", file=sys.stderr)

    tmp = local + ".part"
    try:
        with urllib.request.urlopen(url, timeout=120) as resp, open(tmp, "wb") as f:
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                f.write(chunk)
        if os.path.getsize(tmp) == 0:
            raise RuntimeError("downloaded file is empty")
        os.replace(tmp, local)
    except Exception as exc:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise RuntimeError(
            f"Could not download the DRD2 checkpoint from {url} ({exc}). "
            f"Harvard Dataverse is occasionally down or blocked by a proxy; "
            f"you can also download that URL by hand and save it as {local}."
        ) from exc

    print(f"Saved to {local}", file=sys.stderr)
    return local


# --------------------------------------------------------------------------- #
# scikit-learn-free loading of the pickled SVC
# --------------------------------------------------------------------------- #


class _Stub:
    """Inert stand-in for an sklearn class; just captures pickled state."""

    def __init__(self, *args, **kwargs):
        self._init_args = args

    def __setstate__(self, state):
        if isinstance(state, dict):
            self.__dict__.update(state)
        else:
            self._state = state


_STUB_CACHE: dict = {}
_ALLOWED_MODULES = ("builtins", "copyreg", "_codecs")


class _RestrictedUnpickler(pickle.Unpickler):
    """Unpickler that reconstructs numpy data but neuters sklearn/scipy globals.

    Anything outside numpy, a short builtins allowlist and the sklearn/scipy
    namespaces raises, so the checkpoint cannot execute arbitrary code.
    """

    def find_class(self, module, name):
        if module.startswith("numpy") or module in _ALLOWED_MODULES:
            return super().find_class(module, name)
        if module.startswith("sklearn") or module.startswith("scipy"):
            key = (module, name)
            if key not in _STUB_CACHE:
                _STUB_CACHE[key] = type(name, (_Stub,), {"__module__": module})
            return _STUB_CACHE[key]
        raise pickle.UnpicklingError(
            f"refusing to load unexpected global {module}.{name} from the checkpoint"
        )


def _first_attr(obj, *names):
    """Fetch the first attribute that exists; sklearn renamed several of these.

    `probA_` became `_probA` around sklearn 1.0, and the public
    `dual_coef_` / `intercept_` carry the opposite sign to the libsvm-internal
    `_dual_coef_` / `_intercept_` for binary problems, so the order here
    matters: internal names first.
    """
    for name in names:
        if hasattr(obj, name):
            value = getattr(obj, name)
            if value is not None:
                return value
    raise AttributeError(
        f"the checkpoint has none of the expected attributes {names}; it may "
        f"not be a pickled sklearn SVC")


class SupportVectorMachine:
    """Inference-only reader for a pickled binary SVC with probabilities.

    Reproduces libsvm's `predict_proba`, including the Wu-Lin coupling step
    that a plain Platt sigmoid would miss.
    """

    # libsvm: multiclass_probability() constants
    _MIN_PROB = 1e-7
    _EPS = 0.005 / 2  # 0.005 / k, k = 2
    _MAX_ITER = 100  # max(100, k)

    def __init__(self, support_vectors, dual_coef, intercept, gamma, prob_a,
                 prob_b, classes, kernel="rbf"):
        self.support_vectors = np.ascontiguousarray(support_vectors,
                                                    dtype=np.float64)
        self.dual_coef = np.ravel(np.asarray(dual_coef, dtype=np.float64))
        self.intercept = float(np.ravel(intercept)[0])
        self.gamma = float(gamma)
        self.prob_a = float(np.ravel(prob_a)[0])
        self.prob_b = float(np.ravel(prob_b)[0])
        self.classes_ = np.asarray(classes)
        self.kernel = kernel

        if self.support_vectors.shape[0] != self.dual_coef.shape[0]:
            raise ValueError(
                f"support vectors ({self.support_vectors.shape[0]}) and dual "
                f"coefficients ({self.dual_coef.shape[0]}) disagree")

    # -- construction ------------------------------------------------------ #

    @classmethod
    def from_pickle(cls, path: str) -> "SupportVectorMachine":
        with open(path, "rb") as f:
            obj = _RestrictedUnpickler(f).load()

        if hasattr(obj, "estimators_"):
            raise ValueError(
                f"{path} holds a tree ensemble, not an SVM. TDC's GSK3B and "
                f"JNK3 checkpoints are random forests -- use the matching "
                f"oracle module for those.")

        support_vectors = getattr(obj, "support_vectors_", None)
        if support_vectors is None:
            raise ValueError(
                f"{path} does not look like a pickled SVC (no support_vectors_ "
                f"attribute). If you replaced the cached file, delete it and "
                f"let the module re-download.")
        if not isinstance(support_vectors, np.ndarray):
            raise ValueError(
                "this checkpoint stores sparse support vectors, which this "
                "reader does not handle; please open an issue or load it with "
                "a compatible scikit-learn instead.")

        kernel = getattr(obj, "kernel", "rbf")
        if kernel not in ("rbf", "linear"):
            raise ValueError(
                f"unsupported SVM kernel {kernel!r}; only 'rbf' and 'linear' "
                f"are implemented here")

        # Internal (libsvm-signed) arrays first, public names as fallback.
        return cls(
            support_vectors=support_vectors,
            dual_coef=_first_attr(obj, "_dual_coef_", "dual_coef_"),
            intercept=_first_attr(obj, "_intercept_", "intercept_"),
            gamma=_first_attr(obj, "_gamma", "gamma"),
            prob_a=_first_attr(obj, "_probA", "probA_"),
            prob_b=_first_attr(obj, "_probB", "probB_"),
            classes=getattr(obj, "classes_", np.array([0, 1])),
            kernel=kernel,
        )

    # -- inference --------------------------------------------------------- #

    def decision_values(self, X: np.ndarray, chunk: int = 512) -> np.ndarray:
        """libsvm-signed decision values (the negative of sklearn's
        `decision_function` for a binary problem)."""
        X = np.ascontiguousarray(X, dtype=np.float64)
        sv = self.support_vectors
        out = np.empty(X.shape[0], dtype=np.float64)

        if self.kernel == "rbf":
            sv_sq = (sv**2).sum(axis=1)
        for start in range(0, X.shape[0], chunk):
            block = X[start:start + chunk]
            if self.kernel == "rbf":
                d2 = ((block**2).sum(axis=1)[:, None] - 2.0 * (block @ sv.T) +
                      sv_sq[None, :])
                np.maximum(d2, 0.0, out=d2)  # guard tiny negative round-off
                k = np.exp(-self.gamma * d2)
            else:  # linear
                k = block @ sv.T
            out[start:start + chunk] = k @ self.dual_coef + self.intercept
        return out

    def _sigmoid(self, dec: np.ndarray) -> np.ndarray:
        """libsvm sigmoid_predict(), written to avoid overflow as libsvm does."""
        f = dec * self.prob_a + self.prob_b
        return np.where(f >= 0,
                        np.exp(-np.abs(f)) / (1.0 + np.exp(-np.abs(f))),
                        1.0 / (1.0 + np.exp(-np.abs(f))))

    def _couple(self, p01: np.ndarray) -> np.ndarray:
        """libsvm multiclass_probability() specialised to k = 2.

        Vectorised over samples; each sample's iteration stops independently
        once its error drops below eps, exactly as the scalar C loop does.
        """
        n = p01.shape[0]
        r01 = p01
        r10 = 1.0 - p01
        q00 = r10 * r10
        q11 = r01 * r01
        q01 = -r10 * r01
        q_row = ((q00, q01), (q01, q11))
        q_diag = (q00, q11)

        p = np.full((n, 2), 0.5, dtype=np.float64)
        for _ in range(self._MAX_ITER):
            qp0 = q00 * p[:, 0] + q01 * p[:, 1]
            qp1 = q01 * p[:, 0] + q11 * p[:, 1]
            pqp = p[:, 0] * qp0 + p[:, 1] * qp1
            active = np.maximum(np.abs(qp0 - pqp), np.abs(qp1 - pqp)) >= self._EPS
            if not active.any():
                break
            qp = [qp0, qp1]
            for t in (0, 1):
                diff = np.where(active, (-qp[t] + pqp) / q_diag[t], 0.0)
                p[:, t] += diff
                pqp = (pqp + diff * (diff * q_diag[t] + 2.0 * qp[t])) / (
                    1.0 + diff) / (1.0 + diff)
                for j in (0, 1):
                    qp[j] = (qp[j] + diff * q_row[t][j]) / (1.0 + diff)
                    p[:, j] /= (1.0 + diff)
        return p

    def _positive_column(self) -> int:
        classes = list(self.classes_)
        if len(classes) != 2:
            raise ValueError(
                f"expected a binary classifier, got classes {classes}")
        for target in (1, 1.0, True, "1"):
            if target in classes:
                return classes.index(target)
        return 1

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Class probabilities, column order matching `classes_`."""
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2:
            raise ValueError(f"expected a 2-D feature matrix, got shape {X.shape}")
        dec = self.decision_values(X)
        p01 = np.clip(self._sigmoid(dec), self._MIN_PROB, 1.0 - self._MIN_PROB)
        return self._couple(p01)

    def predict_proba_positive(self, X: np.ndarray) -> np.ndarray:
        """P(active) for each row of X -- TDC's predict_proba(...)[:, 1]."""
        return self.predict_proba(X)[:, self._positive_column()]

    @property
    def n_support_vectors(self) -> int:
        return int(self.support_vectors.shape[0])


def load_svm(path: str = None) -> SupportVectorMachine:
    """Load the DRD2 SVM, downloading the checkpoint if necessary."""
    return SupportVectorMachine.from_pickle(path or download_drd2_model())


# --------------------------------------------------------------------------- #
# Fingerprint (mirrors tdc/chem_utils/oracle/oracle.py::fingerprints_from_mol)
# --------------------------------------------------------------------------- #

_FP_RADIUS = 3
_FP_SIZE = 2048
_morgan_generator = None

# Invalid SMILES are routine when scoring generated molecules, and RDKit's
# C++ logger writes a four-line parse error to stderr for each one. The
# oracle silences that only while it parses, so the rest of your RDKit
# logging is untouched. Set DRD2_RDKIT_LOGS=1 to keep the messages.
_SILENCE_RDKIT_DEFAULT = os.environ.get("DRD2_RDKIT_LOGS",
                                        "").strip().lower() not in {
                                            "1", "true", "yes", "on"
                                        }


@contextlib.contextmanager
def _rdkit_quiet(enabled: bool = True) -> Iterator[None]:
    """Suppress RDKit's native log output for the duration of the block."""
    if not enabled:
        yield
        return

    from rdkit import rdBase

    blocker = getattr(rdBase, "BlockLogs", None)
    if blocker is not None and hasattr(blocker, "__enter__"):
        with blocker():
            yield
        return
    if blocker is not None:
        handle = blocker()  # older RDKit: logs stay blocked while alive
        try:
            yield
        finally:
            del handle
        return

    from rdkit import RDLogger  # last resort: toggle the Python-side logger

    RDLogger.DisableLog("rdApp.*")
    try:
        yield
    finally:
        RDLogger.EnableLog("rdApp.*")


def disable_rdkit_logging() -> None:
    """Turn off RDKit's logging process-wide.

    The oracle does not need this -- it silences its own parsing already.
    Use it if other parts of your pipeline parse generated SMILES too.
    """
    from rdkit import RDLogger

    RDLogger.DisableLog("rdApp.*")


def fingerprints_from_mol(mol) -> np.ndarray:
    """Feature-based Morgan count fingerprint, folded into 2048 bins.

    Matches TDC exactly: radius 3, useCounts=True, useFeatures=True, hashed
    ids reduced modulo 2048 with colliding counts summed. Uses RDKit's
    MorganGenerator with feature atom invariants when available -- the legacy
    AllChem.GetMorganFingerprint that TDC calls is deprecated in recent
    RDKit -- and produces identical vectors either way.
    """
    global _morgan_generator
    if _morgan_generator is None:
        try:
            from rdkit.Chem import rdFingerprintGenerator

            _morgan_generator = rdFingerprintGenerator.GetMorganGenerator(
                radius=_FP_RADIUS,
                fpSize=_FP_SIZE,
                atomInvariantsGenerator=rdFingerprintGenerator.
                GetMorganFeatureAtomInvGen(),
            )
        except Exception:
            _morgan_generator = False  # fall back to the legacy API

    if _morgan_generator:
        fp = _morgan_generator.GetSparseCountFingerprint(mol)
    else:
        from rdkit.Chem import AllChem

        fp = AllChem.GetMorganFingerprint(mol,
                                          _FP_RADIUS,
                                          useCounts=True,
                                          useFeatures=True)

    nfp = np.zeros((1, _FP_SIZE), dtype=np.int32)
    for idx, value in fp.GetNonzeroElements().items():
        nfp[0, idx % _FP_SIZE] += int(value)
    return nfp


# --------------------------------------------------------------------------- #
# Oracle
# --------------------------------------------------------------------------- #


class DRD2Oracle:
    """DRD2 activity oracle: SMILES -> P(active) in [0, 1].

    Accepts a single SMILES string or a list of them. Invalid SMILES score
    0.0, as in PyTDC.

    Args:
        path: directory for the cached model checkpoint.
        num_max_call: optional budget; raises ValueError once exceeded
            (TDC uses this for benchmark fairness).
        silence_rdkit: suppress RDKit's parse-error spam for invalid SMILES.
            Scoped to this oracle's own parsing, so logging elsewhere in your
            code is unaffected. Defaults to True (DRD2_RDKIT_LOGS=1 to keep
            the messages).
    """

    def __init__(self,
                 path: str = None,
                 num_max_call: int = None,
                 silence_rdkit: bool = None):
        self.path = ORACLE_PATH if path is None else path
        self.num_max_call = num_max_call
        self.silence_rdkit = (_SILENCE_RDKIT_DEFAULT
                              if silence_rdkit is None else silence_rdkit)
        self.num_called = 0
        self.default_property = 0.0
        self._model = None

    @property
    def model(self) -> SupportVectorMachine:
        if self._model is None:
            self._model = SupportVectorMachine.from_pickle(
                download_drd2_model(self.path))
        return self._model

    # -- scoring ----------------------------------------------------------- #

    def score_one(self, smiles: str) -> float:
        from rdkit import Chem

        # TDC's drd2() uses MolFromSmiles directly, without the extra
        # sanitization pass its kinase oracles do; kept identical here.
        with _rdkit_quiet(self.silence_rdkit):
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                return self.default_property
            try:
                fp = fingerprints_from_mol(mol)
            except Exception:
                return self.default_property
        return float(self.model.predict_proba_positive(fp)[0])

    def score_many(self, smiles_list: Sequence[str]) -> List[float]:
        """Batched scoring: one kernel evaluation for all valid molecules."""
        from rdkit import Chem

        fps, valid_idx = [], []
        with _rdkit_quiet(self.silence_rdkit):
            for i, smi in enumerate(smiles_list):
                mol = Chem.MolFromSmiles(smi)
                if mol is None:
                    continue
                try:
                    fps.append(fingerprints_from_mol(mol)[0])
                    valid_idx.append(i)
                except Exception:
                    continue

        scores = [self.default_property] * len(smiles_list)
        if fps:
            probs = self.model.predict_proba_positive(np.asarray(fps))
            for i, p in zip(valid_idx, probs):
                scores[i] = float(p)
        return scores

    # -- call -------------------------------------------------------------- #

    def _check_budget(self, n: int) -> None:
        if self.num_max_call is not None and self.num_called + n > self.num_max_call:
            raise ValueError(
                "The maximum number of oracle calls is reached! The maximum is: "
                f"{self.num_max_call}. The current requested call (plus "
                f"accumulated calls) is: {self.num_called + n}")
        self.num_called += n

    def __call__(
        self, smiles: Union[str, Iterable[str]]
    ) -> Union[float, List[float]]:
        if isinstance(smiles, str):
            self._check_budget(1)
            return self.score_one(smiles)

        smiles_list = list(smiles)
        self._check_budget(len(smiles_list))
        return self.score_many(smiles_list)


# Module-level singleton, so `drd2(...)` loads the model once and reuses it.
_default_oracle = DRD2Oracle()


def drd2(smiles: Union[str, Iterable[str]]) -> Union[float, List[float]]:
    """Evaluate the DRD2 score of a SMILES string or list of SMILES strings."""
    return _default_oracle(smiles)


def Oracle(name: str = "DRD2", **kwargs) -> DRD2Oracle:
    """Drop-in stand-in for `tdc.Oracle`, restricted to DRD2."""
    if name.lower().replace("_", "").replace("-", "") not in {"drd2", "drd"}:
        raise ValueError(
            f"This standalone module only provides the DRD2 oracle, not {name!r}."
        )
    return DRD2Oracle(**kwargs)


if __name__ == "__main__":
    demo = [
        "CC(=O)Oc1ccccc1C(=O)O",  # aspirin
        "Cn1cnc2c1c(=O)n(C)c(=O)n2C",  # caffeine
        "Clc1ccccc1C(=O)Nc1ccc(cc1)N1CCN(CC1)CCCO",  # aryl-piperazine, DRD2-like
        "not_a_molecule",  # invalid -> 0.0
    ]
    print(f"SVM: {_default_oracle.model.n_support_vectors} support vectors")
    for smi, score in zip(demo, drd2(demo)):
        print(f"{score:.3f}  {smi}")
