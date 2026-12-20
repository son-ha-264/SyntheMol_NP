"""#Circles metric for numpy bit-vector fingerprints."""
import random
import numpy as np

def divide(n, iterable):
    """Split into n contiguous chunks; earlier chunks absorb the remainder."""
    seq = list(iterable)
    q, r = divmod(len(seq), n)
    stop = 0
    for i in range(n):
        start = stop
        stop += q + (i < r)
        yield iter(seq[start:stop])


def similarity_matrix_tanimoto(a, b):
    """Pairwise Tanimoto between two collections of binary numpy vectors.

    Returns an array of shape (len(a), len(b)).
    """
    A = np.atleast_2d(np.asarray(a, dtype=np.float32))
    B = np.atleast_2d(np.asarray(b, dtype=np.float32))

    inter = A @ B.T
    denom = A.sum(axis=1)[:, None] + B.sum(axis=1)[None, :] - inter
    # two all-zero fingerprints -> similarity 0, matching RDKit
    return np.divide(inter, denom, out=np.zeros_like(inter), where=denom > 0)


class NCircles:
    def __init__(self, threshold=0.75):
        self.sim_mat_func = similarity_matrix_tanimoto
        self.t = threshold

    def get_circles(self, args):
        vecs, sim_mat_func, t = args

        circs = []
        for vec in vecs:
            if circs:
                dists = 1.0 - sim_mat_func([vec], circs)
                if dists.min() <= t:
                    continue
            circs.append(vec)
        return circs

    def measure(self, vecs, n_chunk=64):
        vecs = [np.asarray(v) for v in vecs]
        for i in range(3):
            n = max(1, n_chunk // (2 ** i))
            vecs_list = [list(c) for c in divide(n, vecs)]
            args = zip(vecs_list,
                       [self.sim_mat_func] * len(vecs_list),
                       [self.t] * len(vecs_list))
            circs_list = list(map(self.get_circles, args))
            vecs = [c for ls in circs_list for c in ls]
            random.shuffle(vecs)
        vecs = self.get_circles((vecs, self.sim_mat_func, self.t))
        return len(vecs)


    def get_circles_fast(self, vecs, t=None):
        """Same result as get_circles, but keeps the accepted set stacked.

        Avoids rebuilding an (n_kept x n_bits) array for every candidate.
        """
        t = self.t if t is None else t
        if not len(vecs):
            return []

        kept = np.empty((0, len(vecs[0])), dtype=np.float32)
        kept_pop = np.empty(0, dtype=np.float32)
        out = []

        for vec in vecs:
            v = np.asarray(vec, dtype=np.float32)
            if len(out):
                inter = kept @ v
                denom = kept_pop + v.sum() - inter
                sims = np.divide(inter, denom,
                                 out=np.zeros_like(inter), where=denom > 0)
                if (1.0 - sims).min() <= t:
                    continue
            kept = np.vstack([kept, v])
            kept_pop = np.append(kept_pop, v.sum())
            out.append(vec)
        return out