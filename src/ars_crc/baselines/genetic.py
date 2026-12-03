import math
import numpy as np
from scipy.sparse import csr_matrix

ATM_COLUMNS = {"ATM-Combined": "combined_similarity", "ATM-TreeEdit": "tree_edit_distance_similarity"}

def similarity_matrix(pair_values, *, ltm, cosine_distance=False):
    matrix = np.asarray(pair_values, dtype=np.float64)
    if ltm:
        cosine = 1.0 - matrix if cosine_distance else matrix
        matrix = 1.0 - np.arccos(np.clip(cosine, -1, 1)) / np.pi
    upper = np.triu(matrix, k=1)
    return csr_matrix(upper)

def select(matrix, percent, seed):
    from pymoo.algorithms.soo.nonconvex.ga import GA
    from pymoo.factory import get_mutation
    from pymoo.optimize import minimize
    from pymoo.util.termination.f_tol_single import SingleObjectiveSpaceToleranceTermination
    from .operators import BinaryCrossover, InitialSampling, SubsetProblem

    n = matrix.shape[0]
    count = round(n * percent / 100)
    if count == 0 or count == n:
        return np.arange(count, dtype=int)
    problem = SubsetProblem(np.arange(n), count, matrix)
    algorithm = GA(pop_size=min(100, math.comb(n, count)), sampling=InitialSampling(),
                   crossover=BinaryCrossover(), mutation=get_mutation("perm_inv", prob=0.01),
                   eliminate_duplicates=True)
    termination = SingleObjectiveSpaceToleranceTermination(tol=0.0025, n_last=30, nth_gen=5, n_max_gen=1000)
    result = minimize(problem, algorithm, termination, seed=seed, verbose=False)
    if result.X is None:
        raise ValueError("GA did not produce a feasible subset")
    chosen = np.flatnonzero(result.X)
    if len(chosen) != count:
        raise ValueError("GA failed to satisfy the test budget")
    return chosen
