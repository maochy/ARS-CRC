import numpy as np
from pymoo.core.crossover import Crossover
from pymoo.core.problem import Problem
from pymoo.core.sampling import Sampling


class InitialSampling(Sampling):
    def _do(self, problem, n_samples, **kwargs):
        X = np.full((n_samples, problem.n_var), False, dtype=bool)
        for k in range(n_samples):
            I = np.random.permutation(problem.n_var)[:problem.n_max]
            X[k, I] = True
        return X


class SubsetProblem(Problem):
    def __init__(self, L, n_max, sim_matrix):
        super().__init__(n_var=len(L), n_obj=1, n_constr=1)
        self.L = L
        self.n_max = n_max
        self.sim_matrix = sim_matrix

    def _evaluate(self, x, out, *args, **kwargs):
        indexes = np.array([np.where(idx) for idx in x])
        out["F"] = np.zeros(x.shape[0])
        for i, idx in enumerate(indexes):
            f_matrix = self.sim_matrix[np.ix_(idx[0], idx[0])]
            out["F"][i] = np.maximum(np.max(f_matrix.power(2), axis=0).toarray(),
                                     np.max(f_matrix.power(2), axis=1).reshape(1,
                                                                               self.n_max).toarray()).sum() / self.n_max
        out["G"] = (self.n_max - np.sum(x, axis=1)) ** 2


class BinaryCrossover(Crossover):
    def __init__(self):
        super().__init__(2, 1, prob=0.9)

    def _do(self, problem, X, **kwargs):
        n_parents, n_matings, n_var = X.shape
        _X = np.full((self.n_offsprings, n_matings, problem.n_var), False)
        for k in range(n_matings):
            p1, p2 = X[0, k], X[1, k]
            both_are_true = np.logical_and(p1, p2)
            _X[0, k, both_are_true] = True
            n_remaining = problem.n_max - np.sum(both_are_true)
            I = np.where(np.logical_xor(p1, p2))[0]
            S = I[np.random.permutation(len(I))][:n_remaining]
            _X[0, k, S] = True
        return _X
