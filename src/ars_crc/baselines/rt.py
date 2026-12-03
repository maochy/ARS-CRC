import numpy as np


def select(cases, budget_percent, seed):
    count = round(len(cases) * (budget_percent / 100))
    indices = np.random.RandomState(seed).choice(len(cases), size=count, replace=False)
    return [cases[int(i)] for i in indices]
