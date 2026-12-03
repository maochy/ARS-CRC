from .genetic import ATM_COLUMNS, similarity_matrix
from ..io import read_pairs

def prepare(method, ids, pair_file):
    if pair_file is None:
        raise ValueError(f"{method} requires --pairs with the upstream {ATM_COLUMNS[method]} values")
    raw = read_pairs(pair_file, ids, (ATM_COLUMNS[method],), bounds=(0, 1))
    return similarity_matrix(raw, ltm=False)
