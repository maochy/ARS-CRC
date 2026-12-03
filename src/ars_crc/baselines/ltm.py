import csv
from pathlib import Path

from .genetic import similarity_matrix
from ..io import field, read_pairs
from ..representations import cosine_matrix, encode

MODELS = ("CodeBERT", "GraphCodeBERT", "UniXcoder", "CodeGPT")

def prepare(family, ids, rows, pair_file, settings, model_options):
    if pair_file is None:
        vectors = encode(field(rows, "test_code"), family, settings, **model_options)
        return similarity_matrix(cosine_matrix(vectors), ltm=True)
    with Path(pair_file).open(encoding="utf-8-sig", newline="") as stream:
        fields = set(next(csv.reader(stream), []))
    choices = ("cosine_distance", "cosine_similarity", "cosine")
    column = next((c for c in choices if c in fields), None)
    if column is None:
        raise ValueError(f"{pair_file}: expected a cosine column in {choices}")
    distance = column != "cosine_similarity"
    values = read_pairs(pair_file, ids, (column,), diagonal=0 if distance else 1,
                        bounds=(0, 2) if distance else (-1, 1))
    return similarity_matrix(values, ltm=True, cosine_distance=distance)
