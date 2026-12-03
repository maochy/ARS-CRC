from functools import partial
import numpy as np

from .baselines import art, atm, genetic, ltm, rt
from .io import field, read_pairs
from .representations import encode, pearson_matrix

METHODS = ("ARS-CRC", "RT", *art.COLUMNS, *genetic.ATM_COLUMNS,
           *(f"LTM-{family}" for family in ltm.MODELS))

def prepare(method, rows, settings, *, pairs=None, semantic_pairs=None, structural_pairs=None,
            model_path=None, device=None, batch_size=None, offline=False):
    ids = [row["test_case"] for row in rows]
    options = dict(model_path=model_path, device=device, batch_size=batch_size, offline=offline)
    if method != "ARS-CRC" and (semantic_pairs or structural_pairs):
        raise ValueError("--semantic-pairs and --structural-pairs belong to ARS-CRC")
    if method in ("RT", "ARS-CRC") and pairs is not None:
        raise ValueError(f"{method} does not use --pairs")
    if method == "RT":
        return partial(rt.select, range(len(ids)))
    if method in art.COLUMNS:
        if pairs is None:
            matrix = art.distances(rows, method)
        elif method == "NCD-ART":
            matrix = read_pairs(pairs, ids, (art.COLUMNS[method],), diagonal=0)
        else:
            sim = read_pairs(pairs, ids, (art.COLUMNS[method],), bounds=(0, 1))
            matrix = 1 - np.clip(sim, 0, 1)
        return partial(art.select, matrix, candidate_size=settings.candidate_size)
    if method in genetic.ATM_COLUMNS:
        return partial(genetic.select, atm.prepare(method, ids, pairs))
    if method.startswith("LTM-") and method[4:] in ltm.MODELS:
        matrix = ltm.prepare(method[4:], ids, rows, pairs, settings, options)
        return partial(genetic.select, matrix)
    if method == "ARS-CRC":
        if semantic_pairs is None:
            vectors = encode(field(rows, "test_code"), "CodeGPT", settings, **options)
            semantic = pearson_matrix(vectors)
        else:
            semantic = read_pairs(semantic_pairs, ids, ("similarity", "pearson"), bounds=(-1, 1))
        if structural_pairs is None:
            from .main_algorithm.treecen import structural_similarity
            structural = structural_similarity(ids, field(rows, "test_code"), settings)
        else:
            structural = read_pairs(structural_pairs, ids, ("Cosine_Similarity", "cosine_similarity"), bounds=(-1, 1))
        from .main_algorithm.selection import ARSCRC
        return ARSCRC(semantic, structural, settings).select
    raise ValueError(f"Unknown method: {method}")

def trials(select, ids, budgets, runs, first_seed):
    result = []
    for budget in budgets:
        count = round(len(ids) * budget / 100)
        for run in range(runs):
            seed = first_seed + run
            indices = [int(i) for i in select(budget, seed)]
            if (len(indices) != count or len(set(indices)) != count
                    or any(i < 0 or i >= len(ids) for i in indices)):
                raise RuntimeError("The selector returned an invalid subset")
            result.append({"budget_percent": budget, "run": run + 1, "seed": seed,
                           "selected_count": count, "selected": [ids[i] for i in indices]})
    return result
