import csv
import math
import sys
from pathlib import Path

import numpy as np

csv.field_size_limit(min(sys.maxsize, 2**31 - 1))

def read_cases(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if "test_case" not in (reader.fieldnames or ()):
            raise ValueError(f"{path}: expected a test_case column")
        rows = list(reader)
    ids = [row["test_case"] for row in rows]
    if not ids or any(not key or not key.strip() for key in ids) or len(set(ids)) != len(ids):
        raise ValueError(f"{path}: expected a nonempty suite with unique, nonblank test identifiers")
    return rows

def field(rows, name):
    values = []
    for row in rows:
        value = row.get(name)
        if value is None or not value.strip():
            raise ValueError(f"Missing {name} for {row['test_case']}")
        values.append(value)
    return values

def read_pairs(path, ids, columns, *, diagonal=1.0, bounds=None):
    n = len(ids)
    indices = {name: i for i, name in enumerate(ids)}
    matrix = np.full((n, n), np.nan)
    seen = 0
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = set(reader.fieldnames or ())
        key = next((candidate for candidate in columns if candidate in fields), None)
        if key is None or not {"test_case_1", "test_case_2"} <= fields:
            raise ValueError(f"{path}: expected test_case_1, test_case_2 and a column in {columns}")
        for line, row in enumerate(reader, 2):
            try:
                i, j = indices[row["test_case_1"]], indices[row["test_case_2"]]
                value = float(row[key])
            except (KeyError, ValueError, TypeError) as exc:
                raise ValueError(f"{path}:{line}: unrecognized case or invalid {key}") from exc
            if not math.isfinite(value) or (bounds and not bounds[0] - 1e-7 <= value <= bounds[1] + 1e-7):
                raise ValueError(f"{path}:{line}: {key} outside its domain")
            if i == j:
                continue
            if np.isnan(matrix[i, j]):
                matrix[i, j] = matrix[j, i] = value
                seen += 1
            elif not math.isclose(matrix[i, j], value, abs_tol=1e-7, rel_tol=1e-7):
                raise ValueError(f"{path}:{line}: conflicting values for the same pair")
    expected = n * (n - 1) // 2
    if seen != expected:
        raise ValueError(f"{path}: {seen} of {expected} unordered pairs present for this suite")
    np.fill_diagonal(matrix, diagonal)
    return matrix
