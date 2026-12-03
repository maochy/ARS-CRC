import itertools
import re
import xml.etree.ElementTree as ET
import zlib

import numpy as np
from Levenshtein import distance as levenshtein, seqratio

from ..io import field

COLUMNS = {"LD-ART": "Levenshtein_Similarity", "NCD-ART": "NCD",
           "Jaccard-ART": "Jaccard_Similarity", "ASTLD-ART": "AST_Similarity"}

def _clean(text):
    text = re.sub(r"//.*", "", text)
    text = re.sub(r"/\*[\s\S]*?\*/", "", text)
    return re.sub(r"\s+", " ", text).strip()

def _jaccard_tokens(code):
    import javalang
    import nltk
    from nltk.corpus import wordnet
    from nltk.stem import WordNetLemmatizer

    lemma = WordNetLemmatizer()
    words = set()
    try:
        tokens = list(javalang.tokenizer.tokenize(code.replace("\n", " ").strip()))
    except javalang.tokenizer.LexerError as exc:
        raise ValueError("Jaccard preprocessing could not tokenize Java") from exc
    for tok in tokens:
        kind = type(tok).__name__
        if kind in ("Character", "String"):
            words.add("STR_")
        elif "Integer" in kind or "FloatingPoint" in kind:
            words.add("NUM_")
        elif kind == "Boolean":
            words.add("BOOL_")
        else:
            text = re.sub(r"([a-z]|\d)([A-Z])", r"\1 \2", tok.value).lower()
            for word, tag in nltk.pos_tag(nltk.word_tokenize(text)):
                pos = {"J": wordnet.ADJ, "V": wordnet.VERB, "R": wordnet.ADV}.get(tag[:1], wordnet.NOUN)
                words.add(lemma.lemmatize(word, pos=pos).lower())
    return words

def distances(rows, method):
    if method == "ASTLD-ART":
        items = []
        for row, xml in zip(rows, field(rows, "test_ast")):
            try:
                items.append([node.tag.replace("/", "") for node in ET.fromstring(xml).iter()])
            except ET.ParseError as exc:
                raise ValueError(f"Invalid test_ast for {row['test_case']}") from exc
    elif method == "Jaccard-ART":
        items = [_jaccard_tokens(code) for code in field(rows, "test_code")]
    else:
        items = [_clean(code) for code in field(rows, "test_code")]
    if method == "NCD-ART":
        items = [s.encode("utf-8") for s in items]
        lengths = [len(zlib.compress(s, level=1)) for s in items]
    matrix = np.zeros((len(rows), len(rows)), dtype=float)
    for i, j in itertools.combinations(range(len(rows)), 2):
        a, b = items[i], items[j]
        if method == "LD-ART":
            value = levenshtein(a, b) / max(len(a), len(b), 1)
        elif method == "NCD-ART":
            combined = len(zlib.compress(a + b, level=1))
            value = (combined - min(lengths[i], lengths[j])) / max(lengths[i], lengths[j])
        elif method == "Jaccard-ART":
            value = 1 - len(a & b) / len(a | b) if a or b else 1.0
        elif method == "ASTLD-ART":
            value = 1.0 - seqratio(a, b)
        else:
            raise ValueError(f"Unknown ART variant {method}")
        matrix[i, j] = matrix[j, i] = value
    return matrix

def select(matrix, percent, seed, candidate_size):
    n = len(matrix)
    count = round(n * percent / 100)
    if count == 0:
        return np.empty(0, dtype=int)
    rng = np.random.RandomState(seed)
    first = int(rng.choice(n))
    chosen = [first]
    remaining = np.delete(np.arange(n), first)
    nearest = matrix[:, first].copy()
    while len(chosen) < count:
        candidates = rng.choice(remaining, candidate_size, replace=False) if len(remaining) > candidate_size else remaining
        i = int(candidates[np.argmax(nearest[candidates])])
        chosen.append(i)
        remaining = remaining[remaining != i]
        np.minimum(nearest, matrix[:, i], out=nearest)
    return np.asarray(chosen)
