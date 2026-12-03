from functools import lru_cache

import javalang
import networkx as nx
import numpy as np
from Levenshtein import distance as edit_distance
from sklearn.decomposition import PCA

from .type_slots import NODE_TYPES, TOKEN_TYPES
from ..representations import cosine_matrix

@lru_cache(maxsize=256)
def _type_slot(name, lexical):
    vocabulary = TOKEN_TYPES if lexical else NODE_TYPES
    if name in vocabulary:
        return vocabulary[name]
    nearest = min(vocabulary, key=lambda known: (edit_distance(name, known), vocabulary[known]))
    return vocabulary[nearest]

def type_graph(source):
    tokens = list(javalang.tokenizer.tokenize("class TestContainer { " + source + "\n}"))
    unit = javalang.parse.Parser(tokens).parse()
    methods = [m for m in unit.types[0].body if isinstance(m, javalang.tree.MethodDeclaration)]
    if len(methods) != 1:
        raise ValueError("Expected exactly one top-level Java test method per row")
    token_types = {}
    for tok in tokens:
        token_types.setdefault(tok.value, type(tok).__name__)
    graph = nx.Graph()

    def visit(value, parent=None):
        if value is None or value == "":
            return
        if isinstance(value, (list, tuple)):
            for child in value:
                visit(child, parent)
            return
        if isinstance(value, set):
            if not value:
                return
            slot = NODE_TYPES["Modifier"]
            children = sorted(value)
        elif isinstance(value, javalang.ast.Node):
            slot = _type_slot(type(value).__name__, False)
            children = value.children
        else:
            slot = _type_slot(token_types.get(str(value), "Identifier"), True)
            children = ()
        graph.add_node(slot)
        if parent is not None:
            count = graph.get_edge_data(parent, slot, default={}).get("occurrences", 0)
            graph.add_edge(parent, slot, occurrences=count + 1)
        for child in children:
            visit(child, slot)

    visit(methods[0])
    return graph

def centrality_vector(graph, alpha):
    adjacency = nx.to_numpy_array(graph, weight=None)
    rho = np.linalg.eigvalsh(adjacency)[-1]
    if alpha * rho >= 1:
        raise ValueError(f"Katz alpha={alpha} violates alpha*rho<1 (rho={rho:.6g})")
    measures = (
        nx.degree_centrality(graph),
        nx.closeness_centrality(graph),
        nx.betweenness_centrality(graph),
        nx.eigenvector_centrality(graph, max_iter=100000, tol=1e-10),
        nx.harmonic_centrality(graph),
        nx.katz_centrality(graph, alpha=alpha, max_iter=10000, tol=1e-10),
    )
    blocks = np.zeros((6, 72), dtype=float)
    for block, values in zip(blocks, measures):
        for slot, score in values.items():
            block[slot] = score
    lengths = np.linalg.norm(blocks, axis=1, keepdims=True)
    return (blocks / np.where(lengths > 0, lengths, 1)).ravel()

def structural_similarity(ids, codes, settings):
    vectors = []
    for name, code in zip(ids, codes):
        try:
            vectors.append(centrality_vector(type_graph(code), settings.katz_alpha))
        except (ValueError, nx.NetworkXException, javalang.parser.JavaSyntaxError,
                javalang.tokenizer.LexerError) as exc:
            raise ValueError(f"TreeCen failed for {name}: {exc!s} ({type(exc).__name__})") from exc
    vectors = np.stack(vectors)
    if np.all(vectors == vectors[0]):
        return np.ones((len(vectors), len(vectors)))
    reduced = PCA(n_components=settings.pca_variance, svd_solver="full").fit_transform(vectors)
    return cosine_matrix(reduced)
