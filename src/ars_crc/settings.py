import json
from dataclasses import dataclass
from importlib.resources import files

@dataclass(frozen=True)
class Settings:
    budgets_percent: tuple[int, ...]
    runs: int
    first_seed: int
    candidate_size: int
    cluster_radius: int
    cluster_max_fraction: float
    cluster_seed: int
    max_tokens: int
    pca_variance: float
    katz_alpha: float
    codegpt_model: str
    codebert_model: str
    graphcodebert_model: str
    unixcoder_model: str

def paper_settings() -> Settings:
    path = files("ars_crc").joinpath("configs", "paper.json")
    values = json.loads(path.read_text(encoding="utf-8"))
    values["budgets_percent"] = tuple(values["budgets_percent"])
    return Settings(**values)
