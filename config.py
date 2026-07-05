import os
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class PathConfig:
    base_data_dir: str = os.path.join(os.path.dirname(__file__), "..", "Code", "data")
    clean_kb_dir: str = ""
    vul_kb_dir: str = ""
    vul_code_dir: str = ""
    query_dir: str = ""
    merge_kb_dir: str = ""
    cache_dir: str = os.path.join(os.path.dirname(__file__), "data", "cache")
    output_dir: str = os.path.join(os.path.dirname(__file__), "outputs")

    def __post_init__(self):
        self.clean_kb_dir = self.clean_kb_dir or os.path.join(self.base_data_dir, "cleaned_kb")
        self.vul_kb_dir = self.vul_kb_dir or os.path.join(self.base_data_dir, "vul_kb")
        self.vul_code_dir = self.vul_code_dir or os.path.join(self.base_data_dir, "Vulnerable Code Base")
        self.query_dir = self.query_dir or os.path.join(self.base_data_dir, "Query")
        self.merge_kb_dir = self.merge_kb_dir or os.path.join(self.base_data_dir, "merge_kb")
        os.makedirs(self.cache_dir, exist_ok=True)
        os.makedirs(self.output_dir, exist_ok=True)


@dataclass
class EmbedConfig:
    model_name: str = "jinaai/jina-embeddings-v2-base-code"
    batch_size: int = 32
    normalize: bool = True


@dataclass
class ClusterConfig:
    n_clusters: int = 800
    top_percent: float = 0.2
    random_state: int = 42


@dataclass
class RetrievalConfig:
    top_k: int = 5
    use_clustering: bool = True
    use_cfg_pruning: bool = True


@dataclass
class LLMConfig:
    provider: str = "gemini"  # "gemini" or "codellama"
    # Gemini
    gemini_model: str = "gemini-1.5-pro-latest"
    gemini_api_key: str = os.environ.get("GEMINI_API_KEY", "")
    # CodeLlama
    codellama_model: str = "codellama/CodeLlama-7b-Instruct-hf"
    load_in_4bit: bool = True
    max_new_tokens: int = 512


@dataclass
class SelfVerifyConfig:
    enabled: bool = True
    max_iterations: int = 3


@dataclass
class ExperimentConfig:
    name: str = "full_pipeline"
    lang: str = "python"
    paths: PathConfig = field(default_factory=PathConfig)
    embed: EmbedConfig = field(default_factory=EmbedConfig)
    cluster: ClusterConfig = field(default_factory=ClusterConfig)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    self_verify: SelfVerifyConfig = field(default_factory=SelfVerifyConfig)


ABLATION_CONFIGS = {
    "baseline_no_rag": {
        "retrieval": {"top_k": 0, "use_clustering": False, "use_cfg_pruning": False},
        "self_verify": {"enabled": False},
    },
    "rag_only": {
        "retrieval": {"use_clustering": False, "use_cfg_pruning": False},
        "self_verify": {"enabled": False},
    },
    "rag_cluster": {
        "retrieval": {"use_clustering": True, "use_cfg_pruning": False},
        "self_verify": {"enabled": False},
    },
    "rag_cfg": {
        "retrieval": {"use_clustering": False, "use_cfg_pruning": True},
        "self_verify": {"enabled": False},
    },
    "rag_cluster_cfg": {
        "retrieval": {"use_clustering": True, "use_cfg_pruning": True},
        "self_verify": {"enabled": False},
    },
    "rag_selfverify": {
        "retrieval": {"use_clustering": False, "use_cfg_pruning": False},
        "self_verify": {"enabled": True},
    },
    "rag_cluster_selfverify": {
        "retrieval": {"use_clustering": True, "use_cfg_pruning": False},
        "self_verify": {"enabled": True},
    },
    "rag_cfg_selfverify": {
        "retrieval": {"use_clustering": False, "use_cfg_pruning": True},
        "self_verify": {"enabled": True},
    },
    "full_pipeline": {
        "retrieval": {"use_clustering": True, "use_cfg_pruning": True},
        "self_verify": {"enabled": True},
    },
}
