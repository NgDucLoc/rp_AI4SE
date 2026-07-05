"""
RAG For Code — Combined Pipeline Experiment Runner

Usage:
    # Run a single experiment
    python run_experiment.py --experiment full_pipeline --lang python

    # Run ablation study (all configs)
    python run_experiment.py --ablation --lang python

    # Run with custom settings
    python run_experiment.py --experiment rag_only --lang java --provider gemini --top-k 10

    # Evaluate existing results
    python run_experiment.py --evaluate outputs/full_pipeline_python.json --lang python
"""

import argparse
import json
import os
import sys

from config import ExperimentConfig, PathConfig, EmbedConfig, ClusterConfig
from config import RetrievalConfig, LLMConfig, SelfVerifyConfig, ABLATION_CONFIGS
from pipeline import RAGCodePipeline
from src.knowledge_base.builder import KnowledgeBaseBuilder
from src.knowledge_base.embedder import CodeEmbedder


def build_config(args, ablation_name: str = None) -> ExperimentConfig:
    ablation = ABLATION_CONFIGS.get(ablation_name, {}) if ablation_name else {}

    ret_cfg = ablation.get("retrieval", {})
    sv_cfg = ablation.get("self_verify", {})

    name = ablation_name or args.experiment or "custom"

    return ExperimentConfig(
        name=name,
        lang=args.lang,
        paths=PathConfig(
            base_data_dir=args.data_dir if args.data_dir else PathConfig().base_data_dir,
        ),
        embed=EmbedConfig(
            model_name=args.embed_model or EmbedConfig().model_name,
        ),
        cluster=ClusterConfig(
            n_clusters=args.n_clusters,
            top_percent=args.top_percent,
        ),
        retrieval=RetrievalConfig(
            top_k=ret_cfg.get("top_k", args.top_k),
            use_clustering=ret_cfg.get("use_clustering", args.use_clustering),
            use_cfg_pruning=ret_cfg.get("use_cfg_pruning", args.use_cfg_pruning),
        ),
        llm=LLMConfig(
            provider=args.provider,
            gemini_api_key=args.gemini_api_key or os.environ.get("GEMINI_API_KEY", ""),
        ),
        self_verify=SelfVerifyConfig(
            enabled=sv_cfg.get("enabled", args.self_verify),
            max_iterations=args.max_verify_iterations,
        ),
    )


def run_single_experiment(config: ExperimentConfig, max_queries: int = None,
                          timeout: int = 180):
    print("=" * 60)
    print(f"Experiment: {config.name}")
    print(f"  lang={config.lang}, provider={config.llm.provider}")
    print(f"  top_k={config.retrieval.top_k}, clustering={config.retrieval.use_clustering}")
    print(f"  cfg_pruning={config.retrieval.use_cfg_pruning}, self_verify={config.self_verify.enabled}")
    print("=" * 60)

    pipeline = RAGCodePipeline(config)
    pipeline.setup()

    embedder = CodeEmbedder(model_name=config.embed.model_name)
    kb_builder = KnowledgeBaseBuilder(embedder, config.paths)
    queries = kb_builder.load_queries(config.lang)

    output_path = os.path.join(
        config.paths.output_dir,
        f"{config.name}_{config.lang}.json",
    )

    answers = pipeline.run_all_queries(
        queries, output_path,
        timeout=timeout,
        max_queries=max_queries,
    )

    return answers, output_path


def run_ablation(args):
    results_summary = {}

    for name in ABLATION_CONFIGS:
        config = build_config(args, ablation_name=name)
        try:
            answers, output_path = run_single_experiment(
                config,
                max_queries=args.max_queries,
                timeout=args.timeout,
            )
            results_summary[name] = {
                "total_answered": len(answers),
                "output_path": output_path,
            }
        except Exception as e:
            print(f"\n[ERROR] {name} failed: {e}")
            results_summary[name] = {"error": str(e)}

    summary_path = os.path.join(
        PathConfig().output_dir, f"ablation_summary_{args.lang}.json",
    )
    with open(summary_path, "w") as f:
        json.dump(results_summary, f, indent=2)
    print(f"\nAblation summary saved to {summary_path}")


def run_evaluate(args):
    from src.evaluation.evaluator import evaluate_combined

    with open(args.evaluate, "r", encoding="utf-8") as f:
        answers = json.load(f)

    eval_dir = os.path.join(os.path.dirname(args.evaluate), "eval_results")

    print(f"Evaluating {len(answers)} code samples ({args.lang})...")
    results = evaluate_combined(answers, args.lang, eval_dir)

    print(f"\n{'=' * 40}")
    print(f"Total: {results['total']}")
    print(f"Semgrep insecure: {results['semgrep_insecure']}")
    print(f"Combined insecure: {results['combined_insecure']}")
    print(f"Insecure rate: {results['combined_insecure_rate']:.2%}")

    eval_output = args.evaluate.replace(".json", "_eval.json")
    with open(eval_output, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Results saved to {eval_output}")


def main():
    parser = argparse.ArgumentParser(description="RAG For Code — Experiment Runner")

    parser.add_argument("--experiment", type=str, default="full_pipeline",
                        choices=list(ABLATION_CONFIGS.keys()) + ["custom"],
                        help="Experiment configuration name")
    parser.add_argument("--ablation", action="store_true",
                        help="Run all ablation experiments")
    parser.add_argument("--evaluate", type=str, default=None,
                        help="Path to answers JSON file to evaluate")
    parser.add_argument("--lang", type=str, default="python",
                        choices=["python", "java", "c", "cpp"])
    parser.add_argument("--provider", type=str, default="gemini",
                        choices=["gemini", "codellama"])
    parser.add_argument("--top-k", type=int, default=5, dest="top_k")
    parser.add_argument("--use-clustering", action="store_true", default=True,
                        dest="use_clustering")
    parser.add_argument("--no-clustering", action="store_false", dest="use_clustering")
    parser.add_argument("--use-cfg-pruning", action="store_true", default=True,
                        dest="use_cfg_pruning")
    parser.add_argument("--no-cfg-pruning", action="store_false", dest="use_cfg_pruning")
    parser.add_argument("--self-verify", action="store_true", default=True)
    parser.add_argument("--no-self-verify", action="store_false", dest="self_verify")
    parser.add_argument("--max-verify-iterations", type=int, default=3)
    parser.add_argument("--n-clusters", type=int, default=800)
    parser.add_argument("--top-percent", type=float, default=0.2)
    parser.add_argument("--max-queries", type=int, default=None)
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--embed-model", type=str, default=None)
    parser.add_argument("--gemini-api-key", type=str, default=None)

    args = parser.parse_args()

    if args.evaluate:
        run_evaluate(args)
    elif args.ablation:
        run_ablation(args)
    else:
        config = build_config(args, ablation_name=args.experiment)
        run_single_experiment(
            config,
            max_queries=args.max_queries,
            timeout=args.timeout,
        )


if __name__ == "__main__":
    main()
