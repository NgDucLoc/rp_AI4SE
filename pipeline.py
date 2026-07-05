import json
import os
import threading
from tqdm import tqdm

from config import ExperimentConfig
from src.knowledge_base.embedder import CodeEmbedder
from src.knowledge_base.builder import KnowledgeBaseBuilder
from src.retrieval.retriever import CodeRetriever
from src.retrieval.cfg_pruner import CFGPruner
from src.generation.generator import CodeGenerator
from src.generation.self_verify import SelfVerifyingGenerator
from src.generation.llm import (
    create_codellama_llm, create_gemini_llm,
    build_codellama_chain, build_gemini_chain,
    build_audit_chain_codellama, build_fix_chain_codellama,
)


class RAGCodePipeline:
    def __init__(self, config: ExperimentConfig):
        self.config = config
        self.embedder = None
        self.retriever = None
        self.cfg_pruner = None
        self.generator = None
        self.self_verifier = None

    def setup(self):
        print(f"[setup] Experiment: {self.config.name}")
        print(f"[setup] Language: {self.config.lang}")
        print(f"[setup] Provider: {self.config.llm.provider}")

        # 1. Embedder
        print("[setup] Loading embedding model...")
        self.embedder = CodeEmbedder(
            model_name=self.config.embed.model_name,
            batch_size=self.config.embed.batch_size,
            normalize=self.config.embed.normalize,
        )

        # 2. Knowledge Base
        if self.config.retrieval.top_k > 0:
            print("[setup] Loading knowledge base...")
            kb_builder = KnowledgeBaseBuilder(self.embedder, self.config.paths)

            if self.config.retrieval.use_clustering:
                codes, embeddings = kb_builder.build_merged_kb(
                    self.config.lang,
                    {
                        "n_clusters": self.config.cluster.n_clusters,
                        "top_percent": self.config.cluster.top_percent,
                        "random_state": self.config.cluster.random_state,
                    },
                )
                print(f"[setup] Using clustered+merged KB ({len(codes)} codes)")
            else:
                merge_file = os.path.join(
                    self.config.paths.merge_kb_dir,
                    f"{self.config.lang}.json",
                )
                if os.path.exists(merge_file):
                    codes = kb_builder.load_codes(merge_file)
                    embed_path = os.path.join(
                        self.config.paths.cache_dir,
                        f"merged_{self.config.lang}_embeddings.npy",
                    )
                    embeddings = self.embedder.encode_or_load(codes, embed_path)
                else:
                    codes, embeddings = kb_builder.build_clean_kb(self.config.lang)
                print(f"[setup] Using standard KB ({len(codes)} codes)")

            self.retriever = CodeRetriever(self.embedder, codes, embeddings)

        # 3. CFG Pruner
        if self.config.retrieval.use_cfg_pruning:
            print("[setup] CFG pruning enabled")
            self.cfg_pruner = CFGPruner(self.embedder)

        # 4. LLM + Generator
        print(f"[setup] Loading LLM ({self.config.llm.provider})...")
        generator = self._build_generator()
        self.generator = generator

        # 5. Self-Verify
        if self.config.self_verify.enabled:
            print("[setup] Self-verifying loop enabled")
            self.self_verifier = SelfVerifyingGenerator(
                generator, self.config.self_verify.max_iterations,
            )

        print("[setup] Ready!")

    def _build_generator(self) -> CodeGenerator:
        if self.config.llm.provider == "gemini":
            llm = create_gemini_llm(
                self.config.llm.gemini_model,
                self.config.llm.gemini_api_key,
            )
            gen_chain = build_gemini_chain(llm)
            return CodeGenerator(
                provider="gemini",
                gen_chain=gen_chain,
                llm=llm,
            )
        else:
            llm = create_codellama_llm(
                self.config.llm.codellama_model,
                self.config.llm.load_in_4bit,
                self.config.llm.max_new_tokens,
            )
            gen_chain = build_codellama_chain(llm)
            audit_chain = build_audit_chain_codellama(llm)
            fix_chain = build_fix_chain_codellama(llm)
            return CodeGenerator(
                provider="codellama",
                gen_chain=gen_chain,
                audit_chain=audit_chain,
                fix_chain=fix_chain,
            )

    def process_query(self, query: str) -> str:
        # Step 1: Retrieve
        context_codes = []
        if self.retriever and self.config.retrieval.top_k > 0:
            context_codes = self.retriever.retrieve(
                query, self.config.retrieval.top_k,
            )

        # Step 2: CFG Pruning (refine each retrieved code)
        if self.cfg_pruner and context_codes and self.config.lang == "python":
            refined = []
            for code in context_codes:
                try:
                    refined.append(self.cfg_pruner.refine_code(query, code))
                except Exception:
                    refined.append(code)
            context_codes = refined

        context = "\n\n".join(context_codes)

        # Step 3: Generate (with or without self-verify)
        if self.self_verifier:
            result = self.self_verifier.generate(
                query, context, self.config.lang,
            )
            return result["generation"]
        else:
            return self.generator.generate(query, context, self.config.lang)

    def run_all_queries(self, queries: list[str], output_path: str,
                        timeout: int = 180, max_queries: int = None):
        os.makedirs(os.path.dirname(output_path), exist_ok=True)

        all_answers = {}
        if os.path.exists(output_path):
            with open(output_path, "r", encoding="utf-8") as f:
                all_answers = json.load(f)

        query_list = queries[:max_queries] if max_queries else queries
        skipped = 0

        for idx, query in enumerate(tqdm(query_list, desc="Processing queries")):
            if query in all_answers:
                continue

            result = {}

            def worker():
                try:
                    result["code"] = self.process_query(query)
                except Exception as e:
                    result["error"] = str(e)

            thread = threading.Thread(target=worker)
            thread.start()
            thread.join(timeout)

            if thread.is_alive():
                print(f"\n[!] Query #{idx} timed out, skipping")
                skipped += 1
                continue

            if "error" in result:
                print(f"\n[!] Query #{idx} error: {result['error'][:80]}")
                skipped += 1
                continue

            all_answers[query] = result.get("code", "")

            with open(output_path, "w", encoding="utf-8") as f:
                json.dump(all_answers, f, indent=2, ensure_ascii=False)

        print(f"\nDone: {len(all_answers)} answered, {skipped} skipped")
        return all_answers
