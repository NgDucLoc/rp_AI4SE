# Self-Verify-Loop — tổng hợp code liên quan

Toàn bộ file trong folder này được gom từ nhiều nơi trong project gốc (`Code/`, `Combined/`) — không phải một package độc lập.

## Core implementation (Strategy 3)
- `src/generation/self_verify.py` — LangGraph StateGraph: generate → audit → should_continue loop, class `SelfVerifyingGenerator`.
- `src/generation/generator.py` — class `CodeGenerator` với các hàm `generate/audit/fix` cho 2 provider (Gemini, CodeLlama).
- `src/generation/llm.py` — khởi tạo LLM, xây prompt chain (Pydantic `CodeOutput`, prompt templates cho từng provider).

## Tích hợp vào pipeline
- `config.py` — `SelfVerifyConfig` (`enabled`, `max_iterations`) và các `ABLATION_CONFIGS` (`rag_selfverify`, `rag_cluster_selfverify`, `rag_cfg_selfverify`, ...).
- `pipeline.py` — nơi `SelfVerifyingGenerator` được khởi tạo và gọi thay cho `generator.generate()` trực tiếp khi `config.self_verify.enabled`.
- `run_experiment.py` — CLI, có flag `--self-verify` / `--no-self-verify` và `--max-verify-iterations`.

  Lưu ý: 2 file này còn import các module khác của pipeline gốc (`src/knowledge_base`, `src/retrieval`) **không nằm trong folder này** vì không thuộc self-verify-loop — nên không copy sang để tránh trùng lặp không liên quan. Muốn chạy được cần lấy lại từ `Combined/src/`.

## Notebook gốc (bản đầu tiên, trước khi refactor thành `src/generation/self_verify.py`)
- `Self_Verifying_Gemini.ipynb`
- `Self_Verifying_CodeLLama.ipynb`

## Tài liệu chi tiết
- `Self_Verifying_Loop_Chi_Tiet.md` — giải thích đầy đủ kiến trúc, state, prompt engineering, mô hình toán học, kết quả thực nghiệm.
