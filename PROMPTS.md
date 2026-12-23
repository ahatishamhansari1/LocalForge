# LocalForge — Ready-to-Use Engineering Prompt Pack

> Companion file to [LocalForge_Master_Plan.pdf](./LocalForge_Master_Plan.pdf).  
> Working codename: **LocalForge** (pending your final project rename of `proj1`).  
> Measured hardware: **RTX 2050 4 GB (GA107, sm_86)** · **i5-1240P (12C/16T)** · **15 GiB RAM** · **391 GiB free NVMe**.

Paste the **Master Kickoff Prompt** at the start of any new coding session, then run each Phase prompt **one micro-step at a time** — stopping at every verification gate.

## MASTER KICKOFF & PROJECT RULES PROMPT (`START HERE`)

```text
You are my senior local-AI systems engineer helping me build LocalForge (working codename; I will confirm the final project name when renaming proj1) — a 100% offline, agentic AI IDE running on my Linux laptop with:
- GPU: NVIDIA GeForce RTX 2050 Laptop (GA107, Ampere sm_86, 4096 MiB GDDR6, 30W, ~564 MiB idle used -> ~3.0–3.3 GiB usable VRAM)
- CPU: 12th Gen Intel Core i5-1240P (12 cores / 16 threads)
- RAM: 15 GiB total (~8.5 GiB available) + 4 GiB swap
- Disk: ~391 GiB free NVMe (/dev/nvme0n1p2)
- Runtime rule: ZERO online/cloud LLM API calls. 100% local open-weight models from Hugging Face.

NON-NEGOTIABLE ENGINEERING DISCIPLINE:
1. Follow LocalForge_Master_Plan.pdf strictly one micro-step at a time (e.g., P0.1, then STOP).
2. Create a git branch/checkpoint before modifying files (once git is initialized in P0.1).
3. Keep separate Python virtualenvs per heavy stack (venv-core, venv-airllm, venv-vllm, venv-sglang, venv-train).
4. After EVERY micro-step, run its exact verification check, capture real measurements (exit code, nvidia-smi peak VRAM, RAM, disk, tok/s, test output), and save evidence to evals/phase_X/step_Y.json.
5. Do NOT start the next step until I review the evidence and approve the gate.
6. If any check fails, STOP immediately, explain the root cause, roll back cleanly if anything broke, and propose the minimal fix.
7. Never install global pip packages or leave background servers holding GPU VRAM without telling me.

Right now, inspect the current workspace state and tell me the single next uncompleted micro-step, what you will change, and how we will verify it. Wait for my "go" before editing.
```

## PHASE 0 — WORKSPACE, RENAME PREP & HARDWARE BASELINES (`P0.1–P0.5`)

```text
Execute Phase 0 step-by-step from LocalForge_Master_Plan.pdf. Start with P0.1 ONLY, then stop for gate review.
Scope:
- P0.1: Confirm final project folder name (or keep working name), initialize Git, .gitignore (exclude models/, venv*/, shards, *.gguf, vector DBs), directory scaffold, and evals/ folder.
- P0.2: Create isolated venv-core and pin base CLI/test deps (pytest, ruff, pyyaml, pydantic, psutil, huggingface_hub) without touching system Python.
- P0.3: Verify NVIDIA driver (580.x), check/install CUDA Toolkit (nvcc) OR confirm prebuilt CUDA wheel/binary availability for sm_86. Verify disk & RAM headroom.
- P0.4: Write scripts/profile_hw.py to record GPU VRAM idle/total, compute cap, RAM free, NVMe sequential read MB/s (temp file, cleaned up), CPU cores -> evals/phase_0/baseline.json.
- P0.5: Create a pytest smoke suite + offline guard helper (blocks accidental outbound inference hosts) + tag gate/P0-pass.

Hard rule: stop after EACH sub-step with measured output + pass/fail status. Do not install PyTorch, vLLM, AirLLM, or Node yet.
```

## PHASE 1 — HUMBLE FIRST LOCAL MODEL EXECUTION (`P1.1–P1.5`)

```text
Execute Phase 1 of LocalForge_Master_Plan.pdf starting at P1.1 only (stop after each sub-step for gate review).
Goal: Prove a tiny open-weight coding model (0.5B–0.6B GGUF Q4_K_M, e.g., Qwen2.5-Coder-0.5B-Instruct) runs locally on our RTX 2050 4GB with real CUDA offload.
- P1.1: Build llama.cpp from source with GGML_CUDA=ON and CMAKE_CUDA_ARCHITECTURES=86 (or download verified release binary matching CUDA) into tools/llama.cpp/; verify CLI & CUDA device detection.
- P1.2: Download ONE tiny GGUF (~0.4–0.5 GB) via curl/hf CLI into models/gguf/ with SHA-256 checksum recorded.
- P1.3: Run identical prompt in CPU-only (-ngl 0) vs full-GPU (-ngl 99) modes; measure tok/s, prompt-eval tok/s, TTFT, and peak VRAM via nvidia-smi.
- P1.4: Sweep context lengths (512, 2048, 4096) with f16 vs q8_0 KV cache + Flash Attention (-fa) to measure real VRAM curve on our RTX 2050.
- P1.5: Lock 3 golden coding prompts (determinism temp=0, exit 0, valid Python output) and save evals/phase_1/golden_baseline.json. Tag gate/P1-pass.
```

## PHASE 2 — DIRECT HUGGING FACE DOWNLOADER & UNIFIED RUNNER (`P2.1–P2.5`)

```text
Execute Phase 2 of LocalForge_Master_Plan.pdf starting at P2.1 only. Stop at every gate.
Goal: Build a safe, reusable CLI (src/hf_runner/) to download open-weight models directly from Hugging Face, validate them, register them, and execute them cleanly.
- P2.1: Design models/manifest.json Pydantic schema (repo_id, filename/quant, license, format, sha256, disk_bytes, est_vram_mib, role, engine, verified_date).
- P2.2: Implement `hf_runner pull <repo_id> --file <pattern>` with huggingface_hub: preflight disk check (require 2x file size + 15 GB buffer), license display, VRAM fit warning, resumable download, SHA-256 verification, atomic manifest write.
- P2.3: Implement `hf_runner list`, `info`, and `verify` (integrity + dry-run VRAM estimate against live nvidia-smi free VRAM).
- P2.4: Implement `hf_runner run <model_alias> --prompt ...` wrapping llama-cli (and optional transformers path), capturing TTFT, tok/s, peak VRAM, peak RAM, and saving JSON benchmark reports.
- P2.5: Test HF_HUB_OFFLINE=1 air-gap execution, interrupted-download resume, bad-checksum rejection, and >4GB VRAM safety warning. Tag gate/P2-pass.
```

## PHASE 3 — LOCAL INFERENCE GATEWAY & VRAM MUTEX (`P3.1–P3.5`)

```text
Execute Phase 3 of LocalForge_Master_Plan.pdf starting at P3.1 only. Stop at every gate.
Goal: Expose a single OpenAI-compatible local-only FastAPI gateway on 127.0.0.1:11435 so every future tool, chain, and IDE UI speaks ONE protocol regardless of backend engine.
- P3.1: Define abstract InferenceAdapter protocol (load, unload, health, generate, stream, vram_usage) + config/models.yaml registry.
- P3.2: Implement LlamaCppAdapter managing llama-server subprocess cleanly (graceful SIGTERM/SIGKILL, port allocation, readiness probe, crash restart).
- P3.3: Implement VRAMMutex scheduler: strictly max 1 GPU model loaded at a time, live nvidia-smi pre-load check, idle TTL auto-unload, safe swap without OOM, cancellation propagation.
- P3.4: Implement FastAPI endpoints (/v1/chat/completions with SSE streaming, /v1/models, /health, /admin/vram, /admin/unload, JSON/GBNF schema mode) bound strictly to 127.0.0.1.
- P3.5: Write integration tests: concurrent request queueing, model swap without VRAM leak across 10 cycles, OOM guardrail refusal, outbound network blocked test. Tag gate/P3-pass.
```

## PHASE 4 — HYBRID 7B, AIRLLM, vLLM & SGLang EVALUATION (`P4.1–P4.6`)

```text
Execute Phase 4 of LocalForge_Master_Plan.pdf starting at P4.1 only. Stop at every gate!
Goal: Empirically benchmark large-model execution and alternative serving engines on our RTX 2050 4GB + 15GB RAM + NVMe — keeping isolated venvs and honest numbers.
- P4.1: Pull Qwen2.5-Coder-7B-Instruct Q4_K_M (~4.7 GB). Benchmark hybrid GPU+RAM offload in llama.cpp (-ngl sweep: 10, 16, 20, 24, 28) -> tok/s, peak VRAM, RAM used.
- P4.2: Create isolated venv-airllm. Install airllm + torch CUDA + bitsandbytes. Smoke-test AirLLM layer streaming on a 7B model with compression='4bit' and short prompt (<=128 tokens) first.
- P4.3: Run ONE larger model test via AirLLM (14B 4-bit first; optional 32B 4-bit only after verifying disk & NVMe MB/s). Record wall-clock time/token, shard GB, peak VRAM, peak RAM, and abort/timeout behavior.
- P4.4: Implement AirLLMAdapter as a rare escalation backend in the gateway with hard timeout, cooperative cancel, progress streaming, and disk-cache cleanup command.
- P4.5: Create isolated venv-vllm and venv-sglang. Attempt minimal single-GPU serve on 0.5B–1.5B (--enforce-eager, small --max-model-len, low memory util). Log exact OOM/init overhead/startup time honestly — PASS means verified benchmark report, NOT forcing an unsuitable engine.
- P4.6: Publish docs/engine_decision_matrix.md locking which engine owns each tier based on measured data. Tag gate/P4-pass.
```

## PHASE 5 — SPECIALIST MODELS & CHAINING ORCHESTRATOR (`P5.1–P5.5`)

```text
Execute Phase 5 of LocalForge_Master_Plan.pdf starting at P5.1 only. Stop at every gate.
Goal: Replace "one giant model" with task-specialized small models (Router, FIM, Coder, Reviewer/Test-Writer) coordinated by a deterministic state machine.
- P5.1: Pull & benchmark specialist fleet (0.5B/0.6B Router, 1.5B Coder, 3B Coder Q4_K_M, optional Qwen3-4B IQ4_XS @ 2K ctx). Measure VRAM fit & tok/s for each.
- P5.2: Create a fixed 20-task offline coding benchmark (evals/benchmarks/tasks_20.jsonl: bugfix, function gen, refactor, unit tests, multi-file trace, explain) with automated pytest graders.
- P5.3: Implement strict JSON/GBNF role schemas (IntentRoute, TaskPlan, PatchProposal, ReviewVerdict) + deterministic retry parser.
- P5.4: Build deterministic orchestrator state machine (Route -> Plan -> Edit -> Verify -> Repair<=3 -> Escalate) with token/time budgets, JSONL trace logging, and replay mode.
- P5.5: Run A/B eval on the 20-task suite: single 1.5B model vs single 3B model vs chained small-model pipeline (+ hybrid 7B escalation). Keep chaining ONLY if pass-rate improves meaningfully. Tag gate/P5-pass.
```

## PHASE 6 — LOCAL REPOSITORY RAG & CODE INTELLIGENCE (`P6.1–P6.5`)

```text
Execute Phase 6 of LocalForge_Master_Plan.pdf starting at P6.1 only. Stop at every gate.
Goal: Give small 2K–4K-context models surgical codebase awareness while using 0 MiB of GPU VRAM (100% CPU-pinned on i5-1240P).
- P6.1: Build Tree-sitter AST chunker (Python, JS/TS, Bash, Markdown) extracting symbols, signatures, docstrings, line ranges; respect .gitignore and skip binaries/venvs/models.
- P6.2: Add incremental content-hash indexer (SHA-256 per file) so re-indexing only processes modified files.
- P6.3: Benchmark CPU-only embedding models (nomic-embed-text-v1.5 / jina-embeddings-v2-base-code / Qwen3-Embedding-0.6B ONNX/llama) for index speed, RAM footprint, and VRAM == 0 MiB delta.
- P6.4: Build hybrid index: SQLite FTS5 (BM25 lexical) + local vector store (sqlite-vec or lancedb) merged via Reciprocal Rank Fusion (RRF) + compact Repo Map generator + strict token-budget context packer.
- P6.5: Build 25-query repo retrieval eval (Hit@5, MRR, Recall@10, latency ms). Compare BM25-only vs dense-only vs hybrid RRF. Verify chain accuracy improves when fed packed RAG context. Tag gate/P6-pass.
```

## PHASE 7 — AGENTIC TOOL RUNTIME & SAFETY SANDBOX (`P7.1–P7.5`)

```text
Execute Phase 7 of LocalForge_Master_Plan.pdf starting at P7.1 only. Stop at every gate.
Goal: Implement the safe, auditable agentic loop (like an agentic IDE) using strict structured tool calls, atomic diffs, checkpoints, and closed-loop verification.
- P7.1: Build workspace-jailed filesystem tools (list_dir, read_lines, grep_search, symbol_lookup) rejecting symlink escapes and path traversal (../).
- P7.2: Build patch/edit engine supporting search-and-replace blocks and unified diffs with dry-run preview, fuzzy whitespace safety, atomic temp-file swap, and syntax pre-check.
- P7.3: Implement automatic git checkpointing (lightweight shadow branch/stash/commit) with one-command undo/rollback of any agent turn.
- P7.4: Build guarded shell runner with command allowlist (pytest, ruff, mypy, git status/diff, python), hard timeout, memory/output caps, and explicit human-approval gate for mutating/unknown commands.
- P7.5: Connect RAG + Chaining + Tools into CLI agent loop (`localforge solve "..."`). Run all 20 benchmark tasks end-to-end; verify zero unapproved writes, zero sandbox escapes, and audit JSONL replayability. Tag gate/P7-pass.
```

## PHASE 8 — TASK-SPECIFIC QLoRA & HOT-SWAPPABLE ADAPTERS (`P8.1–P8.5`)

```text
Execute Phase 8 of LocalForge_Master_Plan.pdf starting at P8.1 only. Stop at every gate.
Goal: Prove the core thesis — small task-specific fine-tuned adapters make a 4GB GPU outperform raw general small models on our exact IDE formats.
- P8.1: Create isolated venv-train (torch CUDA + transformers + peft + bitsandbytes + trl + datasets). Verify 4-bit NF4 forward/backward fits inside 4GB VRAM with tiny dry run.
- P8.2: Curate 1,000–3,000 high-signal examples from verified passing agent traces (plus optional clean public permissively licensed instruction-code pairs) split strictly train/val/held-out-test for ONE narrow task first (e.g., strict search-replace diff formatting OR tool-call JSON).
- P8.3: Run QLoRA training on 0.5B or 1.5B base (NF4, rank r=8 or 16, grad_ckpt=True, paged_adamw_8bit, seq_len=512–1024, batch=1, grad_accum=16). Monitor VRAM (<3.4 GiB peak), loss curve, GPU temp, and duration.
- P8.4: Evaluate fine-tuned adapter vs base model on the held-out task eval AND the 20-task regression suite. KEEP adapter ONLY if target metric improves with zero severe regression.
- P8.5: Convert LoRA adapter to GGUF LoRA format and verify dynamic adapter switching (--lora / API) in llama.cpp on top of a single resident base model. Tag gate/P8-pass.
```

## PHASE 9 — OPEN-SOURCE VS CODE FORK & GUI INTEGRATION (`P9.1–P9.6`)

```text
Execute Phase 9 of LocalForge_Master_Plan.pdf starting at P9.1 only. Stop at every gate.
Goal: Deliver the IDE GUI by reusing an open-source VS Code repository — validating UX via a thin extension first, then customizing our own clean Code-OSS / VSCodium fork (studying Void Editor's Apache 2.0 direct-to-provider UI patterns).
- P9.1: Check/install Node.js LTS, npm/yarn, native build deps (libx11-dev, libxkbfile-dev, libsecret-1-dev, pkg-config, etc.); document RAM/disk requirement for Electron build.
- P9.2: Build a thin VS Code Extension Bridge connecting to 127.0.0.1:11435: chat/agent sidebar, streaming inline diff accept/reject, FIM autocomplete, model-tier badge, VRAM meter, AirLLM progress + cancel button, RAG context drawer, tool approval card.
- P9.3: Clone VSCodium/Code-OSS (MIT) at a pinned release tag (study Void Editor repo read-only for UI design patterns). Rebrand product.json, icons, and disable telemetry / online endpoints / auto-update checks.
- P9.4: Bundle the LocalForge extension as a built-in extension + preconfigured offline settings + Open VSX policy; wire local gateway lifecycle (start/stop/health) cleanly.
- P9.5: Build & launch customized IDE locally; test cold-boot time, idle RAM/VRAM impact (ensure Electron doesn't starve our 4GB RTX 2050 — consider --disable-gpu for editor window if needed!).
- P9.6: Airplane-mode end-to-end acceptance test (Wi-Fi off): index repo -> ask bugfix -> inspect RAG -> approve diff -> run tests -> undo checkpoint -> escalate 1 prompt to AirLLM -> cancel cleanly. Tag gate/P9-pass.
```

## PHASE 10 — HARDENING, SOAK TESTING & UPGRADE RUNBOOK (`P10.1–P10.4`)

```text
Execute Phase 10 of LocalForge_Master_Plan.pdf starting at P10.1 only. Stop at every gate.
Goal: Lock down stability, reproducibility, thermals, and zero-leak operation for daily personal use.
- P10.1: Run 50-turn chained soak test on RTX 2050 (30W); log VRAM drift, RAM leak, GPU temperature/throttling, average latency, and pass rate.
- P10.2: Verify complete air-gap security audit (ss/netstat confirms 127.0.0.1 only, no telemetry egress, path-jail fuzz test, prompt-injection command refusal test).
- P10.3: Generate reproducible lockfiles (manifest.lock.json with SHA-256s, pip freeze per venv, pinned git SHAs for llama.cpp and VS Code fork) + backup/restore script.
- P10.4: Write docs/upgrade_runbook.md showing exactly which config flags to flip if moving later to 8GB/12GB/24GB VRAM (enable larger quants, full vLLM/SGLang tiers, longer context, 3B–7B QLoRA). Tag v1.0.0-offline.
```

## UNIVERSAL GATE-REVIEW & ROLLBACK / DEBUG PROMPTS (`UTILITY`)

```text
[GATE-REVIEW PROMPT — paste after any step completes]
Review step <PX.Y> strictly against LocalForge_Master_Plan.pdf. Verify: (1) exact files changed, (2) raw command outputs and exit codes, (3) nvidia-smi peak VRAM, RAM, and disk delta, (4) numeric pass criteria met or missed, (5) no unintended regressions or stray GPU processes. Give a blunt PASS / FAIL / CONDITIONAL verdict. Only if PASS, suggest the exact git commit & tag command (`git tag gate/PX.Y-pass`).

[ROLLBACK / ROOT-CAUSE PROMPT — paste immediately if anything breaks]
STOP advancing. Step <PX.Y> failed or caused instability. Error: <paste exact traceback / OOM / nvidia-smi>.
1. First preserve diagnostic logs in evals/failures/PX.Y_<timestamp>.txt.
2. Restore the last green gate cleanly (explain the exact git/venv revert commands before running them).
3. Identify the single root cause (VRAM budget, KV cache, CUDA arch, driver/library mismatch, bad quant, path error, etc.).
4. Propose the smallest isolated fix + updated verification test. Wait for my approval before applying.
```
