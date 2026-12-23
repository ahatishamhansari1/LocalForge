# LocalForge — Project Rules & Engineering Discipline

> **Core Tagline (applies to every successive chat and commit):**
> **"Be slow, build concrete — verify every small step with real evidence before moving forward."**

## Project Identity
- **Working codename:** `LocalForge` (folder rename from `proj1` pending user choice)
- **Goal:** Build a 100% offline, local-first, agentic AI IDE powered by open-weight Hugging Face models (small task-specialized models + fine-tuned LoRAs + CPU-pinned repo RAG + rare large-model escalation via hybrid offload / AirLLM + open-source VS Code fork GUI).
- **Master blueprint:** `LocalForge_Master_Plan.pdf` (23 pages, 11 phases `P0`–`P10`, 56 micro-steps)
- **Prompt pack:** `PROMPTS.md`

## Measured Hardware Envelope (Baseline Audited Dec 23, 2026)
- **GPU:** NVIDIA GeForce RTX 2050 Laptop (GA107, Ampere `sm_86`, `4096 MiB` GDDR6, 30W TGP, Driver `580.196.07` / CUDA 13.0 driver support)
- **Idle VRAM:** `~564 MiB` used → realistic budget **`~3.0–3.3 GiB`** (always leave safety margin; never load >1 GPU model at once)
- **CPU:** 12th Gen Intel Core `i5-1240P` (12 cores / 16 threads) — pin RAG embeddings, AST parsing, and linters to CPU (`0 MiB` VRAM)
- **RAM:** `15 GiB` total (`~8.5 GiB` available, `4.0 GiB` swap) — hard ceiling against full-RAM 30B+ models
- **Storage:** `/dev/nvme0n1p2` (`391 GiB` free at baseline) — keep `≥100 GiB` free

## Non-Negotiable Rules for All Successive Chats
1. **One micro-step at a time.** Complete only the requested step (e.g., `P0.1`), run its exact checks, save evidence to `evals/phase_X/step_Y.json`, and **STOP** for user gate approval before starting the next step.
2. **Never invent unmeasured claims.** Record real exit codes, `nvidia-smi` VRAM peak/idle, RAM, disk delta, `tok/s`, and test outputs.
3. **100% offline inference.** Zero cloud LLM API calls or silent online fallbacks. Gateway binds strictly to `127.0.0.1`.
4. **Strict environment isolation.** Never mix heavy ML stacks in one venv; use separate `venv-core/`, `venv-airllm/`, `venv-vllm/`, `venv-sglang/`, and `venv-train/`. Never install global pip packages.
5. **No silent breakage & clear commits.** Create a short branch (`step/PX.Y`) before edits once `main` is established. Make atomic commits per considerable change with a **short descriptive title** (e.g., `feat(common): add offline loopback guard`) and a **detailed body** explaining what changed, why, and measured evidence. Only tag `gate/PX.Y-pass` after the user approves the measured gate evidence.
6. **Stop-on-red.** If any gate fails, stop immediately, preserve logs in `evals/failures/`, revert cleanly if anything broke, find the single root cause, and propose the minimal fix.
7. **Leave the GPU clean.** Never leave background servers holding RTX 2050 VRAM without explicitly telling the user.
8. **Never commit weights or secrets.** Keep `models/*` (except `models/manifest.json`), `venv*/`, `*.gguf`, `*.safetensors`, and local DBs strictly gitignored.
