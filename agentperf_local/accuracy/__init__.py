"""Deployment accuracy battery: Stage 0 KL probe, Stage 1 generation, local graders, and scoring.

Modules:
- `models`: frozen Pydantic data models for manifests, tasks, Stage 0/1 outputs, references, grades, and reports.
- `datasets`: runtime dataset resolution and caching for Hugging Face-hosted HLE and Public Omniscience tasks.
- `bundle`: load and checksum-verify the bundled public accuracy battery and Stage 0/1 references.
- `stage0`: step-mode KL divergence probe with native floor subtraction and Option A self-repeat check.
- `ifbench_grader`: deterministic local verifier for all bundled IFBench instructions.
- `bfcl_grader`: OpenAI tool schema conversion and deterministic AST verifier for single-turn BFCL tasks.
- `stage1`: async OpenAI-compatible Stage 1 runner with durable JSONL checkpointing and resume.
- `terminalbench`: Harbor + Docker runner and result parser for Terminal-Bench 2.1 coding tasks.
- `judge`: optional OpenAI-compatible LLM judge for HLE and Public Omniscience.
- `scoring`: verbosity, validity, deterministic grading, per-model reference gating, and submission bundle assembly.
"""
