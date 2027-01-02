# Single-agent RAG baseline

## Goal

Provide the single-agent baseline for the project's factual question-answering task. A single LLM-driven agent handles each question end to end: it obtains evidence from the configured retriever and then generates the final answer.

## Workflow

1. Receive a factual question.
2. Call the configured retriever once (when retrieval is enabled).
3. Pass the question, retrieved context, and system prompt to one LLM generation call.
4. Return the answer together with retrieval metadata for analysis.

The retriever is a conventional component, not another agent. There is no delegation, agent-to-agent messaging, critic, or iterative planning. This makes the architecture a useful single-agent baseline for the [multi-agent system](multi-agent-ablation.md).

## Implementation

`src/agents/single_agent.py` defines `SingleAgent`, `SingleAgentResult`, and small protocols for the LLM backend and retriever. Both dependencies are injected, so the same architecture can be tested with fake components and later connected to the existing `ContextRetriever` or `FallbackRetriever` and a Hugging Face model.

The implementation does not load or train a model. It uses whichever pretrained or fine-tuned model is supplied through the `AnswerGenerator` interface. Keep the model, prompt, retrieval configuration, dataset split, and generation parameters fixed when comparing architectures.

## Tests

Run the focused tests with:

```bash
uv run pytest tests/test_single_agent.py -q
```


## Running the baseline

Configuration of E-009, the run compared with the multi-agent system in the [experiment log](../../reports/experiments.md) (requires CUDA):

```powershell
uv run python scripts/agents/run_single_agent.py `
    --model Qwen/Qwen2.5-7B-Instruct `
    --load-in-4bit `
    --retriever fallback_v3 `
    --prompt-mode few-shot `
    --max-length 3072 `
    --max-new-tokens 320 `
    --output-dir results/agents/single_agent_example_4bit
```

The runners refuse to write to a folder that already contains results.

## LangGraph experiment

An alternative runner is available at `scripts/agents/run_single_agent_langgraph.py`. It expresses the same single-agent behavior as a LangGraph state graph:

1. Retrieve one context using the selected retriever.
2. If retrieval is enabled and the context is empty, abstain without calling the LLM.
3. Otherwise, generate one answer and normalize explicit abstentions.

This first LangGraph experiment intentionally preserves the baseline behavior. LangGraph itself does not improve answer quality; it provides explicit state and conditional routing that can be extended with context grading, retries, or answer verification in later experiments.

Install the optional dependency with:

```bash
uv sync --extra agentic
```

Run it with the same model, adapter, prompt, split, and retriever as the baseline:

```powershell
uv run python scripts/agents/run_single_agent_langgraph.py `
    --model Qwen/Qwen2.5-7B-Instruct `
    --adapter models/prompt_training/qwen_lora_few `
    --retriever fallback_v3 `
    --prompt-mode few-shot `
    --few-shot-examples 4 `
    --seed 42 `
    --max-length 2048 `
    --output-dir results/agents/langgraph_example
```

The runner writes the same artifacts as the baseline: `predictions.json` (and `predictions.jsonl`, written as it goes), `metrics.json`, and `experiment_config.json`.
