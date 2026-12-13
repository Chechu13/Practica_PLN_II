# Single-agent RAG baseline

## Goal

Provide the first agentic architecture for the project's factual question-answering task. A single LLM-driven agent handles each question end to end: it obtains evidence from the configured retriever and then generates the final answer.

## Workflow

1. Receive a factual question.
2. Call the configured retriever once (when retrieval is enabled).
3. Pass the question, retrieved context, and system prompt to one LLM generation call.
4. Return the answer together with retrieval metadata for analysis.

The retriever is a conventional component, not another agent. There is no delegation, agent-to-agent messaging, critic, or iterative planning. This makes the architecture a useful single-agent baseline against which to compare a later multi-agent system.

## Implementation

`src/agents/single_agent.py` defines `SingleAgent`, `SingleAgentResult`, and small protocols for the LLM backend and retriever. Both dependencies are injected, so the same architecture can be tested with fake components and later connected to the existing `ContextRetriever` or `FallbackRetriever` and a Hugging Face model.

The implementation does not load or train a model. It uses whichever pretrained or fine-tuned model is supplied through the `AnswerGenerator` interface. Keep the model, prompt, retrieval configuration, dataset split, and generation parameters fixed when comparing architectures.

## Tests

Run the focused tests with:

```bash
uv run pytest tests/test_single_agent.py -q
```
