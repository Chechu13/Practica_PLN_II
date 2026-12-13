import pytest

from src.agents.single_agent import SingleAgent


class FakeRetriever:
    def __init__(self, result):
        self.result = result
        self.questions = []

    def retrieve(self, question):
        self.questions.append(question)
        return self.result


class FakeLLM:
    def __init__(self, answer="A grounded answer."):
        self.answer = answer
        self.calls = []

    def generate(self, question, context, system_prompt):
        self.calls.append((question, context, system_prompt))
        return self.answer


def test_single_agent_retrieves_then_generates_once():
    retriever = FakeRetriever({
        "context": "Evidence from the corpus.",
        "context_id": "doc-1",
        "score": 0.82,
        "source": "local",
    })
    llm = FakeLLM()
    agent = SingleAgent(llm, retriever, "Answer using evidence.")

    result = agent.run("What happened?")

    assert result.answer == "A grounded answer."
    assert result.context == "Evidence from the corpus."
    assert result.context_id == "doc-1"
    assert result.retrieval_score == 0.82
    assert retriever.questions == ["What happened?"]
    assert len(llm.calls) == 1
    assert llm.calls[0] == (
        "What happened?", "Evidence from the corpus.", "Answer using evidence."
    )


def test_single_agent_can_run_without_retriever():
    llm = FakeLLM()
    result = SingleAgent(llm, None, "Be concise.").run("A question")

    assert result.context == ""
    assert result.context_id is None
    assert len(llm.calls) == 1


def test_single_agent_rejects_empty_question():
    with pytest.raises(ValueError, match="question must not be empty"):
        SingleAgent(FakeLLM(), None, "Prompt").run("  ")
