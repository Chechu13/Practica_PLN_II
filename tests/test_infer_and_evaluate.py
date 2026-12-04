import torch

from scripts.experiments.infer_and_evaluate import (
    evaluate_by_answer_status,
    generate_prediction,
    load_test_data,
)


class FakeTokenizer:
    pad_token_id = 0
    eos_token_id = 2
    chat_template = None

    def __call__(self, prompt, **kwargs):
        return {"input_ids": torch.tensor([[1, 2]])}

    def batch_decode(self, token_ids, **kwargs):
        return [" answer "]


class FakeModel:
    config = type("Config", (), {"is_encoder_decoder": False})()

    def generate(self, input_ids, **kwargs):
        return torch.cat((input_ids, torch.tensor([[3, 4]])), dim=1)


class FakeEncoderDecoderModel:
    config = type("Config", (), {"is_encoder_decoder": True})()

    def generate(self, input_ids, **kwargs):
        return torch.tensor([[3, 4]])


def test_load_test_data_uses_reproducible_holdout(tmp_path):
    questions_path = tmp_path / "questions.json"
    contexts_path = tmp_path / "contexts.json"
    questions_path.write_text(
        '[{"question":"q1","answer":"a1"},{"question":"q2","answer":"a2"},'
        '{"question":"q3","answer":"a3"},{"question":"q4","answer":"a4"},'
        '{"question":"q5","answer":"a5"}]',
        encoding="utf-8",
    )
    contexts_path.write_text("[]", encoding="utf-8")

    first = load_test_data(questions_path, contexts_path, 0.4, 42)
    second = load_test_data(questions_path, contexts_path, 0.4, 42)

    assert first == second
    assert len(first) == 2


def test_generate_prediction_decodes_only_new_causal_tokens():
    prediction, elapsed, generated_tokens = generate_prediction(
        FakeModel(),
        FakeTokenizer(),
        "question",
        "",
        "system prompt",
        torch.device("cpu"),
        max_length=16,
        max_new_tokens=4,
    )

    assert prediction == "answer"
    assert elapsed >= 0
    assert generated_tokens == 2


def test_generate_prediction_keeps_encoder_decoder_output():
    prediction, _, generated_tokens = generate_prediction(
        FakeEncoderDecoderModel(),
        FakeTokenizer(),
        "question",
        "",
        "system prompt",
        torch.device("cpu"),
        max_length=16,
        max_new_tokens=4,
    )

    assert prediction == "answer"
    assert generated_tokens == 2


def test_metrics_are_split_by_answerability():
    metrics = evaluate_by_answer_status(
        [
            {"prediction": "right", "reference": "right", "has_answer": True},
            {"prediction": "wrong", "reference": "", "has_answer": False},
        ]
    )

    assert metrics["overall"]["total_evaluated"] == 2
    assert metrics["answerable"]["exact_match"] == 100.0
    assert metrics["unanswerable"]["exact_match"] == 0.0
