import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader

from torch_uncertainty.post_hoc_LLM import EntropyLLM


class MockTokenizer:
    eos_token_id = 2
    _responses = {
        3: "generated answer",
        4: "another answer",
        5: "Yes",
        6: "No",
    }

    def __init__(self) -> None:
        self.prompts: list[str] = []
        self.padding_side = "right"
        self.pad_token = None
        self.eos_token = "<eos>"  # noqa: S105
        self.batch_settings: list[tuple[str, str | None]] = []

    def __call__(
        self,
        prompt: str | list[str],
        return_tensors: str,
        padding: bool = False,
    ) -> dict[str, torch.Tensor]:
        assert return_tensors == "pt"
        prompts = [prompt] if isinstance(prompt, str) else prompt
        self.prompts.extend(prompts)
        if isinstance(prompt, list):
            assert padding is True
            self.batch_settings.append((self.padding_side, self.pad_token))
        lengths = [max(1, len(item) % 4 + 1) for item in prompts]
        width = max(lengths)
        input_ids = torch.zeros((len(prompts), width), dtype=torch.long)
        attention_mask = torch.zeros_like(input_ids)
        for index, length in enumerate(lengths):
            if self.padding_side == "left":
                input_ids[index, -length:] = 1
                attention_mask[index, -length:] = 1
            else:
                input_ids[index, :length] = 1
                attention_mask[index, :length] = 1
        return {"input_ids": input_ids, "attention_mask": attention_mask}

    def decode(self, tokens: torch.Tensor, skip_special_tokens: bool = True) -> str:
        del skip_special_tokens
        return " ".join(self._responses.get(int(token), "") for token in tokens).strip()


class MockLLM(nn.Module):
    def __init__(
        self,
        outputs: list[int],
        confident: list[bool] | None = None,
        masked: list[bool] | None = None,
        eos_positions: list[int] | None = None,
        fail: bool = False,
    ) -> None:
        super().__init__()
        self.outputs = outputs
        self.confident = confident or [True] * len(outputs)
        self.masked = masked or [False] * len(outputs)
        self.eos_positions = eos_positions or [1] * len(outputs)
        self.fail = fail
        self.calls = 0
        self.generation_kwargs: list[dict[str, object]] = []
        self.attention_masks: list[torch.Tensor] = []

    def generate(
        self,
        input_ids: torch.Tensor,
        *,
        do_sample: bool,
        output_scores: bool,
        return_dict_in_generate: bool,
        num_return_sequences: int,
        **kwargs: object,
    ) -> SimpleNamespace:
        assert do_sample is False
        assert output_scores is True
        assert return_dict_in_generate is True
        assert num_return_sequences == 1
        if self.fail:
            raise RuntimeError("Mock generation failure.")
        batch_size = input_ids.shape[0]
        start = self.calls
        indices = range(start, start + batch_size)
        self.generation_kwargs.append(kwargs)
        self.attention_masks.append(kwargs["attention_mask"])
        continuations = []
        for index in indices:
            continuation = [self.outputs[index], 4, 4]
            continuation[self.eos_positions[index]] = 2
            continuations.append(continuation)
        scores = []
        for _step in range(3):
            step_scores = []
            for index in range(start, start + batch_size):
                row = (
                    torch.tensor([8.0, 0.0, -8.0, 0.0, 0.0, 0.0, 0.0])
                    if self.confident[index]
                    else torch.zeros(7)
                )
                if self.masked[index]:
                    row[-1] = -torch.inf
                step_scores.append(row)
            scores.append(torch.stack(step_scores))
        self.calls += batch_size
        return SimpleNamespace(
            sequences=torch.cat([input_ids, torch.tensor(continuations)], dim=1),
            scores=tuple(scores),
        )


def test_forward_accepts_question_list_and_dataloader(tmp_path: Path) -> None:
    tokenizer = MockTokenizer()
    model = MockLLM([3, 4], confident=[True, False])
    entropy_llm = EntropyLLM(model, tokenizer=tokenizer, prompt_sys="Be helpful.")
    save_path = tmp_path / "outputs.json"

    result = entropy_llm.forward(
        ["Question 1", "Question 2"],
        save_path=save_path,
    )

    assert result["questions"] == ["Question 1", "Question 2"]
    assert result["responses"] == ["generated answer", "another answer"]
    assert result["response_lengths"] == [2, 2]
    assert "logits_dir" in result
    assert Path(result["logits_dir"]).is_dir()
    assert json.loads(save_path.read_text(encoding="utf-8")) == result

    uq_scores = EntropyLLM.token_uq(
        save_path,
        methods=["token_entropy", "max_prob", "seq_prob", "perplexity"],
    )
    assert set(uq_scores) == {"token_entropy", "max_prob", "seq_prob", "perplexity"}
    assert all(len(values) == 2 for values in uq_scores.values())
    assert uq_scores["token_entropy"][0] < uq_scores["token_entropy"][1]

    loader = DataLoader(
        [("Question 3", "Reference 3"), ("Question 4", "Reference 4")],
        batch_size=2,
    )
    loader_result = EntropyLLM(
        MockLLM([3, 4]),
        tokenizer=tokenizer,
    ).forward(loader)

    assert loader_result["questions"] == ["Question 3", "Question 4"]
    assert loader_result["ground_truth"] == ["Reference 3", "Reference 4"]

    batched_dict_result = EntropyLLM(
        MockLLM([3, 4, 3]),
        tokenizer=tokenizer,
    ).forward(
        [
            {"question": ["Question 5", "Question 6"], "answer": ["Answer 5", "Answer 6"]},
            {"question": "Question 7", "answer": "Answer 7"},
        ]
    )
    assert batched_dict_result["questions"] == ["Question 5", "Question 6", "Question 7"]
    assert batched_dict_result["ground_truth"] == ["Answer 5", "Answer 6", "Answer 7"]


def test_forward_batches_sequences_and_restores_tokenizer_state() -> None:
    tokenizer = MockTokenizer()
    model = MockLLM([3, 4, 3], eos_positions=[1, 2, 1])
    result = EntropyLLM(model, tokenizer=tokenizer).forward(
        ["Q", "A longer question", "Third question"],
        batch_size=2,
    )

    assert result["questions"] == ["Q", "A longer question", "Third question"]
    assert result["response_lengths"] == [2, 3, 2]
    assert model.calls == 3
    assert model.attention_masks[0].shape[0] == 2
    assert torch.all(model.attention_masks[0][:, 0] == 1)
    assert tokenizer.batch_settings == [("left", "<eos>")]
    assert tokenizer.padding_side == "right"
    assert tokenizer.pad_token is None


class ChatTemplateTokenizer(MockTokenizer):
    chat_template = "test-template"

    def __init__(self) -> None:
        super().__init__()
        self.messages: list[list[dict[str, str]]] = []

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        *,
        tokenize: bool,
        add_generation_prompt: bool,
    ) -> str:
        assert tokenize is False
        assert add_generation_prompt is True
        self.messages.append(messages)
        return f"chat: {messages[-1]['content']}"


def test_format_prompt_uses_chat_template_when_available() -> None:
    chat_tokenizer = ChatTemplateTokenizer()
    llm = EntropyLLM(
        MockLLM([3]),
        tokenizer=chat_tokenizer,
        prompt_sys="Be concise.",
    )
    llm.forward(["Question"])
    assert chat_tokenizer.messages == [
        [
            {"role": "system", "content": "Be concise."},
            {"role": "user", "content": "Question"},
        ]
    ]
    assert chat_tokenizer.prompts == ["chat: Question"]

    plain_tokenizer = MockTokenizer()
    plain_llm = EntropyLLM(MockLLM([3]), tokenizer=plain_tokenizer, prompt_sys="Be concise.")
    plain_llm.forward(["Question"])
    assert plain_tokenizer.prompts == ["Be concise.\n\nQuestion"]

    judge_tokenizer = ChatTemplateTokenizer()
    judge_model = MockLLM([5, 6])
    judge_llm = EntropyLLM(
        MockLLM([3, 4]),
        model_eval=judge_model,
        tokenizer=plain_tokenizer,
        tokenizer_eval=judge_tokenizer,
        prompt_sys="Generation only.",
    )
    judge_llm.eval(
        {
            "questions": ["Question 1", "Question 2"],
            "responses": ["Response 1", "Response 2"],
        },
        batch_size=2,
    )
    assert len(judge_tokenizer.messages) == 2
    assert all(len(messages) == 1 for messages in judge_tokenizer.messages)
    assert all(messages[0]["role"] == "user" for messages in judge_tokenizer.messages)
    assert all(
        "Generation only." not in messages[0]["content"] for messages in judge_tokenizer.messages
    )


def test_eval_without_data_and_entropy_with_negative_infinity(tmp_path: Path) -> None:
    tokenizer = MockTokenizer()
    entropy_llm = EntropyLLM(
        MockLLM([3], masked=[True]),
        tokenizer=tokenizer,
        prompt_sys="Generation system prompt.",
    )

    assert entropy_llm.training
    assert entropy_llm.eval() is entropy_llm
    assert not entropy_llm.training

    save_path = tmp_path / "masked.json"
    result = entropy_llm.forward(["Question"], save_path=save_path)
    assert result["response_lengths"] == [2]

    uq_scores = EntropyLLM.token_uq(save_path, methods=["token_entropy"])
    assert torch.isfinite(torch.tensor(uq_scores["token_entropy"])).all()
    assert "Generation system prompt." not in entropy_llm._judge_prompt(
        "Question",
        "Response",
        "Reference",
    )
    with pytest.warns(UserWarning, match="ambiguous"):
        assert EntropyLLM._parse_judgment("Unable to determine.") == 0


def test_eos_token_ids_use_explicit_value_or_union_of_defaults() -> None:
    model = MockLLM([3])
    model.generation_config = SimpleNamespace(eos_token_id=torch.tensor([2, 3]))
    tokenizer = MockTokenizer()
    tokenizer.eos_token_id = [3, 4]

    assert EntropyLLM._eos_token_ids(model, tokenizer, {}) == {2, 3, 4}
    assert EntropyLLM._eos_token_ids(model, tokenizer, {"eos_token_id": None}) == {2, 3, 4}
    assert EntropyLLM._eos_token_ids(model, tokenizer, {"eos_token_id": 7}) == {7}


def test_eval_updates_one_json_with_accuracy(tmp_path: Path) -> None:
    tokenizer = MockTokenizer()
    path = tmp_path / "results.json"
    EntropyLLM(
        MockLLM([3, 4], confident=[True, False]),
        tokenizer=tokenizer,
    ).forward(
        [
            {"question": "Question 1", "answer": "Reference 1"},
            {"question": "Question 2", "answer": "Reference 2"},
        ],
        save_path=path,
    )
    judge_model = MockLLM([5, 6])
    evaluator = EntropyLLM(judge_model, tokenizer=tokenizer)
    evaluated = evaluator.eval(path)

    assert evaluated["accu"] == [1, 0]
    assert json.loads(path.read_text(encoding="utf-8")) == evaluated
    assert all(call["max_new_tokens"] == 10 for call in judge_model.generation_kwargs)
    assert set(evaluated) == {
        "questions",
        "responses",
        "response_lengths",
        "logits_dir",
        "ground_truth",
        "accu",
    }


def test_generation_uses_default_max_new_tokens_only_without_length_kwargs() -> None:
    model = MockLLM([3])
    EntropyLLM(model, tokenizer=MockTokenizer()).forward(["Question"])
    assert model.generation_kwargs[0]["max_new_tokens"] == 256

    model = MockLLM([3])
    EntropyLLM(model, tokenizer=MockTokenizer()).forward(["Question"], max_length=32)
    assert "max_new_tokens" not in model.generation_kwargs[0]
    assert model.generation_kwargs[0]["max_length"] == 32


def test_batch_size_validation_and_tokenizer_restoration_on_generation_error() -> None:
    tokenizer = MockTokenizer()
    entropy_llm = EntropyLLM(MockLLM([3, 4], fail=True), tokenizer=tokenizer)

    with pytest.raises(ValueError, match="batch_size must be at least 1"):
        entropy_llm.forward(["Question"], batch_size=0)
    with pytest.raises(ValueError, match="batch_size must be at least 1"):
        entropy_llm.eval({}, batch_size=0)
    with pytest.raises(RuntimeError, match="Mock generation failure"):
        entropy_llm.forward(["First question", "Second question"], batch_size=2)

    assert tokenizer.padding_side == "right"
    assert tokenizer.pad_token is None
