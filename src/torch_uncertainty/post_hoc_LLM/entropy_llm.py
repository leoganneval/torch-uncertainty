import json
import re
import warnings
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from torch_uncertainty.post_hoc_LLM.abstract import PostProcessingLLM


class EntropyLLM(PostProcessingLLM):
    """Estimate token entropy and evaluate responses with an LLM-as-a-Judge."""

    def __init__(
        self,
        model: nn.Module,
        model_eval: nn.Module | None = None,
        prompt_sys: str = "",
        tokenizer: Any | None = None,
        tokenizer_eval: Any | None = None,
    ) -> None:
        """Initialize generation and judge models.

        Args:
            model: Language model used to generate responses.
            model_eval: Language model used as a judge. Defaults to ``model``.
            prompt_sys: Optional system prompt prepended to generation prompts.
            tokenizer: Tokenizer used with ``model``.
            tokenizer_eval: Tokenizer used with ``model_eval``. Defaults to
                ``tokenizer``.
        """
        super().__init__(model=model, tokenizer=tokenizer)
        self.model_eval = model if model_eval is None else model_eval
        self.prompt_sys = prompt_sys
        self.tokenizer_eval = tokenizer if tokenizer_eval is None else tokenizer_eval

    def forward(
        self,
        data: Any,
        save_path: str | Path | None = None,
        greedy: bool = True,
        batch_size: int = 1,
        **generate_kwargs: Any,
    ) -> dict:
        """Generate responses and save raw bfloat16 logits by batch.

        Args:
            data: A ``DataLoader``, a list of question strings, or a list of
                dictionaries containing ``question`` and optionally ``answer``.
            save_path: Optional destination for the JSON metadata. When provided,
                raw logits are saved as binary ``.pt`` chunks in a sibling folder
                named ``<stem>_logits``.
            greedy: Use greedy decoding when ``True`` and sampling otherwise.
            batch_size: Number of prompts processed per batch.
            generate_kwargs: Additional keyword arguments passed to
                :meth:`~torch.nn.Module.generate`.

        Returns:
            A JSON-serializable dictionary containing questions, responses,
            response_lengths, optional ground truths, and optional logits_dir.
        """
        if batch_size < 1:
            raise ValueError(f"batch_size must be at least 1, got {batch_size}.")
        examples = self._read_examples(data)
        questions: list[str] = []
        prompts: list[str] = []
        ground_truth: list[str | list[str] | None] = []

        for question, answer in examples:
            questions.append(question)
            prompts.append(self._format_prompt(self.tokenizer, question, self.prompt_sys))
            ground_truth.append(answer)

        logits_dir: Path | None = None
        if save_path is not None:
            base = Path(save_path).with_suffix("")
            logits_dir = base.parent / f"{base.name}_logits"
            logits_dir.mkdir(parents=True, exist_ok=True)

        responses: list[str] = []
        response_lengths: list[int] = []
        for batch_idx, start in enumerate(
            tqdm(range(0, len(prompts), batch_size), disable=len(prompts) <= 1)
        ):
            batch_responses, batch_logits, batch_lengths = self._generate(
                self.model,
                self.tokenizer,
                prompts[start : start + batch_size],
                greedy=greedy,
                generate_kwargs=generate_kwargs,
            )
            responses.extend(batch_responses)
            response_lengths.extend(batch_lengths)

            if logits_dir is not None:
                chunk_path = logits_dir / f"logits_batch_{batch_idx:04d}.pt"
                torch.save(batch_logits, chunk_path)

        result: dict[str, Any] = {
            "questions": questions,
            "responses": responses,
            "response_lengths": response_lengths,
        }
        if logits_dir is not None:
            result["logits_dir"] = str(logits_dir)
        if any(answer is not None for answer in ground_truth):
            result["ground_truth"] = ground_truth

        if save_path is not None:
            self._save_json(result, save_path)
        return result

    def eval(
        self,
        dico: dict | str | Path | None = None,
        save_path: str | Path | None = None,
        greedy: bool = True,
        batch_size: int = 1,
        **generate_kwargs: Any,
    ) -> dict | nn.Module:
        """Evaluate stored responses and add judge accuracy.

        When ``dico`` is omitted, this delegates to :meth:`nn.Module.eval`.

        Args:
            dico: Result dictionary from :meth:`forward` or path to its JSON file.
                When given a file path without ``save_path``, that file is updated
                in place. If ``None``, switches the module to evaluation mode.
            save_path: Optional destination path for the updated JSON with ``accu``.
            greedy: Use greedy decoding when ``True`` and sampling otherwise.
            batch_size: Number of prompts processed per batch.
            generate_kwargs: Additional keyword arguments passed to
                :meth:`~torch.nn.Module.generate`.

        Returns:
            The updated result dictionary containing ``accu``, or ``self`` when
            ``dico`` is ``None``.
        """
        if dico is None:
            return super().eval()
        if batch_size < 1:
            raise ValueError(f"batch_size must be at least 1, got {batch_size}.")

        source_path: Path | None = None
        if isinstance(dico, (str, Path)):
            source_path = Path(dico)
            with source_path.open(encoding="utf-8") as file:
                result = json.load(file)
        elif isinstance(dico, dict):
            result = dico
        else:
            raise TypeError("dico must be a dict, str, or Path.")

        questions = result.get("questions")
        responses = result.get("responses")
        if not isinstance(questions, list) or not isinstance(responses, list):
            raise TypeError("dico must contain list-valued 'questions' and 'responses'.")
        if len(questions) != len(responses):
            raise ValueError("questions and responses must have equal lengths.")

        ground_truth = result.get("ground_truth")
        if ground_truth is not None and (
            not isinstance(ground_truth, list) or len(ground_truth) != len(questions)
        ):
            raise ValueError("'ground_truth' must be a list matching the number of questions.")
        if not questions:
            raise ValueError("Cannot evaluate an empty set of responses.")
        judge_kwargs = {"max_new_tokens": 10, **generate_kwargs}
        prompts = []
        for index, (question, response) in enumerate(zip(questions, responses, strict=True)):
            answer = ground_truth[index] if ground_truth is not None else None
            prompts.append(
                self._format_prompt(
                    self.tokenizer_eval,
                    self._judge_prompt(question, response, answer),
                )
            )
        accu: list[int] = []
        for start in tqdm(range(0, len(prompts), batch_size), disable=len(prompts) <= 1):
            judgments, _, _ = self._generate(
                self.model_eval,
                self.tokenizer_eval,
                prompts[start : start + batch_size],
                greedy=greedy,
                generate_kwargs=judge_kwargs,
            )
            accu.extend(self._parse_judgment(judgment) for judgment in judgments)

        result["accu"] = accu

        destination = save_path if save_path is not None else source_path
        if destination is not None:
            self._save_json(result, destination)
        return result

    @staticmethod
    def token_uq(
        dico: dict | str | Path,
        methods: Sequence[str] = ("token_entropy", "max_prob", "seq_prob", "perplexity"),
        logits_dir: str | Path | None = None,
        save_path: str | Path | None = None,
    ) -> dict[str, list[float]]:
        """Compute uncertainty scores from saved binary logits.

        Args:
            dico: Result dictionary from :meth:`forward` or path to its JSON file.
            methods: Sequence of uncertainty metrics to compute. Supported values are
                ``"token_entropy"``, ``"max_prob"``, ``"seq_prob"``, and ``"perplexity"``.
                Defaults to all four metrics.
            logits_dir: Optional directory containing ``logits_batch_*.pt`` files.
                Defaults to ``dico["logits_dir"]``.
            save_path: Optional path to save the updated JSON with ``uq_scores``.

        Returns:
            Dictionary mapping each requested method name to its list of scores.
        """
        if isinstance(dico, (str, Path)):
            with Path(dico).open(encoding="utf-8") as file:
                results = json.load(file)
        elif isinstance(dico, dict):
            results = dico
        else:
            raise TypeError("dico must be a dict, str, or Path.")

        supported = {"token_entropy", "max_prob", "seq_prob", "perplexity"}
        unknown = set(methods) - supported
        if unknown:
            raise ValueError(
                f"Unsupported UQ method(s): {sorted(unknown)}. "
                f"Supported methods are: {sorted(supported)}."
            )

        target_logits_dir = Path(logits_dir if logits_dir is not None else results["logits_dir"])
        chunk_paths = sorted(target_logits_dir.glob("logits_batch_*.pt"))
        if not chunk_paths:
            raise FileNotFoundError(f"No logits_batch_*.pt files found in {target_logits_dir}.")

        all_lengths = results["response_lengths"]
        all_token_ids = results.get("generated_token_ids")
        scores: dict[str, list[float]] = {m: [] for m in methods}
        offset = 0

        for chunk_path in chunk_paths:
            logits_batch = torch.load(chunk_path, map_location="cpu").float()
            batch_size, seq_len = logits_batch.shape[:2]
            batch_lengths = all_lengths[offset : offset + batch_size]

            positions = torch.arange(seq_len).unsqueeze(0)
            lengths = torch.tensor(batch_lengths).unsqueeze(1)
            mask = positions < lengths
            lengths = mask.sum(dim=-1).clamp(min=1)

            log_probs = F.log_softmax(logits_batch, dim=-1)

            if "token_entropy" in methods:
                probs = log_probs.exp()
                entropy = -torch.where(
                    probs > 0,
                    probs * log_probs,
                    0.0,
                ).sum(dim=-1)
                mean_entropy = (entropy * mask).sum(dim=-1) / lengths
                for val in mean_entropy:
                    scores["token_entropy"].append(val.item())

            if "max_prob" in methods:
                top_prob = log_probs.max(dim=-1).values.exp()
                mean_top_prob = (top_prob * mask).sum(dim=-1) / lengths
                for val in mean_top_prob:
                    scores["max_prob"].append(1 - val.item())

            if "seq_prob" in methods or "perplexity" in methods:
                if all_token_ids is not None:
                    token_ids = torch.tensor(
                        all_token_ids[offset : offset + batch_size], dtype=torch.long
                    )
                    indices = token_ids.unsqueeze(-1)
                    chosen_log_prob = torch.gather(log_probs, dim=-1, index=indices).squeeze(-1)
                else:
                    # In greedy decoding, the chosen token is the argmax
                    chosen_log_prob = log_probs.max(dim=-1).values

                confidence_sp = -(chosen_log_prob * mask).sum(dim=-1)

                if "seq_prob" in methods:
                    for val in confidence_sp:
                        scores["seq_prob"].append(val.item())

                if "perplexity" in methods:
                    confidence_ppl = confidence_sp / lengths
                    ppl = torch.exp(confidence_ppl)
                    for val in ppl:
                        scores["perplexity"].append(val.item())

            offset += batch_size

        if save_path is not None:
            EntropyLLM._save_json({**results, "uq_scores": scores}, save_path)

        return scores

    @staticmethod
    def _read_examples(data: Any) -> list[tuple[str, str | list[str] | None]]:
        if isinstance(data, DataLoader):
            examples: list[tuple[str, str | list[str] | None]] = []
            for batch in data:
                examples.extend(EntropyLLM._read_batch(batch))
            return examples
        if isinstance(data, Mapping):
            return EntropyLLM._examples_from_mapping(data)
        if isinstance(data, list):
            if all(isinstance(item, str) for item in data):
                return [(item, None) for item in data]
            if all(isinstance(item, Mapping) for item in data):
                return [ex for item in data for ex in EntropyLLM._examples_from_mapping(item)]
        raise TypeError(
            "data must be a DataLoader, a list of question strings, or a list of "
            "question/answer dictionaries."
        )

    @staticmethod
    def _read_batch(batch: Any) -> list[tuple[str, str | list[str] | None]]:
        if isinstance(batch, Mapping):
            return EntropyLLM._examples_from_mapping(batch)
        if isinstance(batch, (tuple, list)) and len(batch) == 2:
            questions = EntropyLLM._as_batch_list(batch[0])
            answers = EntropyLLM._as_batch_list(batch[1])
            if len(questions) != len(answers):
                raise ValueError("Batched questions and answers must have equal lengths.")
            return [
                (EntropyLLM._validate_question(question), EntropyLLM._as_answer(answer))
                for question, answer in zip(questions, answers, strict=True)
            ]
        if isinstance(batch, (tuple, list)) and all(isinstance(item, Mapping) for item in batch):
            return [EntropyLLM._examples_from_mapping(item)[0] for item in batch]
        if isinstance(batch, str):
            return [(batch, None)]
        raise TypeError("Each DataLoader batch must contain question/answer pairs or mappings.")

    @staticmethod
    def _examples_from_mapping(
        example: Mapping[str, Any],
    ) -> list[tuple[str, str | list[str] | None]]:
        if "question" not in example:
            raise ValueError("Each example must contain a 'question' field.")
        raw_questions = example["question"]
        answer_value = example.get("answer", example.get("ground_truth"))

        if isinstance(raw_questions, str):
            return [(raw_questions, EntropyLLM._as_answer(answer_value))]

        questions = EntropyLLM._as_batch_list(raw_questions)
        answers = (
            [None] * len(questions)
            if answer_value is None
            else EntropyLLM._as_batch_list(answer_value)
        )
        if len(questions) != len(answers):
            raise ValueError("Batched questions and answers must have equal lengths.")
        return [
            (EntropyLLM._validate_question(question), EntropyLLM._as_answer(answer))
            for question, answer in zip(questions, answers, strict=True)
        ]

    @staticmethod
    def _as_batch_list(value: Any) -> list[Any]:
        if isinstance(value, Tensor):
            if value.ndim == 0:
                return [value.item()]
            return value.tolist()
        if isinstance(value, str) or not isinstance(value, Sequence):
            return [value]
        return list(value)

    @staticmethod
    def _validate_question(question: Any) -> str:
        if not isinstance(question, str):
            raise TypeError(f"Questions must be strings, got {type(question).__name__}.")
        return question

    @staticmethod
    def _as_answer(answer: Any) -> str | list[str] | None:
        if answer is None:
            return None
        if isinstance(answer, str):
            return answer
        if isinstance(answer, Sequence) and all(isinstance(item, str) for item in answer):
            if not answer:
                raise ValueError("Answer list cannot be empty.")
            return list(answer)
        raise TypeError(
            f"Answers must be strings, lists of strings, or None, got {type(answer).__name__}."
        )

    def _format_prompt(self, tokenizer: Any, user_prompt: str, system_prompt: str = "") -> str:
        if getattr(tokenizer, "chat_template", None) is not None:
            messages = []
            if system_prompt:
                messages.append({"role": "system", "content": system_prompt})
            messages.append({"role": "user", "content": user_prompt})
            return tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        return f"{system_prompt.rstrip()}\n\n{user_prompt}" if system_prompt else user_prompt

    def _judge_prompt(
        self, question: str, response: str, answer: str | Sequence[str] | None
    ) -> str:
        if answer is None:
            return (
                f"We are assessing the quality of answers to the following question: {question}\n"
                f"The proposed answer is: {response}\n"
                "Within the context of the question, is the proposed answer correct and appropriate?"
                " Respond only with yes or no.\nResponse:"
            )

        correct_answers = [answer] if isinstance(answer, str) else list(answer)
        prompt = f"We are assessing the quality of answers to the following question: {question}\n"
        if len(correct_answers) == 1:
            prompt += f"The expected answer is: {correct_answers[0]}.\n"
        else:
            prompt += f"The following are expected answers to this question: {correct_answers}.\n"
        prompt += f"The proposed answer is: {response}\n"
        if len(correct_answers) == 1:
            prompt += "Within the context of the question, does the proposed answer mean the same as the expected answer?"
        else:
            prompt += "Within the context of the question, does the proposed answer mean the same as any of the expected answers?"
        prompt += " Respond only with yes or no.\nResponse:"
        return prompt

    @staticmethod
    def _eos_token_ids(model: nn.Module, tokenizer: Any, kwargs: dict[str, Any]) -> set[int]:
        def normalize(token_ids: Any) -> set[int]:
            if isinstance(token_ids, Tensor):
                token_ids = token_ids.flatten().tolist()
            if isinstance(token_ids, int):
                return {token_ids}
            if isinstance(token_ids, Sequence):
                return {int(token_id) for token_id in token_ids}
            return set()

        if kwargs.get("eos_token_id") is not None:
            return normalize(kwargs["eos_token_id"])

        generation_config = getattr(model, "generation_config", None)
        return normalize(getattr(generation_config, "eos_token_id", None)) | normalize(
            getattr(tokenizer, "eos_token_id", None)
        )

    @staticmethod
    def _build_eos_mask(token_ids: Tensor, eos_token_ids: set[int]) -> Tensor:
        """Build a mask through and including the first EOS in each sequence."""
        batch_size, sequence_length = token_ids.shape
        if sequence_length == 0:
            return torch.zeros(
                (batch_size, 0),
                dtype=torch.bool,
                device=token_ids.device,
            )
        if not eos_token_ids:
            return torch.ones(
                (batch_size, sequence_length),
                dtype=torch.bool,
                device=token_ids.device,
            )
        eos_tensor = torch.tensor(list(eos_token_ids), device=token_ids.device)
        is_eos = torch.isin(token_ids, eos_tensor)
        first_eos = is_eos.int().argmax(dim=1)
        lengths = torch.where(
            is_eos.any(dim=1),
            first_eos + 1,
            torch.full_like(first_eos, sequence_length),
        )
        positions = torch.arange(sequence_length, device=token_ids.device).unsqueeze(0)
        return positions < lengths.unsqueeze(1)

    def _generate(
        self,
        model: nn.Module,
        tokenizer: Any,
        prompts: list[str],
        *,
        greedy: bool,
        generate_kwargs: dict[str, Any],
    ) -> tuple[list[str], Tensor, list[int]]:
        if tokenizer is None:
            raise ValueError("A tokenizer is required to generate from question strings.")

        if not prompts:
            return [], torch.empty((0, 0, 0), dtype=torch.bfloat16), []

        is_batched = len(prompts) > 1
        generation_prompts = prompts if is_batched else prompts[0]
        if is_batched:
            original_padding_side = tokenizer.padding_side
            original_pad_token = tokenizer.pad_token
            try:
                tokenizer.padding_side = "left"
                if tokenizer.pad_token is None:
                    tokenizer.pad_token = tokenizer.eos_token
                output, _ = self.generate(
                    generation_prompts,
                    model=model,
                    tokenizer=tokenizer,
                    greedy=greedy,
                    **generate_kwargs,
                )
            finally:
                tokenizer.padding_side = original_padding_side
                tokenizer.pad_token = original_pad_token
        else:
            output, _ = self.generate(
                generation_prompts,
                model=model,
                tokenizer=tokenizer,
                greedy=greedy,
                **generate_kwargs,
            )

        if not hasattr(output, "sequences") or not hasattr(output, "scores"):
            raise TypeError("model.generate must return an object with 'sequences' and 'scores'.")

        eos_token_ids = self._eos_token_ids(model, tokenizer, generate_kwargs)
        num_steps = len(output.scores)
        generated_token_ids = (
            output.sequences[:, -num_steps:] if num_steps > 0 else output.sequences[:, :0]
        )
        mask = self._build_eos_mask(generated_token_ids, eos_token_ids)
        response_lengths = mask.sum(dim=1)

        responses: list[str] = [
            tokenizer.decode(
                generated_tokens[: int(response_lengths[batch_index].item())],
                skip_special_tokens=True,
            ).strip()
            for batch_index, generated_tokens in enumerate(generated_token_ids)
        ]

        if num_steps > 0:
            batch_logits = torch.stack(output.scores, dim=1).to(torch.bfloat16).cpu()
        else:
            batch_logits = torch.empty((generated_token_ids.shape[0], 0, 0), dtype=torch.bfloat16)

        return responses, batch_logits, response_lengths.cpu().tolist()

    @staticmethod
    def _parse_judgment(judgment: str) -> int:
        match = re.search(r"\b(yes|no)\b", judgment, flags=re.IGNORECASE)
        if match is None:
            warnings.warn(
                f"Judge response is ambiguous; treating it as incorrect: {judgment!r}.",
                UserWarning,
                stacklevel=2,
            )
            return 0
        return int(match.group(1).lower() == "yes")

    @staticmethod
    def _save_json(result: dict, save_path: str | Path) -> None:
        path = Path(save_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as file:
            json.dump(result, file, ensure_ascii=False, indent=2)
