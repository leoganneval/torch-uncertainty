from abc import ABC, abstractmethod
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn


class PostProcessingLLM(nn.Module, ABC):
    """Abstract base class for post-processing methods that wrap a language model."""

    def __init__(self, model: nn.Module, tokenizer: Any | None = None) -> None:
        """Store the language model and its tokenizer.

        Args:
            model: The language model used to generate responses.
            tokenizer: Tokenizer associated with ``model``. It is optional so that
                callers can construct the module without importing Hugging Face.
        """
        super().__init__()
        self.model = model
        self.tokenizer = tokenizer

    def generate(
        self,
        prompt: str | list[str],
        *,
        model: nn.Module | None = None,
        tokenizer: Any | None = None,
        greedy: bool = True,
        **generate_kwargs: Any,
    ) -> tuple[Any, int]:
        """Tokenize a prompt and call Hugging Face-style generation.

        Generation always requests per-token scores and a structured result. The
        returned integer is the input prompt length, used to separate generated
        tokens from prompt tokens in ``sequences``.
        """
        generation_model = self.model if model is None else model
        generation_tokenizer = self.tokenizer if tokenizer is None else tokenizer
        if generation_tokenizer is None:
            raise ValueError("A tokenizer is required to generate from question strings.")

        if isinstance(prompt, list):
            encoded = generation_tokenizer(prompt, return_tensors="pt", padding=True)
        else:
            encoded = generation_tokenizer(prompt, return_tensors="pt")
        if not isinstance(encoded, Mapping) or not isinstance(encoded.get("input_ids"), Tensor):
            raise TypeError("The tokenizer must return a mapping containing tensor 'input_ids'.")
        prompt_length = encoded["input_ids"].shape[-1]
        device = getattr(generation_model, "device", None)
        if device is None:
            try:
                device = next(generation_model.parameters()).device
            except StopIteration:
                device = None
        else:
            device = torch.device(device)

        model_inputs = {
            key: value.to(device) if device is not None and isinstance(value, Tensor) else value
            for key, value in encoded.items()
        }
        generation_kwargs = dict(generate_kwargs)
        if "max_new_tokens" not in generation_kwargs and "max_length" not in generation_kwargs:
            generation_kwargs["max_new_tokens"] = 256
        generation_kwargs.update(
            do_sample=not greedy,
            output_scores=True,
            return_dict_in_generate=True,
            num_return_sequences=1,
        )
        was_training = generation_model.training
        generation_model.eval()
        try:
            with torch.inference_mode():
                output = generation_model.generate(**model_inputs, **generation_kwargs)
        finally:
            generation_model.train(was_training)
        return output, prompt_length

    @abstractmethod
    def forward(
        self,
        data: Any,
        save_path: str | Path | None = None,
        greedy: bool = True,
        **generate_kwargs: Any,
    ) -> dict:
        """Generate responses and their uncertainty estimates."""

    @abstractmethod
    def eval(
        self,
        dico: dict | str | Path | None = None,
        save_path: str | Path | None = None,
        greedy: bool = True,
        **generate_kwargs: Any,
    ) -> dict | nn.Module:
        """Evaluate previously generated responses."""
        if dico is None:
            return super().eval()
        raise NotImplementedError
