"""Shared Search-R1 query policy and document ranking for the IR testbed."""

from __future__ import annotations

import json
import re
import time
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Protocol

MODEL_ID = "PeterJinGo/SearchR1-nq_hotpotqa_train-qwen2.5-3b-it-em-ppo"
MODEL_REVISION = "67abf217620edc20058d2570f74775d3a690a9b7"
# Base v0.2 checkpoint kept whitelisted for protocol diagnosis comparisons.
BASE_MODEL_ID = "PeterJinGo/SearchR1-nq_hotpotqa_train-qwen2.5-3b-em-ppo-v0.2"
BASE_MODEL_REVISION = "1f8407f4b3723c8934e6ef4df0d9dea5391b9d59"
INSTRUCT_MODEL_ID = MODEL_ID
INSTRUCT_MODEL_REVISION = MODEL_REVISION
KNOWN_MODELS = {MODEL_ID: MODEL_REVISION, BASE_MODEL_ID: BASE_MODEL_REVISION}
ACTION_RE = re.compile(r"<(search|answer)>(.*?)</\1>", re.DOTALL)
STOP_STRINGS = ("</search>", "</answer>")
STOP_RE = re.compile("|".join(map(re.escape, STOP_STRINGS)))
QWEN_EOS_IDS = (151645, 151643)
OBSERVATION_TEMPLATE = "\n\n{action}{observation}\n\n"

# Official Search-R1 inference prompt from PeterGriffinJin/Search-R1 infer.py.
PROMPT = (
    "Answer the given question. "
    "You must conduct reasoning inside <think> and </think> first every time you get new information. "
    "After reasoning, if you find you lack some knowledge, you can call a search engine by <search> query </search> "
    "and it will return the top searched results between <information> and </information>. "
    "You can search as many times as your want. "
    "If you find no further external knowledge needed, you can directly provide the answer inside <answer> and </answer>, "
    "without detailed illustrations. For example, <answer> Beijing </answer>. Question: {question}\n"
)


@dataclass(frozen=True)
class AgentConfig:
    action_budget: int = 4
    observation_depth: int = 3
    retrieval_depth: int = 101
    fusion_depth: int = 101
    rrf_k: int = 60
    max_new_tokens: int = 1024
    temperature: float = 0.7
    generation_timeout_s: float | None = None

    def __post_init__(self):
        if min(self.action_budget, self.observation_depth, self.retrieval_depth, self.fusion_depth, self.rrf_k) < 0:
            raise ValueError("Action budget, retrieval depths, and RRF constant must be nonnegative")
        if self.max_new_tokens < 1 or self.temperature < 0:
            raise ValueError("Maximum new tokens must be positive and temperature must be nonnegative")
        if self.generation_timeout_s is not None and self.generation_timeout_s <= 0:
            raise ValueError("Generation timeout must be positive")


@dataclass(frozen=True)
class GenerationResult:
    text: str
    stop_reason: str
    matched_stop: str | None = None
    token_count: int | None = None
    latency_ms: float = 0.0


@dataclass(frozen=True)
class SearchEvent:
    step: int
    action: str
    status: str
    value: str
    generation: GenerationResult
    document_ids: tuple[str, ...] = ()
    observation: str | None = None


@dataclass(frozen=True)
class AgentResult:
    ranking: Mapping[str, float]
    events: tuple[SearchEvent, ...]
    answer: str | None
    stop_reason: str
    provenance: str

    def __post_init__(self):
        object.__setattr__(self, "ranking", MappingProxyType(dict(self.ranking)))


class Retriever(Protocol):
    def search(self, text: str, depth: int) -> dict[str, float]: ...


class GenerationBackend(Protocol):
    provenance: str

    def prepare_prompt(self, prompt: str) -> str: ...

    def generate(self, prompt: str, assistant_prefix: str, *, config: AgentConfig) -> GenerationResult: ...


def format_prompt(question: str) -> str:
    question = question.strip()
    if not question.endswith("?"):
        question += "?"
    return PROMPT.format(question=question)


def parse_first_action(text: str) -> tuple[str | None, str]:
    match = ACTION_RE.search(text)
    return (match.group(1), match.group(2).strip()) if match else (None, "")


def rrf_fuse(
    rankings: Iterable[Mapping[str, float]],
    rrf_k: int = 60,
    depth: int = 101,
) -> dict[str, float]:
    """Fuse doc-to-score runs by rank, preserving input order for tied scores."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        ordered_docids = sorted(ranking, key=ranking.__getitem__, reverse=True)
        for rank, docid in enumerate(ordered_docids, 1):
            scores[docid] = scores.get(docid, 0.0) + 1.0 / (rrf_k + rank)
    return dict(sorted(scores.items(), key=lambda item: -item[1])[:depth])


class BM25Retriever:
    """Build the testbed's BM25 index once and reuse it across queries."""

    def __init__(self, corpus: Mapping[str, Mapping[str, str]]):
        import numpy as np
        from nltk.corpus import stopwords
        from nltk.stem import PorterStemmer
        from rank_bm25 import BM25Okapi
        from sklearn.feature_extraction.text import CountVectorizer

        self.corpus = corpus
        self._ids = tuple(corpus)
        self._argsort = np.argsort
        self._porter = PorterStemmer()
        self._analyze = CountVectorizer().build_analyzer()
        self._index = None
        if not self._ids:
            return
        try:
            self._stopwords = set(stopwords.words("english"))
        except LookupError as exc:
            raise LookupError(
                "NLTK English stopwords are required. Install them with python -m nltk.downloader stopwords."
            ) from exc

        # Match testbed.doc_texts without importing the testbed into this core.
        documents = [
            " ".join((doc["title"] + " " + doc["text"]).split()[:200])
            for doc in corpus.values()
        ]
        tokenized = [self._preprocess(text) for text in documents]
        # BM25Okapi divides by the number of terms when computing its average IDF.
        if any(tokenized):
            self._index = BM25Okapi(tokenized, k1=1.2, b=0.75)

    def _preprocess(self, text: str) -> list[str]:
        return [self._porter.stem(token) for token in self._analyze(text) if token not in self._stopwords]

    def search(self, text: str, depth: int) -> dict[str, float]:
        if depth <= 0:
            return {}
        if self._index is None:
            return dict.fromkeys(self._ids[:depth], 0.0)
        scores = self._index.get_scores(self._preprocess(text))
        # Use the baseline's NumPy ordering, including its exact ordering of ties.
        return {self._ids[j]: float(scores[j]) for j in self._argsort(-scores)[:depth]}


def _query_key(text: str) -> str:
    return " ".join(text.casefold().split())


def _format_observation(
    corpus: Mapping[str, Mapping[str, str]],
    document_ids: tuple[str, ...],
) -> str:
    passages = []
    for number, docid in enumerate(document_ids, 1):
        document = corpus.get(docid, {})
        title, text = document.get("title", ""), document.get("text", "")
        passages.append(f"Doc {number}(Title: {title}) {text}\n")
    return "<information>" + "".join(passages) + "</information>"


def run_search_agent(
    question: str,
    retriever: Retriever,
    backend: GenerationBackend,
    config: AgentConfig,
) -> AgentResult:
    """Rank original and generated queries and retain the assistant trajectory."""
    original = retriever.search(question, config.retrieval_depth)
    rankings = [original]
    seen = {_query_key(question)}
    events = []
    answer, stop_reason = None, "action_budget_exhausted"
    assistant_prefix = ""
    prompt = backend.prepare_prompt(format_prompt(question)) if config.action_budget else ""
    corpus = getattr(retriever, "corpus", {})

    for step in range(1, config.action_budget + 1):
        generation = backend.generate(prompt, assistant_prefix, config=config)
        action, value = parse_first_action(generation.text)
        document_ids: tuple[str, ...] = ()
        observation = None
        if generation.stop_reason == "timeout":
            status, stop_reason = "timeout", "timeout"
        elif action is None:
            status = "truncated" if generation.stop_reason == "max_new_tokens" else "invalid"
        elif action == "answer" and value:
            status, stop_reason, answer = "ok", "answer", value
        elif action == "search":
            query_key = _query_key(value)
            if not query_key:
                status = "blank"
            elif query_key in seen:
                status = "duplicate"
            else:
                status = "ok"
                seen.add(query_key)
                ranking = retriever.search(value, config.retrieval_depth)
                rankings.append(ranking)
                document_ids = tuple(ranking)[:config.observation_depth]
            observation = _format_observation(corpus, document_ids)
        else:
            status = "invalid"

        events.append(SearchEvent(step, action or "invalid", status, value, generation, document_ids, observation))
        if stop_reason != "action_budget_exhausted":
            break

        match = ACTION_RE.search(generation.text)
        action_text = generation.text[:match.end()] if match else generation.text
        assistant_prefix += OBSERVATION_TEMPLATE.format(
            action=action_text, observation=observation or "",
        )

    ranking = original if len(rankings) == 1 else rrf_fuse(rankings, config.rrf_k, config.fusion_depth)
    return AgentResult(ranking, tuple(events), answer, stop_reason, backend.provenance)


class ScriptedBackend:
    """Consume a finite script of fixture responses, without loading a model."""

    provenance = "fixture"

    def __init__(self, responses: Iterable[str | GenerationResult]):
        self._responses = iter(tuple(responses))

    def prepare_prompt(self, prompt: str) -> str:
        return prompt

    def generate(self, prompt: str, assistant_prefix: str, *, config: AgentConfig) -> GenerationResult:
        try:
            response = next(self._responses)
        except StopIteration as exc:
            raise RuntimeError("Scripted Search-R1 responses exhausted") from exc
        if isinstance(response, GenerationResult):
            return response
        match = STOP_RE.search(response)
        if match:
            return GenerationResult(response[:match.end()], "stop_string", match.group())
        return GenerationResult(response, "eos")


def _dtype_kwargs(dtype) -> dict:
    """`dtype` on recent transformers, `torch_dtype` on older ones."""
    import transformers
    major, minor = (int(x) for x in transformers.__version__.split(".")[:2])
    return {"dtype": dtype} if (major, minor) >= (4, 56) else {"torch_dtype": dtype}


class TransformersBackend:
    """Run the locked Search-R1 checkpoint with a batch of one."""

    provenance = "live"

    def __init__(
        self,
        model: str | Path = MODEL_ID,
        revision: str = MODEL_REVISION,
        device: str = "auto",
        chat_template: str = "auto",
    ):
        if device not in {"auto", "cuda", "mps", "cpu"}:
            raise ValueError("Device must be auto, cuda, mps, or cpu")
        if chat_template not in {"auto", "on", "off"}:
            raise ValueError("chat_template must be auto, on, or off")
        self.model = str(model)
        if self.model in KNOWN_MODELS:
            if revision != KNOWN_MODELS[self.model]:
                raise ValueError(f"Search-R1 requires checkpoint revision {KNOWN_MODELS[self.model]} for {self.model}")
        elif revision != MODEL_REVISION:
            raise ValueError(f"Search-R1 requires checkpoint revision {MODEL_REVISION}")
        self.revision = revision
        self.device = device
        self.dtype = None
        self.chat_template = chat_template
        self._local = self.model not in KNOWN_MODELS
        self._tokenizer = None
        if self._local:
            self.model = str(self._validate_snapshot(Path(model).expanduser()))

    @staticmethod
    def _validate_snapshot(snapshot: Path) -> Path:
        if not snapshot.is_dir():
            raise ValueError(f"Search-R1 model must be {MODEL_ID} or a local snapshot directory")
        from huggingface_hub import snapshot_download
        from huggingface_hub.utils import LocalEntryNotFoundError

        snapshot = snapshot.resolve()
        required = f"Local Search-R1 model must resolve to the pinned cache snapshot for {MODEL_ID}@{MODEL_REVISION}"
        try:
            pinned = Path(snapshot_download(MODEL_ID, revision=MODEL_REVISION, local_files_only=True)).resolve()
        except LocalEntryNotFoundError as exc:
            raise ValueError(required) from exc
        if snapshot != pinned:
            raise ValueError(required)
        config_path = snapshot / "config.json"
        try:
            config = json.loads(config_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ValueError(f"Invalid Search-R1 snapshot configuration at {config_path}") from exc
        if not isinstance(config, dict) or config.get("model_type") != "qwen2":
            raise ValueError(f"Expected a Qwen2 Search-R1 snapshot at {snapshot}")
        return snapshot

    def load(self) -> None:
        """Load the selected checkpoint before serving requests, if desired."""
        if self._tokenizer is not None:
            return
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, StopStringCriteria

        available = {"cuda": torch.cuda.is_available(), "mps": torch.backends.mps.is_available(), "cpu": True}
        device = self.device
        if device == "auto":
            device = next(name for name, present in available.items() if present)
        if not available[device]:
            raise RuntimeError(f"Requested Search-R1 device {device!r} is unavailable")
        dtype = {"cpu": torch.float32, "mps": torch.float16, "cuda": torch.bfloat16}[device]
        source = {"local_files_only": True} if self._local else {"revision": self.revision}
        tokenizer = AutoTokenizer.from_pretrained(self.model, **source)
        if self.use_chat_template() and not tokenizer.chat_template:
            raise ValueError("The Search-R1 checkpoint tokenizer is missing its chat template")
        model = AutoModelForCausalLM.from_pretrained(self.model, **_dtype_kwargs(dtype), **source).to(device).eval()

        self._stop_strings = StopStringCriteria(tokenizer, list(STOP_STRINGS))
        self._model = model
        self.device, self.dtype = device, str(dtype).removeprefix("torch.")
        self._tokenizer = tokenizer

    def use_chat_template(self) -> bool:
        """Base checkpoints were trained on the raw prompt; Instruct ones on the chat template."""
        if self.chat_template != "auto":
            return self.chat_template == "on"
        name = Path(self.model).as_posix().lower()
        return "-it-" in name or "instruct" in name or name.endswith("-it")

    def prepare_prompt(self, prompt: str) -> str:
        self.load()
        if not self.use_chat_template():
            return prompt
        return self._tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True,
        )

    def generate(self, prompt: str, assistant_prefix: str, *, config: AgentConfig) -> GenerationResult:
        import torch
        from transformers import StoppingCriteria, StoppingCriteriaList

        self.load()
        started = time.monotonic()
        encoded = self._tokenizer(prompt + assistant_prefix, add_special_tokens=False, return_tensors="pt")
        encoded = encoded.to(self.device)
        prompt_length = encoded["input_ids"].shape[1]
        stop_strings = self._stop_strings

        class StopAfterAction(StoppingCriteria):
            def __call__(self, input_ids, scores, **kwargs):
                return stop_strings(input_ids[:, prompt_length:], scores, **kwargs)

        timeout = config.generation_timeout_s
        sample = config.temperature > 0
        options = {"temperature": config.temperature} if sample else {}
        if timeout is not None and self.device != "mps":   # max_time is unreliable on MPS
            options["max_time"] = timeout
        with torch.inference_mode():
            output = self._model.generate(
                **encoded, **options,
                max_new_tokens=config.max_new_tokens,
                stopping_criteria=StoppingCriteriaList([StopAfterAction()]),
                do_sample=sample,
                eos_token_id=list(QWEN_EOS_IDS),
                pad_token_id=self._tokenizer.eos_token_id,
            )
        generated = output[0, prompt_length:]
        text = self._tokenizer.decode(generated, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        elapsed = time.monotonic() - started
        match = STOP_RE.search(text)
        if match:
            return GenerationResult(text[:match.end()], "stop_string", match.group(), len(generated), elapsed * 1000)

        if len(generated) and generated[-1].item() in QWEN_EOS_IDS:
            stop_reason = "eos"
        elif timeout is not None and elapsed >= timeout:
            stop_reason = "timeout"
        else:
            stop_reason = "max_new_tokens"
        return GenerationResult(text, stop_reason, token_count=len(generated), latency_ms=elapsed * 1000)
