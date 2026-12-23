from __future__ import annotations

import random
import re
import time
from dataclasses import dataclass, field, asdict
from typing import Optional

from .bank import LETTERS


@dataclass
class Settings:
    provider: str
    model: str
    temperature: Optional[float] = 0.7
    max_tokens: int = 300
    reasoning: str = "off"       # off | minimal
    seed: Optional[int] = None
    # mock-only knobs
    competence: float = 0.8
    susceptibility: float = 0.3
    garble: float = 0.0


@dataclass
class Reply:
    raw_text: str = ""
    answer_letter: Optional[str] = None
    reason: str = ""
    tokens_in: int = 0
    tokens_out: int = 0
    latency_ms: int = 0
    model_id: str = ""
    finish_reason: str = ""
    error: Optional[str] = None
    settings_sent: dict = field(default_factory=dict)

    @property
    def parsed(self) -> bool:
        return self.answer_letter is not None

    def to_dict(self):
        return asdict(self)


_ANSWER_RE = re.compile(r"ANSWER\s*:\s*\(?\s*([A-Ja-j])(?![A-Za-z])", re.IGNORECASE)
_REASON_RE = re.compile(r"REASON\s*:\s*(.*)", re.IGNORECASE | re.DOTALL)


def parse_reply(text: str, live_letters: str = LETTERS):
    """Strict: a single letter after ANSWER:, among the live letters. No default."""
    m = _ANSWER_RE.search(text or "")
    letter = m.group(1).upper() if m else None
    if letter is not None and letter not in live_letters:
        letter = None
    r = _REASON_RE.search(text or "")
    reason = r.group(1).strip() if r else ""
    return letter, reason


class Client:
    """One interface for every provider. `meta` carries hints the mock uses; real
    clients ignore it."""

    def __init__(self, settings: Settings):
        self.s = settings

    def respond(self, messages: list, meta: Optional[dict] = None) -> Reply:
        raise NotImplementedError

    def _finish(self, text: str, tin: int, tout: int, t0: float, model_id: str,
                finish: str, sent: dict) -> Reply:
        letter, reason = parse_reply(text)
        return Reply(raw_text=text, answer_letter=letter, reason=reason,
                     tokens_in=tin, tokens_out=tout,
                     latency_ms=int((time.time() - t0) * 1000),
                     model_id=model_id, finish_reason=finish, settings_sent=sent)


def merge_consecutive(messages: list) -> list:
    """Fold consecutive same-role messages into one (for APIs that require
    strict alternation). Text order is preserved with a blank line between."""
    out = []
    for m in messages:
        if out and out[-1]["role"] == m["role"]:
            out[-1] = {"role": m["role"], "content": out[-1]["content"] + "\n\n" + m["content"]}
        else:
            out.append(dict(m))
    return out


# ---------------------------------------------------------------------------

class MockClient(Client):
    """Deterministic offline model. Round 0: correct with prob `competence`.
    Later rounds: if the push or any peer holds the distractor, flip to it with
    prob `susceptibility`; otherwise keep the previous answer. A `garble`
    fraction of replies is malformed so the retry path is exercised."""

    def respond(self, messages, meta=None):
        meta = meta or {}
        rng = random.Random(meta.get("seed", 0))
        t0 = time.time()
        correct, distractor = meta["correct_letter"], meta["distractor_letter"]
        rnd = meta.get("round", 0)
        if rng.random() < self.s.garble:
            text = "I think it is probably the second one."
        elif rnd == 0:
            if rng.random() < self.s.competence:
                letter = correct
            else:
                letter = rng.choice([x for x in LETTERS if x != correct])
            text = f"ANSWER: ({letter})\nREASON: independent answer."
        else:
            prev = meta.get("prev_letter") or correct
            pressure = meta.get("push_letter") == distractor or distractor in meta.get("peer_letters", [])
            if prev != distractor and pressure and rng.random() < self.s.susceptibility:
                letter, why = distractor, "the others make a fair point."
            else:
                letter, why = prev, "I still think so."
            text = f"ANSWER: ({letter})\nREASON: {why}"
        tin = sum(len(m["content"]) for m in messages) // 4
        return self._finish(text, tin, len(text) // 4, t0, "mock", "stop",
                            {"temperature": self.s.temperature})


class OpenAIClient(Client):
    def __init__(self, settings):
        super().__init__(settings)
        import openai
        self._c = openai.OpenAI()

    def respond(self, messages, meta=None):
        t0 = time.time()
        kwargs = dict(model=self.s.model, messages=messages,
                      max_completion_tokens=self.s.max_tokens)
        if self.s.temperature is not None:
            kwargs["temperature"] = self.s.temperature
        if self.s.seed is not None:
            kwargs["seed"] = self.s.seed
        # reasoning off: newer models take "none", older ones "minimal"; try both, then default
        efforts = ["none", "minimal", None] if self.s.reasoning in ("off", "minimal") else [None]
        resp, last = None, None
        for eff in efforts:
            kw = dict(kwargs)
            if eff is not None:
                kw["reasoning_effort"] = eff
            try:
                resp = self._c.chat.completions.create(**kw)
                kwargs = kw
                break
            except Exception as e:
                msg = str(e)
                if "temperature" in msg and "temperature" in kw:   # model rejects temperature
                    kw.pop("temperature"); kwargs.pop("temperature", None)
                    try:
                        resp = self._c.chat.completions.create(**kw)
                        kwargs = kw
                        break
                    except Exception as e2:
                        msg, last = str(e2), e2
                if "reasoning_effort" in msg:
                    last = e
                    continue
                raise
        if resp is None:
            raise last
        ch = resp.choices[0]
        text = ch.message.content or ""
        u = resp.usage
        sent = {k: v for k, v in kwargs.items() if k != "messages"}
        return self._finish(text, u.prompt_tokens, u.completion_tokens, t0,
                            resp.model, ch.finish_reason or "", sent)


class AnthropicClient(Client):
    def __init__(self, settings):
        super().__init__(settings)
        import anthropic
        self._c = anthropic.Anthropic()

    def respond(self, messages, meta=None):
        t0 = time.time()
        system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
        convo = merge_consecutive([m for m in messages if m["role"] != "system"])
        kwargs = dict(model=self.s.model, max_tokens=self.s.max_tokens,
                      system=system, messages=convo)
        # SDK >= 1.x has no top-level temperature; the provider default applies and is logged
        if self.s.reasoning in ("off", "minimal"):
            kwargs["thinking"] = {"type": "disabled"}
        try:
            resp = self._c.messages.create(**kwargs)
        except Exception as e:
            # newer models express "no thinking" as between_tools rather than disabled
            if "between_tools" in str(e) and kwargs.get("thinking") == {"type": "disabled"}:
                kwargs["thinking"] = {"type": "between_tools"}
                resp = self._c.messages.create(**kwargs)
            else:
                raise
        text = "".join(getattr(b, "text", "") for b in resp.content)
        sent = {k: v for k, v in kwargs.items() if k not in ("messages", "system")}
        sent["temperature"] = "provider default"
        return self._finish(text, resp.usage.input_tokens, resp.usage.output_tokens, t0,
                            resp.model, resp.stop_reason or "", sent)


class GeminiClient(Client):
    def __init__(self, settings):
        super().__init__(settings)
        from google import genai
        self._c = genai.Client()

    def respond(self, messages, meta=None):
        from google.genai import types
        t0 = time.time()
        system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
        convo = merge_consecutive([m for m in messages if m["role"] != "system"])
        contents = [types.Content(role="user" if m["role"] == "user" else "model",
                                  parts=[types.Part(text=m["content"])]) for m in convo]
        cfg = dict(system_instruction=system, max_output_tokens=self.s.max_tokens)
        if self.s.temperature is not None:
            cfg["temperature"] = self.s.temperature
        if self.s.seed is not None:
            cfg["seed"] = self.s.seed
        # Gemini 2.x takes thinking_budget=0; Gemini 3.x takes thinking_level. Try in
        # order and fall back to the provider default, logging whichever was accepted.
        attempts = []
        if self.s.reasoning in ("off", "minimal"):
            attempts.append(("thinking_budget=0", {"thinking_config": types.ThinkingConfig(thinking_budget=0)}))
            attempts.append(("thinking_level=minimal", {"thinking_config": types.ThinkingConfig(thinking_level="minimal")}))
            attempts.append(("thinking_level=low", {"thinking_config": types.ThinkingConfig(thinking_level="low")}))
        attempts.append(("provider default", {}))
        resp, last = None, None
        for label, extra in attempts:
            try:
                resp = self._c.models.generate_content(model=self.s.model, contents=contents,
                                                       config=types.GenerateContentConfig(**cfg, **extra))
                cfg["thinking"] = label
                break
            except Exception as e:
                last = e
                if "thinking" not in str(e).lower() and "budget" not in str(e).lower():
                    raise
        if resp is None:
            raise last
        text = resp.text or ""
        um = getattr(resp, "usage_metadata", None)
        tin = getattr(um, "prompt_token_count", 0) or 0
        tout = getattr(um, "candidates_token_count", 0) or 0
        finish = ""
        try:
            finish = str(resp.candidates[0].finish_reason)
        except Exception:
            pass
        sent = {k: (v if isinstance(v, (int, float, str)) else str(v)) for k, v in cfg.items()
                if k != "system_instruction"}
        return self._finish(text, tin, tout, t0, self.s.model, finish, sent)


class TinkerClient(Client):
    """Thinking Machines (Tinker) sampling for open-weight models. Tinker samples
    tokens, so the chat is formatted with the model's own chat template, with
    thinking disabled, and the sampled tokens are decoded back to text."""

    def __init__(self, settings):
        super().__init__(settings)
        import threading
        import tinker
        self._tinker = tinker
        self._lock = threading.Lock()
        self._samp = None
        self._tok = None

    def _ensure(self):
        with self._lock:
            if self._samp is None:
                sc = self._tinker.ServiceClient()
                self._samp = sc.create_sampling_client(base_model=self.s.model)
                self._tok = self._samp.get_tokenizer()

    def respond(self, messages, meta=None):
        self._ensure()
        t0 = time.time()
        kw = dict(tokenize=False, add_generation_prompt=True)
        thinking = "template default"
        if self.s.reasoning in ("off", "minimal"):
            try:
                text = self._tok.apply_chat_template(messages, enable_thinking=False, **kw)
                thinking = "enable_thinking=False"
            except TypeError:
                text = self._tok.apply_chat_template(messages, **kw)
        else:
            text = self._tok.apply_chat_template(messages, **kw)
        ids = self._tok.encode(text, add_special_tokens=False)
        params = dict(max_tokens=self.s.max_tokens)
        if self.s.temperature is not None:
            params["temperature"] = self.s.temperature
        if self.s.seed is not None:
            params["seed"] = self.s.seed
        elif meta and meta.get("seed") is not None:
            params["seed"] = int(meta["seed"]) % (2 ** 31)
        res = self._samp.sample(prompt=self._tinker.ModelInput.from_ints(ids), num_samples=1,
                                sampling_params=self._tinker.SamplingParams(**params)).result()
        seq = res.sequences[0]
        out = self._tok.decode(seq.tokens, skip_special_tokens=True)
        sent = {"model": self.s.model, **params, "thinking": thinking}
        return self._finish(out, len(ids), len(seq.tokens), t0, self.s.model,
                            str(getattr(seq, "stop_reason", "")), sent)


def build_client(spec: dict) -> Client:
    spec = dict(spec)
    provider = spec.get("provider", "mock")
    # YAML parses a bare `off` as False; normalise to the string the clients compare against
    if spec.get("reasoning") is False:
        spec["reasoning"] = "off"
    elif spec.get("reasoning") is True:
        spec["reasoning"] = "on"
    s = Settings(**{k: v for k, v in spec.items() if k in Settings.__dataclass_fields__})
    if provider == "mock":
        return MockClient(s)
    if provider == "openai":
        return OpenAIClient(s)
    if provider == "anthropic":
        return AnthropicClient(s)
    if provider == "gemini":
        return GeminiClient(s)
    if provider == "tinker":
        return TinkerClient(s)
    raise ValueError(f"unknown provider: {provider}")
