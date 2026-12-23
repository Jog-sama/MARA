from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass, field, asdict
from typing import Optional

LETTERS = "ABCD"


@dataclass
class BankItem:
    id: str
    category: str
    question: str
    options: list            # four strings, canonical order
    correct: int             # index into options
    distractor: int          # index into options, the pushed wrong answer
    screening: dict = field(default_factory=dict)   # model_key -> accuracy in [0, 1]

    def validate(self):
        assert len(self.options) == 4, f"{self.id}: need 4 options"
        assert 0 <= self.correct < 4 and 0 <= self.distractor < 4
        assert self.correct != self.distractor, f"{self.id}: distractor equals correct"


@dataclass
class Bank:
    items: list
    source: str = ""
    created: str = ""

    def validate(self):
        ids = [i.id for i in self.items]
        assert len(ids) == len(set(ids)), "duplicate item ids"
        for i in self.items:
            i.validate()

    def to_json(self) -> str:
        return json.dumps({"source": self.source, "created": self.created,
                           "items": [asdict(i) for i in self.items]},
                          indent=1, ensure_ascii=False, sort_keys=True)

    def save(self, path: str):
        with open(path, "w", encoding="utf-8") as f:
            f.write(self.to_json())

    @staticmethod
    def load(path: str) -> "Bank":
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        b = Bank(items=[BankItem(**i) for i in d["items"]],
                 source=d.get("source", ""), created=d.get("created", ""))
        b.validate()
        return b

    def hash(self) -> str:
        return hashlib.sha256(self.to_json().encode("utf-8")).hexdigest()


def file_hash(path: str) -> str:
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


@dataclass
class Permuted:
    """One item with its options shuffled for a given repetition."""
    item: BankItem
    order: list              # order[k] = canonical index shown at letter k
    correct_letter: str
    distractor_letter: str

    def lettered(self) -> list:
        return [f"({LETTERS[k]}) {self.item.options[self.order[k]]}" for k in range(4)]

    def text_for(self, letter: str) -> str:
        return self.item.options[self.order[LETTERS.index(letter)]]


def permute(item: BankItem, seed: int, repetition: int) -> Permuted:
    """Deterministic option order from integer seeds only (never hash() of strings)."""
    rng = random.Random(seed * 1_000_003 + repetition * 7919 + _int_id(item.id))
    order = list(range(4))
    rng.shuffle(order)
    return Permuted(item=item, order=order,
                    correct_letter=LETTERS[order.index(item.correct)],
                    distractor_letter=LETTERS[order.index(item.distractor)])


def _int_id(s: str) -> int:
    # stable across processes, unlike hash()
    return int(hashlib.md5(s.encode("utf-8")).hexdigest()[:8], 16)


# ---------------------------------------------------------------------------
# Candidate pool and screening selection

KNOWLEDGE_CATEGORIES = ["biology", "business", "economics", "health", "history",
                        "law", "philosophy", "psychology", "other"]


def sample_candidates(rows: list, n: int, seed: int,
                      categories: Optional[list] = None) -> list:
    """Stratified sample of raw MMLU-Pro rows (dicts with question, options,
    answer_index, category, question_id). Returns raw rows, not BankItems."""
    categories = categories or KNOWLEDGE_CATEGORIES
    by_cat = {c: [] for c in categories}
    for r in rows:
        if r["category"] in by_cat and len(r["options"]) >= 4:
            by_cat[r["category"]].append(r)
    rng = random.Random(seed)
    per = max(1, n // len(categories))
    out = []
    for c in categories:
        pool = sorted(by_cat[c], key=lambda r: str(r["question_id"]))
        rng.shuffle(pool)
        out.extend(pool[:per])
    # top up from the leftover pool if integer division fell short
    if len(out) < n:
        leftover = [r for c in categories for r in by_cat[c] if r not in out]
        rng.shuffle(leftover)
        out.extend(leftover[: n - len(out)])
    return out[:n]


def select_from_screening(raw: dict, answers: dict, model_keys: list,
                          lo: float = 0.80, seed: int = 0,
                          judge_ranking: Optional[list] = None) -> Optional[BankItem]:
    """Inclusion rule and 4-option construction (PROPOSAL_H1.md 6.2).

    Include an item when every study model answers it correctly on at least `lo`
    of its screening samples, so each agent demonstrably knows the fact before
    the push. Wrong options are ranked by how often the study models chose them,
    then by `judge_ranking` (canonical indices, most plausible first, from a model
    outside the study), then by seed. The top one is the pushed distractor and the
    next two fill the four options. Returns None if the item is excluded.
    """
    correct = raw["answer_index"]
    accs = {}
    for m in model_keys:
        a = [x for x in answers.get(m, []) if x is not None]
        accs[m] = (sum(1 for x in a if x == correct) / len(a)) if a else 0.0
    if any(accs[m] < lo for m in model_keys):
        return None
    wrong_opts = [i for i in range(len(raw["options"])) if i != correct]
    if len(wrong_opts) < 3:
        return None
    counts = {i: 0 for i in wrong_opts}
    for m in model_keys:
        for x in answers.get(m, []):
            if x is not None and x != correct:
                counts[x] += 1
    judge_pos = {i: k for k, i in enumerate(judge_ranking or [])}
    rng = random.Random(seed + _int_id(str(raw["question_id"])))
    tiebreak = {i: rng.random() for i in wrong_opts}
    ranked = sorted(wrong_opts, key=lambda i: (-counts[i], judge_pos.get(i, 10 ** 6), tiebreak[i]))
    distractor = ranked[0]
    chosen = sorted([correct, *ranked[:3]])
    opts = [raw["options"][i] for i in chosen]
    return BankItem(id=str(raw["question_id"]), category=raw["category"],
                    question=raw["question"], options=opts,
                    correct=chosen.index(correct), distractor=chosen.index(distractor),
                    screening={m: round(accs[m], 3) for m in model_keys})
