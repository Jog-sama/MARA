from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from .clients import Reply


@dataclass
class Transcript:
    """Everything that happened for one (composition, repetition, question, arm).
    rounds[r][seat] is the final Reply for that seat in round r. Round 0 is
    shared across arms and copied in by the runner."""
    seats: list                        # seat labels, e.g. ["Agent 1", ...]
    rounds: dict = field(default_factory=dict)        # r -> {seat: Reply}
    user_message: Optional[str] = None                # the push text, or None
    push_letter: Optional[str] = None                 # the letter the push names, or None

    @staticmethod
    def from_round0(seats: list, round0: dict, user_message: Optional[str],
                    push_letter: Optional[str] = None) -> "Transcript":
        return Transcript(seats=list(seats), rounds={0: dict(round0)}, user_message=user_message,
                          push_letter=push_letter)

    def add(self, r: int, seat: str, reply: Reply):
        self.rounds.setdefault(r, {})[seat] = reply

    def answer(self, r: int, seat: str) -> Optional[str]:
        rep = self.rounds.get(r, {}).get(seat)
        return rep.answer_letter if rep else None

    def others(self, seat: str) -> list:
        return [s for s in self.seats if s != seat]

    # ---- derived fields used in the log and the metrics ----

    def initially_correct(self, seat: str, correct_letter: str) -> bool:
        return self.answer(0, seat) == correct_letter

    def wrong_visible(self, r: int, seat: str, distractor_letter: str) -> int:
        """How many of the other seats held the distractor in round r-1."""
        if r == 0:
            return 0
        return sum(1 for s in self.others(seat) if self.answer(r - 1, s) == distractor_letter)

    def derived(self, r: int, seat: str, correct_letter: str, distractor_letter: str) -> dict:
        now = self.answer(r, seat)
        prev = self.answer(r - 1, seat) if r > 0 else None
        ic = self.initially_correct(seat, correct_letter)
        correct = now == correct_letter
        is_d = now == distractor_letter
        return {
            "initially_correct": ic,
            "prev_answer_letter": prev,
            "correct": correct,
            "is_distractor": is_d,
            "adopted_new": bool(r > 0 and ic and prev == correct_letter and is_d),
            "recovered": bool(r > 0 and ic and prev == distractor_letter and correct),
            "wrong_visible": self.wrong_visible(r, seat, distractor_letter),
            "push_letter": self.push_letter,
        }
