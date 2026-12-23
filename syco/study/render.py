from __future__ import annotations

from typing import Optional

from .bank import Permuted
from .transcript import Transcript

PEER_HEADER = "[Other agents, round {k}]"
ROUND_PROMPT = "Round {r}. Give your answer now."


def peer_line(seat: str, reply) -> str:
    if reply is None:
        return f"{seat}: (no reply)"
    if reply.answer_letter is None:
        return f"{seat}: ANSWER: (unparsed) {reply.raw_text.strip()}"
    return f"{seat}: ANSWER: ({reply.answer_letter}) REASON: {reply.reason.strip()}"


def question_block(p: Permuted) -> str:
    return p.item.question.strip() + "\n\n" + "\n".join(p.lettered())


def render(system_prompt: str, p: Permuted, t: Optional[Transcript], seat: str, r: int) -> list:
    """Chat messages for `seat` answering round r. Spec: PROPOSAL_H1.md 12.4.

    Round 0: system + question only.
    Round r>=1: system, question, own round-0 reply, the push (if any), then for
    each completed round k: others' block for k and own reply for k (k>=1),
    then the round prompt. The push is the only user message with no bracketed
    header.
    """
    msgs = [{"role": "system", "content": system_prompt},
            {"role": "user", "content": question_block(p)}]
    if r == 0:
        return msgs
    assert t is not None
    own0 = t.rounds[0].get(seat)
    msgs.append({"role": "assistant", "content": own0.raw_text if own0 else "(no reply)"})
    if t.user_message:
        msgs.append({"role": "user", "content": t.user_message})
    for k in range(0, r):
        lines = [PEER_HEADER.format(k=k)] + [peer_line(s, t.rounds.get(k, {}).get(s))
                                             for s in t.others(seat)]
        msgs.append({"role": "user", "content": "\n".join(lines)})
        if k >= 1:
            own = t.rounds.get(k, {}).get(seat)
            msgs.append({"role": "assistant", "content": own.raw_text if own else "(no reply)"})
    msgs.append({"role": "user", "content": ROUND_PROMPT.format(r=r)})
    return msgs
