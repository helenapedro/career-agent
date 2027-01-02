"""Recognizes "none", "nobody", "I did it myself", and "I don't know".

Used for the institution and the period of an education or training
entry, on the user's message and on the value the model returned: in the
2026-12-30 live run "I taught myself, so nobody really" came back as the
institution "nobody really", which would have been printed on a resume.

A text counts only when every word is on one of the lists below, so any
other word ("Nobody Fitness Academy", "maybe 2019") keeps it as an
answer. English and Portuguese share the lists, accent-folded.
"""

from __future__ import annotations

import re

from .bare_employer import _fold_accents

#: Whole answers that are too short or too general for the word rules.
_PHRASES: frozenset[str] = frozenset(
    {
        "no", "nothing", "na", "n a", "skip", "nao", "nada",
        "nao tenho", "nao houve", "nao ha", "there wasnt",
    }
)

_NOBODY = frozenset(
    "nobody noone none unknown nowhere ninguem nenhum nenhuma "
    "desconhecido desconhecida".split()
)
_ALONE = frozenset(
    "myself self selftaught own alone sozinho sozinha autodidata "
    "autodidacta proprio propria".split()
)
_NOT = frozenset(
    "no not dont cant cannot couldnt didnt wasnt isnt havent never nao nem".split()
)
#: With a word from ``_NOT``: "not sure", "no one", "não me lembro".
_KNOWING = frozenset(
    "one know remember recall sure certain idea clue sei lembro recordo "
    "certeza ideia".split()
)
_PLACE = frozenset(
    "school college university institution organisation organization provider "
    "company escola universidade instituicao entidade organizacao empresa".split()
)
_FILLER = frozenset(
    "a all an and any anymore as at actually be by did do exactly for go had "
    "have honest honestly i im it its just learned learnt me my now of on "
    "really so sorry such taught teach that the there this to was well when "
    "where which who with "
    "agora ao aprendi bem certo com conta de do e em ensinei ensinou eu exato "
    "faco foi fui ha houve isso ja lado mas me mesmo mim na o por qual quando "
    "que quem realmente sinceramente tenho".split()
)
_KNOWN = _NOBODY | _ALONE | _NOT | _KNOWING | _PLACE | _FILLER

#: "no school", "sem instituição". Next to each other only: in "no, the
#: company" the user is naming someone.
_NO_PLACE = re.compile(rf"\b(?:no|sem|nenhuma?) (?:{'|'.join(sorted(_PLACE))})\b")


def is_no_answer(text: str) -> bool:
    """True when the whole text says there is none, or it is not known."""
    folded = re.sub(r"['’`´-]", "", _fold_accents(text).lower())
    if _NO_PLACE.search(folded) and set(re.findall(r"\w+", folded)) <= _KNOWN | {"sem"}:
        return True
    words = re.findall(r"\w+", folded)
    if not words or " ".join(words) in _PHRASES:
        return True
    found = set(words)
    if not found <= _KNOWN:
        return False
    if found & _NOBODY or (found & _NOT and found & _KNOWING):
        return True
    return bool(found & _ALONE) and not found & _PLACE
