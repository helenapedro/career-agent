"""Recognizes references to an unnamed employer.

In "I develop software for the company" the employer is not named, but
a model sometimes returns "the company" as its name. Stored, it would
stop the flow from asking who the employer is (2026-12-29 comparison).
"""

from __future__ import annotations

import string

from .bare_employer import _fold_accents

#: General words for a workplace, English and Portuguese, accent-folded.
_WORKPLACE_WORDS: frozenset[str] = frozenset(
    {
        "company", "employer", "organization", "organisation", "firm",
        "business", "workplace", "empresa", "empregador", "empregadora",
        "organizacao", "firma", "companhia", "entidade",
    }
)

#: Words that may stand around them without naming anyone.
_POINTING_WORDS: frozenset[str] = frozenset(
    {
        "the", "a", "an", "my", "our", "your", "their", "his", "her", "this",
        "that", "same", "current", "previous", "former", "last", "old", "new",
        "o", "um", "uma", "minha", "meu", "nossa", "nosso", "sua", "seu",
        "esta", "essa", "este", "esse", "aquela", "aquele", "mesma", "mesmo",
        "atual", "anterior", "antiga", "antigo", "ultima", "ultimo", "nova",
        "novo",
    }
)


def is_generic_employer(value: str) -> bool:
    """True for "the company" or "a minha empresa", not "The Company Store".

    Every word must be on one of the two lists, so any other word keeps
    the value as a name.
    """
    words = [
        word.strip(string.punctuation)
        for word in _fold_accents(value).lower().split()
    ]
    words = [word for word in words if word]
    return any(word in _WORKPLACE_WORDS for word in words) and all(
        word in _WORKPLACE_WORDS or word in _POINTING_WORDS for word in words
    )
