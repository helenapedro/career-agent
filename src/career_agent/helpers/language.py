"""Interview language: detection, lock, and localized flow strings.

Everything in this module is about which language the interview speaks.
The language is locked at the first processed turn, from the language
the extraction call detected for that message, and never re-detected:
every question, proposal, and message the flow writes after that is in
the starting language, even if a later message switches language. A
missing or unusable detection falls back to English, and a detected
language without translations (anything besides English and Portuguese)
also answers in English.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Mapping

if TYPE_CHECKING:
    from ..state import InterviewState

#: Languages with translated flow strings. Anything else detected falls
#: back to English (see ``strings_language``). Portuguese is Portugal
#: Portuguese in the formal "o seu" style, matching the Career Coach
#: interface copy (career-coach-client ``src/i18n/pt.ts``): "o seu
#: cargo", "diga apenas presente", "Reveja". The November "tu" forms
#: were retired on 2026-12-28 so coach and interface speak alike.
SUPPORTED_LANGUAGES: tuple[str, ...] = ("en", "pt")

#: Fallback when detection is missing, unusable, or unsupported.
DEFAULT_LANGUAGE = "en"


def normalize_language(value: object) -> str | None:
    """Primary BCP-47 subtag from an untrusted language value, or None.

    Accepts lowercase two- or three-letter codes, with an optional
    region ("pt-BR" -> "pt"). Anything else (a language name such as
    "Portuguese", a blank, a non-string) is not a code and is rejected,
    so a bad detection can never pick the strings.
    """
    if not isinstance(value, str):
        return None
    code = value.strip().lower().replace("_", "-").split("-")[0]
    return code if code.isalpha() and 2 <= len(code) <= 3 else None


def strings_language(language: str | None) -> str:
    """The language to pick flow strings in: a supported one, else English."""
    return language if language in SUPPORTED_LANGUAGES else DEFAULT_LANGUAGE


#: Deterministic follow-up question per required fact, per language.
FOLLOW_UP_QUESTIONS: Mapping[str, Mapping[str, str]] = {
    "en": {
        "employer": "Which company or organisation was this experience at?",
        "job_title": "What was your job title there?",
        "start_date": "When did you start in that role? (month and year are enough)",
        "end_date": "When did that role end? If you are still in it, just say 'present'.",
        "responsibilities": "In a sentence or two, what were your main responsibilities?",
    },
    "pt": {
        "employer": "Em que empresa ou organização foi esta experiência?",
        "job_title": "Qual era o seu cargo nessa empresa?",
        "start_date": "Quando começou nesse cargo? (o mês e o ano chegam)",
        "end_date": "Quando terminou esse cargo? Se for o seu cargo atual, diga apenas 'presente'.",
        "responsibilities": "Numa frase ou duas, quais eram as suas principais responsabilidades?",
    },
}


def follow_up_question(field: str, language: str | None) -> str:
    """The follow-up question for a missing fact, in the session language."""
    questions = FOLLOW_UP_QUESTIONS.get(
        strings_language(language), FOLLOW_UP_QUESTIONS[DEFAULT_LANGUAGE]
    )
    return questions[field]


#: The flow's other user-facing strings, per language.
FLOW_TEXT: Mapping[str, Mapping[str, str]] = {
    "en": {
        "closed": "This interview is already closed. Start a new one to make changes.",
        "awaiting_confirmation": (
            "You already have a proposal waiting for review. "
            "Please confirm, edit, or reject it before adding more information."
        ),
        "extraction_failure": (
            "I had trouble processing that message. "
            "Nothing was saved. Could you say it again?"
        ),
        "proposal": (
            "Here is the work experience I put together. "
            "Please review it: it becomes part of your profile only if you confirm it."
        ),
    },
    "pt": {
        "closed": "Esta entrevista já está fechada. Comece uma nova para fazer alterações.",
        "awaiting_confirmation": (
            "Já tem uma proposta à espera de revisão. "
            "Confirme, edite ou rejeite-a antes de acrescentar mais informações."
        ),
        "extraction_failure": (
            "Tive dificuldade em processar essa mensagem. "
            "Não ficou nada gravado. Pode dizê-la outra vez?"
        ),
        "proposal": (
            "Aqui está a experiência profissional que reuni. "
            "Reveja-a: só entra no seu perfil se a confirmar."
        ),
    },
}


def flow_text(key: str, language: str | None) -> str:
    """A flow string (closed, awaiting, failure, proposal) in the session language."""
    texts = FLOW_TEXT.get(strings_language(language), FLOW_TEXT[DEFAULT_LANGUAGE])
    return texts[key]


def lock_language(state: InterviewState, extracted: Mapping[str, str]) -> None:
    """Lock the session language from the first processed turn.

    Later turns keep it even if the user switches language. A
    missing or unusable detection falls back to English. A state
    reconstructed with a language already set (the Java backend
    persists it) is never re-detected.
    """
    if state.language is None:
        state.language = (
            normalize_language(extracted.get("language")) or DEFAULT_LANGUAGE
        )


#: Re-ask when the stated end date is before the start date. The
#: invalid end date is not saved; the message names the start date
#: so the user can see the conflict and correct the end date.
_INVALID_END_DATE: Mapping[str, str] = {
    "en": (
        "That end date is before your start date ({start_date}), so I "
        "have not saved it. When did that role end? If you are still "
        "in it, just say 'present'."
    ),
    "pt": (
        "Essa data de fim é anterior à data de início ({start_date}), "
        "por isso não a guardei. Quando terminou esse cargo? Se for o "
        "seu cargo atual, diga apenas 'presente'."
    ),
}


def invalid_end_date_text(start_date: str, language: str | None) -> str:
    """The end-before-start re-ask, in the session language."""
    template = _INVALID_END_DATE.get(
        strings_language(language), _INVALID_END_DATE[DEFAULT_LANGUAGE]
    )
    return template.format(start_date=start_date)
