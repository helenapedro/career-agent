"""Questions and messages for the interview topics beyond jobs.

Same rules as ``language``: English and European Portuguese in the
formal "o seu" style, answered in the locked session language, English
as the fallback. Work-experience strings stay in ``language``. The
strings name no profession, so they fit anyone.
"""

from __future__ import annotations

from typing import Mapping

from ..state import InterviewTopic
from .language import DEFAULT_LANGUAGE, strings_language

#: One question per topic and missing fact.
TOPIC_QUESTIONS: Mapping[str, Mapping[InterviewTopic, Mapping[str, str]]] = {
    "en": {
        InterviewTopic.EDUCATION: {
            "title": "Which qualification or degree would you like to add?",
            "institution": (
                "Which school or institution was it at? "
                "If there was none, just say 'none'."
            ),
            "period": (
                "When did you study for it? (the years are enough) "
                "If you do not remember, just say so."
            ),
        },
        InterviewTopic.TRAINING: {
            "title": "Which course, training or certificate would you like to add?",
            "institution": (
                "Which organisation provided it? If there was none, just say 'none'."
            ),
            "period": (
                "When did you do it? (the year is enough) "
                "If you do not remember, just say so."
            ),
        },
        InterviewTopic.LANGUAGE: {
            "entry": (
                "Which languages do you speak, and how well do you speak each one?"
            ),
        },
        InterviewTopic.SKILL: {
            "entry": (
                "Which skills would you like to add? For example, tools you "
                "use or things you know how to do."
            ),
        },
    },
    "pt": {
        InterviewTopic.EDUCATION: {
            "title": "Que curso ou grau de ensino quer acrescentar?",
            "institution": (
                "Em que escola ou instituição foi? "
                "Se não houve nenhuma, diga apenas 'nenhuma'."
            ),
            "period": (
                "Quando fez esses estudos? (os anos chegam) "
                "Se não se lembrar, diga apenas isso."
            ),
        },
        InterviewTopic.TRAINING: {
            "title": "Que curso, formação ou certificado quer acrescentar?",
            "institution": (
                "Que entidade deu essa formação? "
                "Se não houve nenhuma, diga apenas 'nenhuma'."
            ),
            "period": (
                "Quando a fez? (o ano chega) Se não se lembrar, diga apenas isso."
            ),
        },
        InterviewTopic.LANGUAGE: {
            "entry": "Que línguas fala, e qual é o seu nível em cada uma?",
        },
        InterviewTopic.SKILL: {
            "entry": (
                "Que competências quer acrescentar? Por exemplo, ferramentas "
                "que usa ou coisas que sabe fazer."
            ),
        },
    },
}

_PROPOSALS: Mapping[str, Mapping[InterviewTopic, str]] = {
    "en": {
        InterviewTopic.EDUCATION: "Here is the education entry I put together. ",
        InterviewTopic.TRAINING: "Here is the training entry I put together. ",
        InterviewTopic.LANGUAGE: "Here are the languages I put together. ",
        InterviewTopic.SKILL: "Here are the skills I put together. ",
    },
    "pt": {
        InterviewTopic.EDUCATION: "Aqui está o registo de educação que reuni. ",
        InterviewTopic.TRAINING: "Aqui está o registo de formação que reuni. ",
        InterviewTopic.LANGUAGE: "Aqui estão as línguas que reuni. ",
        InterviewTopic.SKILL: "Aqui estão as competências que reuni. ",
    },
}

_SINGLE = (InterviewTopic.EDUCATION, InterviewTopic.TRAINING)

_REVIEW: Mapping[str, Mapping[bool, str]] = {
    "en": {
        True: "Please review it: it becomes part of your profile only if you confirm it.",
        False: (
            "Please review them: they become part of your profile only if "
            "you confirm them."
        ),
    },
    "pt": {
        True: "Reveja-o: só entra no seu perfil se o confirmar.",
        False: "Reveja-as: só entram no seu perfil se as confirmar.",
    },
}

#: Asked when everything is collected and the message changed nothing,
#: which is what happens right after the user rejects a proposal.
_CORRECTION: Mapping[str, str] = {
    "en": (
        "What should I change? Tell me the correct information and I will "
        "put it together again."
    ),
    "pt": (
        "O que devo corrigir? Diga-me a informação certa e volto a prepará-la."
    ),
}

_TOO_LONG: Mapping[str, str] = {
    "en": "That is too long to save. Could you say it in fewer words?",
    "pt": "Isso é demasiado longo para guardar. Pode dizê-lo em menos palavras?",
}


def topic_question(topic: InterviewTopic, field: str, language: str | None) -> str:
    """The question for a missing fact, in the session language."""
    return TOPIC_QUESTIONS[strings_language(language)][topic][field]


def topic_proposal_text(topic: InterviewTopic, language: str | None) -> str:
    """The text shown above a proposal, in the session language."""
    code = strings_language(language)
    return _PROPOSALS[code][topic] + _REVIEW[code][topic in _SINGLE]


def correction_text(language: str | None) -> str:
    return _CORRECTION.get(strings_language(language), _CORRECTION[DEFAULT_LANGUAGE])


def too_long_text(language: str | None) -> str:
    return _TOO_LONG.get(strings_language(language), _TOO_LONG[DEFAULT_LANGUAGE])
