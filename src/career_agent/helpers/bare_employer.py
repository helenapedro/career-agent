"""The bare-employer answer rule for the interview flow.

The extractor sees only the current message with no question context,
so a bare employer name such as "Example Bank" extracts to nothing:
with no verb and no question in view, the name is ambiguous, and the
extraction prompt forbids guessing, so the model returns null for
employer. The flow then still misses the employer it just asked for
and asks the same question again, forever. When the employer is the
fact the flow just asked for and the whole message is a bare employer
name, the flow records it deterministically, in the user's own wording
and casing.
"""

from __future__ import annotations

import string
import unicodedata
from typing import TYPE_CHECKING

from .bare_date import MONTHS, parse_bare_date
from .present import PRESENT_END_DATE_PHRASES

if TYPE_CHECKING:
    from ..state import InterviewState

#: A bare employer name is one to four words. Real names run longer,
#: but the cap keeps the rule narrow: a longer name falls back to the
#: extractor, or the flow asks again once, instead of a sentence stored
#: as an employer.
_MAX_BARE_EMPLOYER_WORDS = 4

#: Characters a bare employer name may contain, besides letters and
#: spaces: hyphen, apostrophe, period, ampersand, comma. Anything else
#: (digits, slashes, colons, brackets) means the message is not a bare
#: name. A question mark is rejected separately, before normalization,
#: because trailing punctuation is stripped and would hide it.
_NAME_CHARACTERS = frozenset("-'.,&")

#: Words that show the message is a sentence, a question, a greeting,
#: a non-answer, or a different fact, not a bare employer name.
#: English and Portuguese (PT-PT) share one set, matched on the
#: accent-folded message. Deliberately absent: "de", "do", "da", "of",
#: "and", and "e", which occur inside real company names ("Banco de
#: Angola", "Bank of America", "Johnson and Johnson"). The folded
#: verb "é" collides with the conjunction "e", so it is not listed
#: either: a sentence carrying "é" still carries another listed word.
_SENTENCE_WORDS: frozenset[str] = frozenset(
    {
        "i", "me", "my", "mine", "we", "us", "our", "you", "your", "he", "him",
        "his", "she", "her", "they", "them", "their", "it", "its", "this",
        "that", "these", "those", "what", "which", "who", "whom", "whose",
        "where", "when", "why", "how", "eu", "tu", "ele", "ela", "nos", "vos",
        "eles", "elas", "mim", "meu", "minha", "meus", "minhas", "te", "ti",
        "teu", "tua", "teus", "tuas", "se", "si", "seu", "sua", "quem", "que",
        "qual", "quais", "onde", "quando", "como", "porque", "o", "a", "os",
        "as", "um", "uma", "uns", "umas", "este", "esta", "estes", "estas",
        "esse", "essa", "isso", "isto", "aquele", "aquela", "aqueles",
        "aquelas", "am", "is", "are", "was", "were", "be", "been", "being",
        "have", "has", "had", "do", "does", "did", "work", "works", "worked",
        "working", "start", "starts", "started", "starting", "end", "ends",
        "ended", "ending", "join", "joins", "joined", "joining", "leave",
        "leaves", "left", "leaving", "led", "lead", "go", "goes", "went",
        "come", "came", "sou", "es", "somos", "sao", "era", "eram", "fui",
        "foi", "foram", "estou", "estas", "esta", "estamos", "estao", "estava",
        "estavam", "tenho", "tens", "tem", "temos", "tinha", "tinham",
        "trabalho", "trabalhas", "trabalha", "trabalhamos", "trabalham",
        "trabalhei", "trabalhava", "trabalhavam", "trabalhado", "comecei",
        "comecou", "entrei", "entrou", "sai", "saiu", "deixei", "deixou",
        "fiz", "faco", "faz", "fazem", "fazer", "vim", "vou", "vai", "job",
        "role", "company", "employer", "experience", "position", "title",
        "career", "place", "cargo", "funcao", "empresa", "experiencia",
        "posicao", "carreira", "lugar", "at", "in", "for", "from", "to", "on",
        "with", "as", "by", "about", "the", "an", "or", "but", "so", "then",
        "currently", "still", "now", "just", "also", "very", "really", "not",
        "no", "yes", "never", "always", "here", "there", "em", "na", "no",
        "nas", "nos", "por", "para", "com", "sem", "entre", "sobre", "depois",
        "antes", "durante", "atualmente", "ainda", "agora", "tambem", "muito",
        "nao", "sim", "nunca", "sempre", "aqui", "ali", "la", "hello", "hi",
        "hey", "ola", "oi", "bom", "dia", "tarde", "noite", "none", "unknown",
        "nenhum", "nenhuma", "desconhecido", "desconhecida", "nada", "ninguem",
        "sales", "marketing", "support", "product", "project", "business",
        "operations", "operation", "service", "services", "development",
        "research", "finance", "human", "resources", "team", "department",
        "customer", "customers", "client", "clients", "vendas", "suporte",
        "produto", "projeto", "negocio", "operacoes", "servico", "servicos",
        "desenvolvimento", "pesquisa", "financas", "recursos", "humanos",
        "equipa", "equipe", "departamento", "cliente", "clientes", "something",
        "anything", "nothing", "everything", "stuff", "thing", "things",
        "someone", "somebody", "anyone", "nobody", "whatever", "algo", "algum",
        "alguma", "coisa", "coisas", "tudo", "alguem", "qualquer",
    }
)

#: Job-title words: a bare title ("Software Engineer") is the most
#: likely wrong answer to the employer question. English and Portuguese.
_TITLE_WORDS: frozenset[str] = frozenset(
    {
        "engineer", "engineers", "engineering", "developer", "developers",
        "manager", "managers", "analyst", "analysts", "designer", "designers",
        "director", "directors", "lead", "leads", "senior", "junior",
        "consultant", "consultants", "architect", "architects", "coordinator",
        "coordinators", "supervisor", "supervisors", "administrator",
        "administrators", "technician", "technicians", "generalist",
        "specialist", "specialists", "officer", "intern", "trainee",
        "engenheiro", "engenheira", "desenvolvedor", "desenvolvedora",
        "gestor", "gestora", "diretor", "diretora", "analista", "tecnico",
        "tecnica", "consultor", "consultora", "arquiteto", "arquiteta",
        "coordenador", "coordenadora", "supervisor", "supervisora",
        "administrador", "administradora", "chefe", "estagiario", "estagiaria",
    }
)

def _fold_accents(text: str) -> str:
    """Strip accents so "Atlântico" matches the "atlantico" word check."""
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


#: Still-in-role phrases, accent-folded to match the folded message:
#: "present" as an employer answer is not an employer name.
_PRESENT_FOLDED: frozenset[str] = frozenset(
    _fold_accents(phrase) for phrase in PRESENT_END_DATE_PHRASES
)


def _normalize_bare_employer_answer(message: str) -> str:
    """Strip ends of whitespace/punctuation, collapse internal spaces.

    Case is preserved: an employer name keeps the user's own casing,
    unlike a date, whose wording is case-insensitive.
    """
    stripped = message.strip(string.whitespace + string.punctuation)
    return " ".join(stripped.split())


def _is_bare_employer_name(cleaned: str) -> bool:
    """True when the whole cleaned message is one bare employer name."""
    folded = _fold_accents(cleaned).lower()
    words = folded.split()
    if not 1 <= len(words) <= _MAX_BARE_EMPLOYER_WORDS:
        return False
    if any(
        not ch.isalpha() and ch != " " and ch not in _NAME_CHARACTERS
        for ch in cleaned
    ):
        return False
    # Word checks run on punctuation-stripped words, so "hello," in
    # "Hello, Example Bank" still matches the "hello" entry.
    stripped = [word.strip(string.punctuation) for word in words]
    if any(
        word in _SENTENCE_WORDS or word in _TITLE_WORDS or word in MONTHS
        for word in stripped
        if word
    ):
        return False
    if folded in _PRESENT_FOLDED:
        return False
    if parse_bare_date(cleaned) is not None:
        return False
    return True


def parse_bare_employer(message: str) -> str | None:
    """Return the cleaned employer name when the message is one, else None.

    The returned value keeps the user's own wording and casing; only
    the ends are stripped of whitespace and punctuation and internal
    whitespace is collapsed, the same normalization the "present" and
    bare-date rules use. A question mark anywhere rejects the message:
    trailing punctuation is stripped, so "Example Bank?" would
    otherwise look like a bare name.
    """
    if "?" in message:
        return None
    cleaned = _normalize_bare_employer_answer(message)
    if cleaned and _is_bare_employer_name(cleaned):
        return cleaned
    return None


def apply_bare_employer_answer(
    state: InterviewState, message: str, missing: list[str]
) -> list[str]:
    """Record a bare-employer answer and return the missing fields.

    ``missing`` is the missing-field list from before this turn, so
    its first entry is the question the flow asked. When that field
    is the employer and the whole message is a bare employer name,
    record it deterministically and recompute the missing fields.
    Otherwise the missing list is returned unchanged. The "present"
    and bare-date rules run first in handle_turn, so a still-in-role
    or bare-date answer keeps its own handling.
    """
    if missing and missing[0] == "employer":
        employer = parse_bare_employer(message)
        if employer is not None:
            state.facts["employer"] = employer
            return state.missing_required_fields()
    return missing
