"""Multi-experience and profile-section extraction for Quick Build.

The resume extract endpoint returns the most recent work experience
only, by design. Quick Build needs every work experience in the pasted
text, in document order, so the user can review the whole batch before
confirming. This module owns that contract: the prompt, the typed
output model, and the parser. The provider call, retry policy, and
logging stay in ``llm_extractor``; the HTTP mapping stays in ``api``;
validation and persistence stay in the Java backend.

The model may return only the five fact fields per experience, each a
string or ``null``; the four profile sections (education, training,
languages, skills) as entry lines copied from the text; plus one
``language`` metadata field for the whole text (the BCP-47 primary
subtag, ``en`` or ``pt`` for the supported languages). Missing fields
are ``null`` and absent sections are empty lists, never invented. An
empty ``experiences`` list is a valid result: the text held no work
experience the model could state. Section entries are the candidate's
own lines, matching the Career Coach client shape (one entry per
line); this service never splits an entry into structured fields,
rates a skill, or adds a proficiency the text does not state.

Experience dates are canonicalized deterministically after parsing
(``normalize_experience_dates``), in the detected text language, to
the same "Month YYYY" form the guided interview stores ("June
2023", "Junho de 2023"): the owner's 2026-12-28 live test imported
"06/2023" verbatim beside interview-normalized dates. The review
batch therefore shows exactly what confirmation will save. A bare
year stays a bare year; no month is ever invented, and the Java
confirmation policy keeps rejecting it.
"""

from __future__ import annotations

import json
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .helpers.bare_date import canonical_date, is_present_value
from .interview import ExtractionError

#: Prompt version for the multi-experience extraction. v1 was the first
#: Quick Build prompt: every experience, document order, no invention.
#: v2 adds the four profile sections as entry lines.
#: v3 also takes skills the person states in a sentence, and keeps
#: personal qualities, opinions, and goals out of the skills.
EXPERIENCES_EXTRACTION_PROMPT_VERSION = "3"

#: Hard cap on experiences per extraction. A pasted resume with more
#: roles than this is outside the Quick Build contract; the Java
#: backend enforces the same cap on everything returned.
MAX_EXPERIENCES = 20

#: Hard cap on entries per profile section. The Java backend enforces
#: the same cap, and each entry must fit the confirmed-item column.
MAX_SECTION_ENTRIES = 50

#: The four profile sections, in client preview order.
SECTION_KINDS = ("education", "training", "languages", "skills")

EXPERIENCES_EXTRACTION_SYSTEM_PROMPT = """\
You extract work experiences from a pasted resume or career text.

Return ONLY a JSON object with exactly these keys: experiences, sections, language.
Each item of experiences is an object with exactly these keys: employer, job_title, start_date, end_date, responsibilities.
sections is an object with exactly these keys: education, training, languages, skills. Each is a list of entry lines (strings).

Rules:
- Return EVERY work experience stated in the text, in the order the text lists them. Do not return only the most recent one, and do not reorder them.
- Copy a value only when it is explicitly stated in the text; keep the wording used in the text, in the language of the text. The text may be in English or Portuguese.
- Use null for anything not stated. Never invent, infer, or guess missing information: no made-up employers, job titles, dates, or responsibilities. A missing field stays null so the user can fill it in during review.
- If an experience has no end date listed and the text presents it as the current role, end_date is "present". A listed end date of "Present", "Current", "Presente", or "Atual" also means end_date is "present". If the text simply does not state an end date and does not present the role as current, end_date is null.
- Do not infer a job title from an action or a description. If no title is named for an experience, return null for job_title.
- For responsibilities, keep the stated duties for that experience only, one per line, in the wording of the text. Do not move responsibilities between experiences, and do not add any that are not stated.
- Also extract the profile sections the text states, as entry lines in the wording and language of the text. Headings may be in English or Portuguese: Education / Educação / Formação Acadêmica, Professional Training / Formação Profissional / Certifications / Certificações, Languages / Línguas / Idiomas, Skills / Competências / Habilidades.
- education: one entry per degree or course of study, keeping the degree, institution, and dates together in the entry exactly as the text states them. Do not split one entry into separate fields and do not invent a degree level, institution, or date.
- training: one entry per course, certification, or professional training, as stated.
- languages: one entry per language, keeping any stated proficiency with it (for example "English (fluent)"). Never add a proficiency the text does not state.
- skills: one entry per skill the text lists or the person directly says they have. When the text lists skills separated by commas or bullets, return each listed skill as its own entry, in order. Do not add skills implied by a job description, and do not rate or rephrase a skill into a different technology.
- A skills heading is not required. When a sentence says the person has experience in, knowledge of, or the ability to use several things ("experience in A, B, and C", "experiência em A, B e C"), return A, B, and C as separate entries in the wording of the text, without the words around them.
- These are never skills: personal qualities and values (such as honesty or loyalty), opinions and beliefs, what the person wants, seeks, or hopes to do or learn, the area they want to work in, and the name of their profession.
- A section the text does not state is an empty list. Never invent entries, and never move responsibilities or project details into a section. Ignore projects. A summary or profile paragraph is not a work experience: take only stated skills, education, training, and languages from it.
- If the text states no work experience at all, return an empty experiences list. A profession or a number of years of experience alone is not a work experience.
- In the 'language' field, return the BCP-47 primary language subtag of the text (for example 'pt' for Portuguese, 'en' for English). Use a lowercase two-letter code; use null only if the language cannot be determined.
- Do not add explanations, markdown, or extra keys.
"""


class ExtractedExperience(BaseModel):
    """One extracted work experience: the five fact fields, null when unstated."""

    model_config = ConfigDict(extra="forbid")

    employer: Optional[str] = None
    job_title: Optional[str] = None
    start_date: Optional[str] = None
    end_date: Optional[str] = None
    responsibilities: Optional[str] = None

    def as_fact_map(self) -> dict[str, str]:
        """Only the facts actually present (non-null, non-blank), stripped."""
        return {
            name: value.strip()
            for name, value in self.model_dump().items()
            if value and value.strip()
        }


class ExtractedSections(BaseModel):
    """The four profile sections as entry lines, empty when unstated.

    Entries are cleaned the same way fact values are: stripped, blank
    entries dropped. Duplicates are kept as stated; Java dedups at
    confirmation against the confirmed profile.
    """

    model_config = ConfigDict(extra="forbid")

    education: list[str] = Field(
        default_factory=list, max_length=MAX_SECTION_ENTRIES
    )
    training: list[str] = Field(
        default_factory=list, max_length=MAX_SECTION_ENTRIES
    )
    languages: list[str] = Field(
        default_factory=list, max_length=MAX_SECTION_ENTRIES
    )
    skills: list[str] = Field(
        default_factory=list, max_length=MAX_SECTION_ENTRIES
    )

    def as_entry_map(self) -> dict[str, list[str]]:
        """Entry lines per section kind, stripped, blanks dropped."""
        return {
            kind: [entry.strip() for entry in getattr(self, kind) if entry.strip()]
            for kind in SECTION_KINDS
        }


class ExtractedExperiences(BaseModel):
    """The typed multi-experience contract.

    ``language`` is metadata about the text, not a fact; it never
    enters a fact map. ``experiences`` is capped so a runaway model
    answer fails validation instead of flooding the review batch.
    """

    model_config = ConfigDict(extra="forbid")

    experiences: list[ExtractedExperience] = Field(
        default_factory=list, max_length=MAX_EXPERIENCES
    )
    sections: ExtractedSections = Field(default_factory=ExtractedSections)
    language: Optional[str] = None


def experiences_json_schema() -> dict:
    """Strict structured-output schema for the multi-experience contract."""
    schema = ExtractedExperiences.model_json_schema()
    # Strict structured outputs require every property listed as
    # required, at every level, and no additional properties.
    _require_all_properties(schema)
    return schema


def _require_all_properties(node: object) -> None:
    if isinstance(node, dict):
        properties = node.get("properties")
        if isinstance(properties, dict):
            node["required"] = list(properties.keys())
            node["additionalProperties"] = False
        for value in node.values():
            _require_all_properties(value)
    elif isinstance(node, list):
        for item in node:
            _require_all_properties(item)


def parse_experiences(raw: str) -> ExtractedExperiences:
    """Parse and validate raw model output; never leak values in errors."""
    text = raw.strip()
    if text.startswith("```"):  # tolerate code fences despite instructions
        lines = text.splitlines()[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        # Position info only; never the raw output (it may hold user data).
        raise ExtractionError(
            f"invalid_json: LLM output is not valid JSON ({exc.msg})"
        ) from exc
    if not isinstance(payload, dict):
        raise ExtractionError("invalid_output: LLM output must be a JSON object")
    try:
        return ExtractedExperiences.model_validate(payload)
    except ValidationError as exc:
        # Field names and error kinds only; Pydantic errors embed the
        # submitted values, which must never reach logs or callers.
        kinds = sorted({error["type"] for error in exc.errors()})
        fields = sorted(
            {str(error["loc"][0]) for error in exc.errors() if error["loc"]}
        )
        raise ExtractionError(
            "schema_violation: LLM output violates the experiences contract "
            f"(fields={fields}, errors={kinds})"
        ) from exc


def normalize_experience_dates(
    experiences: list[dict[str, str]], language: str | None
) -> list[dict[str, str]]:
    """Canonicalize imported start/end dates in the text language.

    Numeric, abbreviated, and month-name styles all become the
    guided interview's stored form ("June 2023" / "Junho de 2023");
    present variants ("Current", "Atual", ...) become the "present"
    sentinel on end_date. Unparseable values, including bare years,
    stay exactly as extracted: normalization never invents a month,
    and Java confirmation keeps its existing rejection policy.
    """
    normalized = []
    for experience in experiences:
        item = dict(experience)
        for field in ("start_date", "end_date"):
            value = item.get(field)
            if not value:
                continue
            if field == "end_date" and is_present_value(value):
                item[field] = "present"
                continue
            canonical = canonical_date(value, language)
            if canonical is not None:
                item[field] = canonical
        normalized.append(item)
    return normalized
