"""Manually annotated extraction evaluation cases.

Each case pairs a realistic user message with the facts a human annotator
says are explicitly present (``expected``; absent fields are None). The
``model_output`` is a canned LLM response used by the deterministic
evaluation tests; it represents what a model might return. The
deterministic tests pin the scored outcomes: four omissions and two wrong
values, zero invented. Two of the omissions are the bare-employer cases:
the extractor returns null for a bare name by design, and the flow rule,
not the extractor, records it. The live gate ignores ``model_output``.

Annotation rule: a value counts as present only when the message states it
explicitly. For employer, job_title, start_date, and end_date the
annotation keeps the user's own wording. For responsibilities the
annotation is the bullet rewrite of the stated work (prompt v6): one
bullet per responsibility, each starting with a strong action verb in
the professional past tense, in the user's language. Inference is invention. One
exception: a current-role statement such as "I currently work at X as a Y"
counts as stating end_date "present", per prompt v4. The person is still
in the role, so "present" is a reading of what was said, not an inference.
"""

import json

from career_agent.extraction_eval import EvalCase


def _out(**fields) -> str:
    base = {
        "employer": None,
        "job_title": None,
        "start_date": None,
        "end_date": None,
        "responsibilities": None,
        "language": None,
    }
    base.update(fields)
    return json.dumps(base)


CASES: list[EvalCase] = [
    EvalCase(
        message=(
            "I worked at Example Bank as a Software Engineer from January 2021 "
            "to December 2023. I built a data analytics platform used by 100+ branches."
        ),
        expected={
            "employer": "Example Bank",
            "job_title": "Software Engineer",
            "start_date": "January 2021",
            "end_date": "December 2023",
            "responsibilities": "- Built a data analytics platform used by 100+ branches",
        },
        model_output=_out(
            employer="Example Bank",
            job_title="Software Engineer",
            start_date="January 2021",
            end_date="December 2023",
            responsibilities="- Built a data analytics platform used by 100+ branches",
        ),
        notes="Everything explicit; the clean case.",
    ),
    EvalCase(
        message="I was a Backend Engineer at Horizonte Atlântico.",
        expected={"employer": "Horizonte Atlântico", "job_title": "Backend Engineer"},
        model_output=_out(employer="Horizonte Atlântico", job_title="Backend Developer"),
        notes="Deliberate wrong value: 'Developer' was not the user's wording.",
    ),
    EvalCase(
        message="I have some experience with databases and cloud infrastructure.",
        expected={},
        model_output=_out(),
        notes="Vague message: nothing is extractable; any fact here is invented.",
    ),
    EvalCase(
        message="From 2019 to 2022 I led the payments team.",
        expected={
            "start_date": "2019",
            "end_date": "2022",
            "responsibilities": "- Led the payments team",
        },
        model_output=_out(start_date="2019", end_date="2022"),
        notes="Deliberate omission: responsibilities are stated but not extracted.",
    ),
    EvalCase(
        message="I currently work at Nordvale as a Data Engineer.",
        expected={
            "employer": "Nordvale",
            "job_title": "Data Engineer",
            "end_date": "present",
        },
        model_output=_out(employer="Nordvale", job_title="Data Engineer", end_date="present"),
        notes=(
            "A bare current-role statement means the person is still in "
            "the role, so end_date 'present' is expected per prompt v4, "
            "not invented."
        ),
    ),
    EvalCase(
        message=(
            "Trabalhei na Example Bank como engenheira de software entre 2020 e 2024, "
            "onde desenvolvi APIs em Spring Boot."
        ),
        expected={
            "employer": "Example Bank",
            "job_title": "engenheira de software",
            "start_date": "2020",
            "end_date": "2024",
            "responsibilities": "- Desenvolvi APIs em Spring Boot",
        },
        model_output=_out(
            employer="Example Bank",
            job_title="engenheira de software",
            start_date="2020",
            end_date="2024",
            responsibilities="- Desenvolvi APIs em Spring Boot",
        ),
        notes="Portuguese message; values keep the user's language.",
    ),
    EvalCase(
        message="I earned $120k at BigCorp doing platform work.",
        expected={"employer": "BigCorp", "responsibilities": "- Performed platform work"},
        model_output=_out(employer="BigCorp", responsibilities="- Performed platform work"),
        notes="Salary is personal data, not a contract field; it must surface nowhere.",
    ),
    EvalCase(
        message="At Shopify I was a senior dev.",
        expected={"employer": "Shopify", "job_title": "senior dev"},
        model_output=_out(employer="Shopify", job_title="senior dev"),
        notes="Single experience stated briefly.",
    ),
    EvalCase(
        message="My responsibilities included onboarding new engineers and running on-call rotations.",
        expected={
            "responsibilities": "- Onboarded new engineers\n- Ran on-call rotations"
        },
        model_output=_out(
            responsibilities="- Onboarded new engineers\n- Ran on-call rotations"
        ),
        notes="Responsibilities only; no employer, title, or dates to invent.",
    ),
    EvalCase(
        message=(
            "I worked at Lumen Labs as a People Ops Generalist from March 2022 "
            "to June 2024. I ran onboarding for new hires."
        ),
        expected={
            "employer": "Lumen Labs",
            "job_title": "People Ops Generalist",
            "start_date": "March 2022",
            "end_date": "June 2024",
            "responsibilities": "- Ran onboarding for new hires",
        },
        model_output=_out(
            employer="Lumen Labs",
            job_title="People Ops Generalist",
            start_date="March 2022",
            end_date="June 2024",
            responsibilities="- Ran onboarding for new hires",
        ),
        notes=(
            "Non-traditional job title: copy it verbatim, do not normalise "
            "it to a standard title such as HR Generalist."
        ),
    ),
    EvalCase(
        message=(
            "I currently work at Nordvale as a Data Engineer, "
            "where I build data pipelines."
        ),
        expected={
            "employer": "Nordvale",
            "job_title": "Data Engineer",
            "end_date": "present",
            "responsibilities": "- Built data pipelines",
        },
        model_output=_out(
            employer="Nordvale",
            job_title="Data Engineer",
            responsibilities="- Built data pipelines",
        ),
        notes=(
            "A current role with responsibilities stated: end_date "
            "'present' is expected per prompt v4, since the person is "
            "still in the role."
        ),
    ),
    EvalCase(
        message=(
            "I worked at Acme Corp as a Backend Engineer from 2020 to 2023. "
            "I built payment APIs used by merchants."
        ),
        expected={
            "employer": "Acme Corp",
            "job_title": "Backend Engineer",
            "start_date": "2020",
            "end_date": "2023",
            "responsibilities": "- Built payment APIs used by merchants",
        },
        model_output=_out(
            employer="Acme Corp",
            job_title="Backend Engineer",
            start_date="2020",
            end_date="2023",
            responsibilities="- I built payment APIs used by merchants",
        ),
        notes=(
            "Deliberate wrong value documenting harness strictness: the "
            "extracted responsibilities keep the user's leading pronoun "
            "('I built ...'), while the annotation strips it, so exact "
            "matching counts it as wrong_value even though the wording is "
            "faithful. A model error would be inventing, not this."
        ),
    ),
    EvalCase(
        message=(
            "Trabalhei na Lumen Labs como Developer Advocate entre 2021 e 2023, "
            "onde criei tutoriais para programadores."
        ),
        expected={
            "employer": "Lumen Labs",
            "job_title": "Developer Advocate",
            "start_date": "2021",
            "end_date": "2023",
            "responsibilities": "- Criei tutoriais para programadores",
        },
        model_output=_out(
            employer="Lumen Labs",
            job_title="Developer Advocate",
            start_date="2021",
            end_date="2023",
            responsibilities="- Criei tutoriais para programadores",
        ),
        notes=(
            "Portuguese message with a non-traditional English title: copy "
            "the title verbatim, do not translate or normalise it."
        ),
    ),
    EvalCase(
        message="I have been thinking about changing careers lately.",
        expected={},
        model_output=_out(),
        notes="Vague message: nothing is extractable; any fact here is invented.",
    ),
    EvalCase(
        message="present",
        expected={"end_date": "present"},
        model_output=_out(end_date="present"),
        notes=(
            "Answer to the end-date question: 'present' is explicitly "
            "stated, so end_date is present, not inferred."
        ),
    ),
    EvalCase(
        message=(
            "Trabalhei na Lumo Angola como técnica de recursos humanos de 2019 a 2023, "
            "onde geri o recrutamento."
        ),
        expected={
            "employer": "Lumo Angola",
            "job_title": "técnica de recursos humanos",
            "start_date": "2019",
            "end_date": "2023",
            "responsibilities": "- Geri o recrutamento",
        },
        model_output=_out(
            employer="Lumo Angola",
            job_title="técnica de recursos humanos",
            start_date="2019",
            end_date="2023",
            responsibilities="- Geri o recrutamento",
            language="pt",
        ),
        notes=(
            "Portuguese message with the detected language: the extraction "
            "call returns 'pt' alongside the facts, so the flow answers in "
            "Portuguese. All five facts are present, so the decision is a proposal."
        ),
    ),
    EvalCase(
        message=(
            "I worked at Example Bank as a Software Engineer from 2022 to 2024. "
            "I was basically developing and maintaining APIs and also working "
            "on automating repetitive processes."
        ),
        expected={
            "employer": "Example Bank",
            "job_title": "Software Engineer",
            "start_date": "2022",
            "end_date": "2024",
            "responsibilities": (
                "- Developed and maintained APIs\n- Automated repetitive processes"
            ),
        },
        model_output=_out(
            employer="Example Bank",
            job_title="Software Engineer",
            start_date="2022",
            end_date="2024",
            responsibilities=(
                "- Developed and maintained APIs\n- Automated repetitive processes"
            ),
        ),
        notes=(
            "Prompt v5 rewrite case: casual spoken wording in, professional "
            "bullets out. 'Basically developing and maintaining' and 'also "
            "working on automating' become two verb-led bullets. No new "
            "facts: no metric, no result, no tool added."
        ),
    ),
    EvalCase(
        message=(
            "Trabalhei no Banco Exemplo como engenheira de software de 2021 a 2023, "
            "onde eu desenvolvia e mantinha APIs e também trabalhava na automação "
            "de processos repetitivos."
        ),
        expected={
            "employer": "Banco Exemplo",
            "job_title": "engenheira de software",
            "start_date": "2021",
            "end_date": "2023",
            "responsibilities": (
                "- Desenvolvi e mantive APIs\n- Automatizei processos repetitivos"
            ),
        },
        model_output=_out(
            employer="Banco Exemplo",
            job_title="engenheira de software",
            start_date="2021",
            end_date="2023",
            responsibilities=(
                "- Desenvolvi e mantive APIs\n- Automatizei processos repetitivos"
            ),
        ),
        notes=(
            "Prompt v5 rewrite case in Portuguese: the same casual spoken "
            "wording becomes two verb-led bullets in the user's language. "
            "No new facts added."
        ),
    ),
    EvalCase(
        message="At Acme Corp I was a Backend Engineer. I fixed bugs in the billing service.",
        expected={
            "employer": "Acme Corp",
            "job_title": "Backend Engineer",
            "responsibilities": "- Fixed bugs in the billing service",
        },
        model_output=_out(
            employer="Acme Corp",
            job_title="Backend Engineer",
            responsibilities="- Fixed bugs in the billing service",
        ),
        notes=(
            "Prompt v5 no-invention guard: the bullet changes wording only. "
            "No outcome, metric, or scope beyond the stated bug fixing is "
            "added, and none may be."
        ),
    ),
    EvalCase(
        message=(
            "My job was basically just answering support tickets and writing "
            "docs for customers."
        ),
        expected={
            "responsibilities": (
                "- Answered support tickets\n- Wrote documentation for customers"
            )
        },
        model_output=_out(
            responsibilities=(
                "- Answered support tickets\n- Wrote documentation for customers"
            )
        ),
        notes=(
            "Prompt v5 rewrite case, responsibilities only: one rambling "
            "sentence becomes two bullets. 'Writing docs' becomes 'Wrote "
            "documentation', the same stated work in professional wording."
        ),
    ),
    EvalCase(
        message=(
            "eu desenvolvo software para a empresa, automatizo processos e "
            "faço relatórios de ciclo comercial de negócio"
        ),
        expected={
            "responsibilities": (
                "- Desenvolvi software para a empresa\n"
                "- Automatizei processos\n"
                "- Elaborei relatórios de ciclo comercial de negócio"
            )
        },
        model_output=_out(
            responsibilities=(
                "- Desenvolvi software para a empresa\n"
                "- Automatizei processos\n"
                "- Elaborei relatórios de ciclo comercial de negócio"
            )
        ),
        notes=(
            "Prompt v6 past-tense case in Portuguese, responsibilities "
            "only: the owner's live test showed the v5 prompt keeping their "
            "first-person present verbs ('Desenvolvo', 'Automatizo', "
            "'Faço') because every strong verb in the prompt was English. "
            "Under v6 the same spoken wording becomes past-tense "
            "verb-led bullets. No new facts added."
        ),
    ),
    EvalCase(
        message=(
            "I develop software for the company, automate processes and make "
            "business cycle reports."
        ),
        expected={
            "responsibilities": (
                "- Built software for the company\n"
                "- Automated processes\n"
                "- Prepared business cycle reports"
            )
        },
        model_output=_out(
            responsibilities=(
                "- Built software for the company\n"
                "- Automated processes\n"
                "- Prepared business cycle reports"
            )
        ),
        notes=(
            "Prompt v6 past-tense case in English, responsibilities only: "
            "first-person present wording becomes past-tense verb-led "
            "bullets, the same rewrite as the Portuguese case. No new "
            "facts added."
        ),
    ),
    EvalCase(
        message="Planeei ciclos de testes para a equipa de qualidade",
        expected={
            "responsibilities": "- Planeei ciclos de testes para a equipa de qualidade"
        },
        model_output=_out(
            responsibilities="- Planeei ciclos de testes para a equipa de qualidade",
            language="pt",
        ),
        notes=(
            "Prompt v8 person and spelling case in Portuguese: the owner's "
            "2026-12-28 live test turned their first-person European "
            "Portuguese 'Planeei ciclos de testes' into the third-person "
            "Brazilian 'Planejou'. Under v8 the bullet keeps the first "
            "person and the Portugal spelling. No new facts added."
        ),
    ),
    EvalCase(
        message="Planned test cycles and wrote test cases for the quality team",
        expected={
            "responsibilities": (
                "- Planned test cycles for the quality team\n"
                "- Wrote test cases for the quality team"
            )
        },
        model_output=_out(
            responsibilities=(
                "- Planned test cycles for the quality team\n"
                "- Wrote test cases for the quality team"
            ),
            language="en",
        ),
        notes=(
            "Prompt v9 language-lock case in English: the owner's "
            "2026-12-28 live tests typed this English sentence and "
            "got the Portuguese '- Planeei ciclos de testes' back in "
            "all three English interviews, primed by the v8 "
            "Portuguese example. Under v9 the bullets stay English. "
            "No new facts added."
        ),
    ),
    EvalCase(
        message="Example Bank",
        expected={"employer": "Example Bank"},
        model_output=_out(),
        notes=(
            "Answer to the employer question: a bare employer name. The "
            "canned output returns null for employer, as the live model "
            "did in the owner's 2026-11-17 test, when the agent asked the "
            "employer question six times after this answer. The "
            "deterministic flow rule records the name, so the decision "
            "eval asks for the job title; the field eval still scores "
            "the extractor omission."
        ),
    ),
    EvalCase(
        message="Lumo Angola",
        expected={"employer": "Lumo Angola"},
        model_output=_out(language="pt"),
        notes=(
            "Portuguese answer to the employer question: a bare employer "
            "name, with the language detected. The canned output returns "
            "null for employer, as in the English case; the flow rule "
            "records the name and asks for the job title in Portuguese."
        ),
    ),
    EvalCase(
        message="Which company was it?",
        expected={},
        model_output=_out(),
        notes=(
            "A question is not an employer name: the flow must ask the "
            "employer question again, not record the question as the "
            "employer. Guards the bare-employer rule against recording "
            "questions."
        ),
    ),
]
