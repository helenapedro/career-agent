"""Tests for the Career Profile Agent response contract (models.py).

Covered contract rules:
- A valid response of each type (message, follow_up, proposal) is accepted.
- A proposal without its required data is rejected.
- An unknown response type is rejected.
- A proposal is never a confirmed fact: it must start as PENDING, and only
  a 'proposal' response may carry one.
"""

import pytest
from pydantic import ValidationError

from career_agent.models import (
    AgentResponse,
    ConfirmationStatus,
    ProfileChangeProposal,
    ProposalCategory,
    ProposalSource,
    ProposalSourceType,
    ResponseType,
)


def _valid_proposal(**overrides) -> ProfileChangeProposal:
    payload = {
        "category": ProposalCategory.WORK_EXPERIENCE,
        "field": "job_title",
        "value": "Software Engineer",
        "source": ProposalSource(type=ProposalSourceType.USER_MESSAGE),
    }
    payload.update(overrides)
    return ProfileChangeProposal(**payload)


# --- Valid responses: one of each type -------------------------------------


def test_valid_message_response_is_accepted():
    response = AgentResponse(type="message", text="Here is what I have so far.")
    assert response.type is ResponseType.MESSAGE
    assert response.proposal is None


def test_valid_follow_up_response_is_accepted():
    response = AgentResponse(type="follow_up", text="What dates did you work there?")
    assert response.type is ResponseType.FOLLOW_UP
    assert response.proposal is None


def test_valid_proposal_response_is_accepted():
    response = AgentResponse(
        type="proposal",
        text="I found a work experience to add to your profile.",
        proposal=_valid_proposal(),
    )
    assert response.type is ResponseType.PROPOSAL
    assert response.proposal is not None
    assert response.proposal.field == "job_title"
    assert response.proposal.value == "Software Engineer"
    # A proposal is not a confirmed fact.
    assert response.proposal.confirmation_status is ConfirmationStatus.PENDING


# --- Invalid: proposal without required data --------------------------------


@pytest.mark.parametrize("missing", ["value", "field", "category", "source"])
def test_proposal_missing_required_data_is_rejected(missing):
    payload = {
        "category": ProposalCategory.WORK_EXPERIENCE,
        "field": "job_title",
        "value": "Software Engineer",
        "source": ProposalSource(type=ProposalSourceType.USER_MESSAGE),
    }
    del payload[missing]
    with pytest.raises(ValidationError):
        ProfileChangeProposal(**payload)


def test_proposal_response_without_proposal_is_rejected():
    with pytest.raises(ValidationError):
        AgentResponse(type="proposal", text="I found something to add.")


# --- Invalid: unknown response type -----------------------------------------


def test_unknown_response_type_is_rejected():
    with pytest.raises(ValidationError):
        AgentResponse(type="summary", text="Here is a summary.")


# --- Core rule: a proposal is not a fact ------------------------------------


@pytest.mark.parametrize("status", ["ACCEPTED", "EDITED", "REJECTED"])
def test_proposal_cannot_be_created_as_confirmed(status):
    with pytest.raises(ValidationError):
        _valid_proposal(confirmation_status=status)


def test_message_response_must_not_carry_a_proposal():
    with pytest.raises(ValidationError):
        AgentResponse(type="message", text="Hello.", proposal=_valid_proposal())


# --- Test: agent response generates expected json schema --------------------
def test_agent_response_generates_expected_json_schema():
    schema = AgentResponse.model_json_schema()

    assert schema["type"] == "object"
    assert schema["additionalProperties"] is False

    assert set(schema["properties"]) == {
        "type",
        "text",
        "proposal",
    }

    assert set(schema["required"]) == {"type", "text"}

    response_type = schema["$defs"]["ResponseType"]
    assert response_type["enum"] == [
        "message",
        "follow_up",
        "proposal",
    ]

    proposal = schema["$defs"]["ProfileChangeProposal"]
    assert proposal["additionalProperties"] is False
    assert proposal["properties"]["confirmationStatus"]["default"] == "PENDING"

# --- Test: follow up response must not carry a proposal ---------------------
def test_follow_up_response_must_not_carry_a_proposal():
    with pytest.raises(ValidationError):
        AgentResponse(
            type="follow_up",
            text="What was your job title?",
            proposal=_valid_proposal(),
        )

# --- Test: unknown response field is rejected --------------------------------
def test_unknown_response_field_is_rejected():
    with pytest.raises(ValidationError):
        AgentResponse(
            type="message",
            text="Hello.",
            unexpected_field="value",
        )