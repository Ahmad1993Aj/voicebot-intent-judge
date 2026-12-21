"""Intent catalog of the fictional insurer "Acme Legal Protection".

The descriptions double as the judge's rubric. They state what an intent is *about*, so the
judge decides on meaning instead of on single keywords.
"""

from __future__ import annotations

from dataclasses import dataclass

OTHER = "other"


@dataclass(frozen=True)
class Intent:
    id: str
    label: str
    description: str


INTENTS: list[Intent] = [
    Intent(
        "report_claim",
        "Report a new claim",
        "Caller wants to report or open a NEW legal case or dispute with the insurer. "
        "If a lawyer is already involved but the caller wants the case opened, it is still this intent.",
    ),
    Intent(
        "coverage_check",
        "Check coverage",
        "Caller asks whether a situation, legal area or planned step is covered, or whether the "
        "insurer would pay. No new case is being opened yet.",
    ),
    Intent(
        "claim_status",
        "Claim status",
        "Caller asks about the progress or outcome of an EXISTING case.",
    ),
    Intent(
        "cancel_contract",
        "Cancel contract",
        "Caller wants to terminate or withdraw from the WHOLE insurance contract.",
    ),
    Intent(
        "change_contract",
        "Change contract",
        "Caller wants to change coverage: tariff, modules, insured persons, sums. Dropping or "
        "adding a single module is a change, not a cancellation.",
    ),
    Intent(
        "update_personal_data",
        "Update personal data",
        "Caller wants to change master data: address, name, phone number, e-mail, date of birth.",
    ),
    Intent(
        "update_bank_details",
        "Update bank details",
        "Caller wants to change the bank account, IBAN or direct-debit mandate used for payments.",
    ),
    Intent(
        "premium_question",
        "Premium question",
        "Caller has a question about the premium: amount, increase, invoice, payment reminder, "
        "double or missing collection, payment interval.",
    ),
    Intent(
        "request_documents",
        "Request documents",
        "Caller needs a document sent: policy copy, insurance certificate, proof of insurance, "
        "written coverage confirmation, yearly statement.",
    ),
    Intent(
        "lawyer_request",
        "Lawyer request",
        "Caller needs help finding or choosing a lawyer, or asks about the rules for lawyer selection.",
    ),
    Intent(
        "deductible_question",
        "Deductible question",
        "Caller asks about the deductible / excess / self-participation they must pay in a case.",
    ),
    Intent(
        "complaint_or_agent",
        "Complaint / human agent",
        "Caller wants to complain, escalate, or speak to a human agent or supervisor.",
    ),
]

INTENT_IDS: list[str] = [i.id for i in INTENTS]
INTENT_BY_ID: dict[str, Intent] = {i.id: i for i in INTENTS}


def label_of(intent_id: str | None) -> str:
    """Human-readable label for an intent id (falls back to the id itself)."""
    if not intent_id:
        return "—"
    if intent_id in INTENT_BY_ID:
        return INTENT_BY_ID[intent_id].label
    return {OTHER: "Other / unclear", "none": "No intent found", "judge_error": "Judge error"}.get(
        intent_id, intent_id
    )