
import os
import json

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage

load_dotenv()

ALLOWED_AGENTS = {
    "image_agent",
    "clinical_agent",
    "laboratory_agent",
    "research_agent",
}

ALLOWED_STATUSES = {
    "CONSISTENT",
    "CONFLICTS_FOUND",
    "INSUFFICIENT_EVIDENCE",
}


def get_verification_model():
    api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        raise ValueError("GROQ_API_KEY is missing from .env")

    return ChatGroq(
        model="openai/gpt-oss-20b",
        temperature=0.2,
        max_tokens=2000,
        api_key=api_key,
    )


def extract_json(response_text):
    """Extract the first complete JSON object safely."""

    if isinstance(response_text, list):
        response_text = "\n".join(
            block.get("text", "")
            for block in response_text
            if isinstance(block, dict)
            and block.get("type") == "text"
        )

    if not isinstance(response_text, str):
        raise ValueError("Model returned an unsupported response format.")

    decoder = json.JSONDecoder()

    for index, character in enumerate(response_text):
        if character == "{":
            try:
                result, _ = decoder.raw_decode(response_text[index:])
                if isinstance(result, dict):
                    return result
            except json.JSONDecodeError:
                continue

    raise ValueError("No valid JSON object found.")


def validate_result(result):
    required_fields = {
        "status",
        "abstain",
        "conflicts",
        "missing_evidence",
        "retry_requests",
        "verification_summary",
    }

    if not isinstance(result, dict):
        raise ValueError("Verification result must be an object.")

    if not required_fields.issubset(result):
        raise ValueError("Verification result is missing required fields.")

    if result["status"] not in ALLOWED_STATUSES:
        raise ValueError("Invalid verification status.")

    if not isinstance(result["abstain"], bool):
        raise ValueError("Invalid abstain value.")

    for field in ("conflicts", "missing_evidence", "retry_requests"):
        if not isinstance(result[field], list):
            raise ValueError(f"{field} must be a list.")

    if not isinstance(result["verification_summary"], str):
        raise ValueError("Invalid verification summary.")

    # Validate and sanitize retry requests.
    valid_requests = []

    for request in result["retry_requests"]:
        if not isinstance(request, dict):
            continue

        agent = request.get("agent")
        reason = request.get("reason")

        if agent not in ALLOWED_AGENTS:
            continue

        if not isinstance(reason, str) or not reason.strip():
            continue

        valid_requests.append({
            "agent": agent,
            "reason": reason.strip(),
        })

    result["retry_requests"] = valid_requests

    # Insufficient evidence must never be presented as a
    # confirmed or reliable assessment.
    if result["status"] == "INSUFFICIENT_EVIDENCE":
        result["abstain"] = True

    return result


def safe_fallback(reason):
    """Return a safe result if verification cannot complete."""

    return {
        "status": "INSUFFICIENT_EVIDENCE",
        "abstain": True,
        "conflicts": [],
        "missing_evidence": [reason],
        "retry_requests": [],
        "verification_summary": (
            "Verification could not be completed reliably. "
            "The system abstains from producing a reliable conclusion. "
            "Human review is required."
        ),
    }


def verify_case(
    image_analysis,
    clinical_analysis,
    laboratory_analysis,
    research_summary,
):

    agent_results = {
        "image_analysis": image_analysis or "Not available",
        "clinical_analysis": clinical_analysis or "Not available",
        "laboratory_analysis": laboratory_analysis or "Not available",
        "research_summary": research_summary or "Not available",
    }

    system_prompt = """
You are the Verification Agent in an educational
Intelligent Medical Assistant.

Your responsibilities:

1. Compare image findings with clinical observations.
2. Compare laboratory findings with clinical observations.
3. Check research relevance.
4. Identify genuine contradictions.
5. Identify missing evidence.
6. Request targeted re-analysis when useful.
7. Abstain when evidence is insufficient.

IMPORTANT:

- CONSISTENT means the available evidence does not contradict itself.
  It does not automatically mean there is enough evidence.
- If missing evidence prevents a meaningful educational assessment,
  use INSUFFICIENT_EVIDENCE and set abstain to true.
- Do not classify a case as CONSISTENT merely because no
  contradictions were found.
- If an important finding cannot be assessed because of poor
  image quality, explicitly mention this limitation.
- Request a targeted retry when another agent can reasonably
  resolve an important uncertainty.
- Never invent patient information.
- Never change laboratory values.
- Research findings are not proof of an individual condition.
- Missing information is not automatically a contradiction.
- Never provide a confirmed diagnosis.
- Do not claim certainty when evidence is incomplete.
- Do not interpret unavailable findings as normal findings.

Allowed retry agents:
image_agent, clinical_agent, laboratory_agent, research_agent.

Return ONLY valid JSON:

{
    "status": "CONSISTENT",
    "abstain": false,
    "conflicts": [],
    "missing_evidence": [],
    "retry_requests": [],
    "verification_summary": "Explanation"
}

Allowed status values:
CONSISTENT
CONFLICTS_FOUND
INSUFFICIENT_EVIDENCE

If evidence is insufficient for a reliable conclusion,
set abstain to true.

Only request another analysis if it could meaningfully
resolve a specific uncertainty or contradiction.
"""

    user_prompt = f"""
Review the outputs from the specialized agents.

IMAGE ANALYSIS:
{agent_results["image_analysis"]}

CLINICAL ANALYSIS:
{agent_results["clinical_analysis"]}

LABORATORY ANALYSIS:
{agent_results["laboratory_analysis"]}

RESEARCH SUMMARY:
{agent_results["research_summary"]}

Evaluate consistency and evidence sufficiency.
Return valid JSON only.
"""

    try:
        model = get_verification_model()

        response = model.invoke([
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt),
        ])

        result = extract_json(response.content)

        return validate_result(result)

    except Exception as error:
        print(f"Verification error: {error}")

        return safe_fallback(
            f"Verification failed: {type(error).__name__}. "
            "The available evidence was not reliably verified."
        )


if __name__ == "__main__":

    print("Testing Verification Agent...\n")

    result = verify_case(
        image_analysis="Limited image quality. No obvious major opacities.",
        clinical_analysis="Patient reports cough, fever and fatigue.",
        laboratory_analysis="White blood cell count: 14,000 cells/uL (High).",
        research_summary="Studies discuss pneumonia detection using chest X-rays.",
    )

    print(json.dumps(result, indent=4))
