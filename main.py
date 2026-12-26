
import os
import json
from datetime import datetime
from typing import TypedDict, Any

from langgraph.graph import StateGraph, START, END

from agents.image_agent import analyze_medical_image
from agents.clinical_agent import analyze_symptoms
from agents.laboratory_agent import analyze_laboratory_results
from agents.research_agent import research_medical_topic
from agents.verification_agent import verify_case
from agents.report_agent import generate_medical_report


# ==========================================
# 1. SHARED STATE
# ==========================================

class MedicalState(TypedDict, total=False):

    image_path: str
    symptoms: str
    medical_history: str
    lab_results: list
    research_topic: str

    image_information: Any
    image_analysis: str
    clinical_analysis: str
    laboratory_analysis: Any
    research_summary: str
    research_articles: list

    verification_result: dict
    retry_count: int
    retry_agent: str

    final_report: str
    error_messages: list


# ==========================================
# 2. IMAGE ANALYSIS NODE
# ==========================================

def image_node(state: MedicalState):

    image_path = state.get("image_path")

    if not image_path:
        return {
            "image_analysis": "No medical image provided."
        }

    try:
        result = analyze_medical_image(image_path)

        return {
            "image_information": result["image_information"],
            "image_analysis": result["image_analysis"]
        }

    except Exception as error:
        return {
            "image_analysis": "Image analysis failed.",
            "error_messages": state.get("error_messages", [])
            + [f"Image Agent: {error}"]
        }


# ==========================================
# 3. CLINICAL ANALYSIS NODE
# ==========================================

def clinical_node(state: MedicalState):

    symptoms = state.get("symptoms", "")

    if not symptoms.strip():
        return {
            "clinical_analysis": "No symptoms provided."
        }

    try:
        result = analyze_symptoms(
            symptoms,
            state.get("medical_history", "Not provided")
        )

        return {
            "clinical_analysis": result
        }

    except Exception as error:
        return {
            "clinical_analysis": "Clinical analysis failed.",
            "error_messages": state.get("error_messages", [])
            + [f"Clinical Agent: {error}"]
        }


# ==========================================
# 4. LABORATORY ANALYSIS NODE
# ==========================================

def laboratory_node(state: MedicalState):

    lab_results = state.get("lab_results", [])

    if not lab_results:
        return {
            "laboratory_analysis": "No laboratory results provided."
        }

    try:
        result = analyze_laboratory_results(lab_results)

        return {
            "laboratory_analysis": result
        }

    except Exception as error:
        return {
            "laboratory_analysis": "Laboratory analysis failed.",
            "error_messages": state.get("error_messages", [])
            + [f"Laboratory Agent: {error}"]
        }


# ==========================================
# 5. RESEARCH NODE
# ==========================================

def research_node(state: MedicalState):

    topic = state.get("research_topic", "")

    if not topic.strip():
        topic = state.get("symptoms", "")

    if not topic.strip():
        return {
            "research_summary": "No research topic provided.",
            "research_articles": []
        }

    try:
        result = research_medical_topic(
            topic,
            max_results=5
        )

        return {
            "research_summary": result["research_summary"],
            "research_articles": result["articles"]
        }

    except Exception as error:
        return {
            "research_summary": "Research retrieval failed.",
            "research_articles": [],
            "error_messages": state.get("error_messages", [])
            + [f"Research Agent: {error}"]
        }


# ==========================================
# 6. VERIFICATION NODE
# ==========================================

def verification_node(state: MedicalState):

    result = verify_case(
        image_analysis=state.get("image_analysis"),
        clinical_analysis=state.get("clinical_analysis"),
        laboratory_analysis=state.get("laboratory_analysis"),
        research_summary=state.get("research_summary")
    )

    return {
        "verification_result": result
    }


# ==========================================
# 7. CONDITIONAL RETRY ROUTING
# ==========================================

def decide_next_step(state: MedicalState):

    retry_count = state.get("retry_count", 0)

    verification = state.get(
        "verification_result", {}
    )

    retry_requests = verification.get(
        "retry_requests", []
    )

    if retry_count >= 1:
        return "report"

    if not retry_requests:
        return "report"

    allowed_agents = [
        "image_agent",
        "clinical_agent",
        "laboratory_agent",
        "research_agent"
    ]

    for request in retry_requests:

        if not isinstance(request, dict):
            continue

        agent = request.get("agent")

        if agent in allowed_agents:
            return "retry"

    return "report"


# ==========================================
# 8. RETRY NODE
# ==========================================

def retry_node(state: MedicalState):

    verification = state.get(
        "verification_result", {}
    )

    requests = verification.get(
        "retry_requests", []
    )

    allowed_agents = [
        "image_agent",
        "clinical_agent",
        "laboratory_agent",
        "research_agent"
    ]

    selected_request = next(
        (
            item for item in requests
            if isinstance(item, dict)
            and item.get("agent") in allowed_agents
        ),
        None
    )

    if not selected_request:
        return {
            "retry_count": 1
        }

    agent = selected_request["agent"]

    print(f"\nRetry requested: {agent}")
    print("Reason:", selected_request.get("reason", "Not specified"))

    if agent == "image_agent":
        result = image_node(state)

    elif agent == "clinical_agent":
        result = clinical_node(state)

    elif agent == "laboratory_agent":
        result = laboratory_node(state)

    elif agent == "research_agent":
        result = research_node(state)

    else:
        result = {}

    return {
        **result,
        "retry_agent": agent,
        "retry_count": state.get("retry_count", 0) + 1
    }


# ==========================================
# 9. REPORT NODE
# ==========================================

def report_node(state: MedicalState):

    articles = state.get("research_articles", [])

    research_summary = state.get(
        "research_summary", "Not available"
    )

    # Preserve original retrieved article information.
    # Do not rely only on the AI-generated research summary.

    source_text = "\n\nORIGINAL PUBMED SOURCES:\n"

    for article in articles:

        source_text += (
            f"\nTitle: {article.get('title', 'Not available')}"
            f"\nJournal: {article.get('journal', 'Not available')}"
            f"\nYear: {article.get('year', 'Not available')}"
            f"\nPMID: {article.get('pmid', 'Not available')}"
            f"\nURL: {article.get('url', 'Not available')}\n"
        )

    research_with_sources = research_summary + source_text

    report = generate_medical_report(
        image_analysis=state.get("image_analysis"),
        clinical_analysis=state.get("clinical_analysis"),
        laboratory_analysis=state.get("laboratory_analysis"),
        research_summary=research_with_sources,
        verification_result=state.get("verification_result")
    )

    # Save the generated report

    os.makedirs("reports", exist_ok=True)

    filename = (
        "reports/medical_report_"
        + datetime.now().strftime("%Y%m%d_%H%M%S")
        + ".txt"
    )

    with open(filename, "w", encoding="utf-8") as file:
        file.write(report)

    return {
        "final_report": report
    }


# ==========================================
# 10. BUILD LANGGRAPH WORKFLOW
# ==========================================

def build_medical_graph():

    workflow = StateGraph(MedicalState)

    workflow.add_node("image", image_node)
    workflow.add_node("clinical", clinical_node)
    workflow.add_node("laboratory", laboratory_node)
    workflow.add_node("research", research_node)
    workflow.add_node("verification", verification_node)
    workflow.add_node("retry", retry_node)
    workflow.add_node("report", report_node)

    # Main workflow

    workflow.add_edge(START, "image")
    workflow.add_edge("image", "clinical")
    workflow.add_edge("clinical", "laboratory")
    workflow.add_edge("laboratory", "research")
    workflow.add_edge("research", "verification")

    # Conditional verification routing

    workflow.add_conditional_edges(
        "verification",
        decide_next_step,
        {
            "retry": "retry",
            "report": "report"
        }
    )

    # After retry, verify the updated results again

    workflow.add_edge("retry", "verification")

    workflow.add_edge("report", END)

    return workflow.compile()


# ==========================================
# 11. RUN THE MEDICAL ASSISTANT
# ==========================================

def run_medical_assistant(
    image_path=None,
    symptoms="",
    medical_history="Not provided",
    lab_results=None,
    research_topic=""
):

    medical_graph = build_medical_graph()

    initial_state = {
        "image_path": image_path or "",
        "symptoms": symptoms,
        "medical_history": medical_history,
        "lab_results": lab_results or [],
        "research_topic": research_topic,
        "retry_count": 0,
        "error_messages": []
    }

    result = medical_graph.invoke(initial_state)

    print("\n========== VERIFICATION RESULT ==========")
    print(
        json.dumps(
            result.get("verification_result", {}),
            indent=4
        )
    )

    print("\n========== FINAL MEDICAL REPORT ==========")
    print(result.get("final_report", ""))

    filename = (
        "reports/medical_report_"
        + datetime.now().strftime("%Y%m%d_%H%M%S")
        + ".txt"
    )

    # The report node already saved a copy.
    # This output confirms the generated report is available.

    print("\nWorkflow completed.")
    print("Reports folder: reports/")

    return result


# ==========================================
# 12. MAIN PROGRAM
# ==========================================

if __name__ == "__main__":

    print("\n========================================")
    print("     INTELLIGENT MEDICAL ASSISTANT")
    print("========================================")

    image_path = input(
        "\nEnter medical image path (or press Enter to skip): "
    ).strip().strip('"')

    symptoms = input(
        "\nEnter patient symptoms: "
    ).strip()

    medical_history = input(
        "\nEnter medical history (or press Enter to skip): "
    ).strip()

    if not medical_history:
        medical_history = "Not provided"

    research_topic = input(
        "\nEnter research topic (or press Enter to use symptoms): "
    ).strip()

    lab_results = []

    print("\nEnter laboratory results as JSON.")
    print("Press Enter to skip laboratory analysis.")

    lab_json = input("\nLaboratory JSON: ").strip()

    if lab_json:

        try:
            lab_results = json.loads(lab_json)

            if not isinstance(lab_results, list):
                raise ValueError("Laboratory data must be a JSON list.")

        except (json.JSONDecodeError, ValueError) as error:
            print("Invalid laboratory input:", error)
            raise SystemExit(1)

    try:

        run_medical_assistant(
            image_path=image_path or None,
            symptoms=symptoms,
            medical_history=medical_history,
            lab_results=lab_results,
            research_topic=research_topic
        )

    except Exception as error:
        print("\nWorkflow failed:", error)
