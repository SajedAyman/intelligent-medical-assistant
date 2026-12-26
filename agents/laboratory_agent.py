
import os

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage

from tools.laboratory_tools import analyze_lab_results

load_dotenv()


def get_laboratory_model():

    api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        raise ValueError("GROQ_API_KEY is missing.")

    return ChatGroq(
        model="openai/gpt-oss-20b",
        temperature=0.2,
        max_tokens=1500
    )


def analyze_laboratory_results(results):

    # First, use Python to calculate laboratory flags
    lab_report = analyze_lab_results(results)

    # Then, ask the AI to explain the calculated results
    model = get_laboratory_model()

    system_prompt = """
    You are the Laboratory Analysis Agent in an
    Intelligent Medical Assistant.

    Your responsibilities:

    1. Explain the supplied laboratory results.
    2. Identify normal, high, and low values.
    3. Explain what abnormal results may generally indicate.
    4. Highlight patterns that may deserve further evaluation.
    5. Identify missing information.
    6. Clearly communicate uncertainty.

    IMPORTANT RULES:

    - Trust the Python-calculated flags.
    - Never change a calculated laboratory status.
    - Never invent laboratory values or reference ranges.
    - Do not provide a confirmed diagnosis.
    - Do not prescribe medication.
    - Do not assume results are fasting unless specified.
    - Explain that reference ranges depend on the laboratory
      and patient characteristics.

    Output format:

    LABORATORY SUMMARY:
    ABNORMAL RESULTS:
    GENERAL INTERPRETATION:
    MISSING INFORMATION:
    UNCERTAINTY:
    """

    user_prompt = f"""
    Laboratory results and calculated flags:

    {lab_report}

    Explain these results for educational purposes.
    """

    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_prompt)
    ]

    response = model.invoke(messages)

    return {
        "calculated_results": lab_report,
        "ai_interpretation": response.content
    }


# Independent test
if __name__ == "__main__":

    sample_results = [
        {
            "test": "Hemoglobin",
            "value": 13.5,
            "unit": "g/dL",
            "min": 12.0,
            "max": 16.0
        },
        {
            "test": "Glucose",
            "value": 150,
            "unit": "mg/dL",
            "min": 70,
            "max": 100
        },
        {
            "test": "Platelets",
            "value": 200,
            "unit": "10^3/uL",
            "min": 150,
            "max": 450
        }
    ]

    try:
        result = analyze_laboratory_results(sample_results)

        print("\n===== CALCULATED RESULTS =====")

        for item in result["calculated_results"]:
            print(item)

        print("\n===== AI INTERPRETATION =====")
        print(result["ai_interpretation"])

    except Exception as error:
        print(f"Error: {error}")
