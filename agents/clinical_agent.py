
import os

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage

# Load API keys from .env
load_dotenv()

# Initialize Groq model
def get_clinical_model():
    api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        raise ValueError(
            "GROQ_API_KEY is missing. Check your .env file."
        )

    return ChatGroq(
        model="openai/gpt-oss-20b",
        temperature=0.2,
        max_tokens=1500
    )


# Clinical Analysis Agent
def analyze_symptoms(symptoms, medical_history="Not provided"):

    model = get_clinical_model()

    system_prompt = """
    You are the Clinical Analysis Agent in an Intelligent Medical Assistant.

    Your responsibility is to analyze patient-provided symptoms and
    relevant medical history for educational purposes.

    Follow these rules:

    1. Summarize the reported symptoms.
    2. Identify important clinical information.
    3. Highlight relevant medical history.
    4. Identify missing information that may be useful.
    5. Explain possible general medical considerations without
       claiming a confirmed diagnosis.
    6. Clearly communicate uncertainty.
    7. Never invent patient information or test results.
    8. Identify potentially urgent warning signs and advise
       appropriate urgent medical evaluation when necessary.

    Do not prescribe medication or replace professional medical care.

    Use this output structure:

    SYMPTOM SUMMARY:
    KEY OBSERVATIONS:
    RELEVANT MEDICAL HISTORY:
    POSSIBLE MEDICAL CONSIDERATIONS:
    MISSING INFORMATION:
    UNCERTAINTY:
    URGENCY CONSIDERATIONS:
    """

    user_prompt = f"""
    Patient symptoms:
    {symptoms}

    Medical history:
    {medical_history}

    Analyze the provided information.
    """

    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_prompt)
    ]

    response = model.invoke(messages)

    return response.content


# Test the agent independently
if __name__ == "__main__":

    test_symptoms = """
    Patient reports a persistent cough,
    mild fever, and fatigue for three days.
    """

    test_history = "No medical history provided."

    try:
        result = analyze_symptoms(
            test_symptoms,
            test_history
        )

        print("\n========== CLINICAL ANALYSIS ==========\n")
        print(result)
        print("\n=======================================\n")

    except Exception as error:
        print(f"Error: {error}")
