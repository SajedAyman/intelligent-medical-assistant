
import streamlit as st
import json
import os
import tempfile

from main import run_medical_assistant
from tools.pdf_tools import extract_pdf_text


st.set_page_config(
    page_title="Intelligent Medical Assistant",
    page_icon="🏥",
    layout="wide"
)

st.title("🏥 Intelligent Medical Assistant")

st.write(
    "An agentic AI system for educational medical image, "
    "clinical, laboratory, and scientific research analysis."
)

st.warning(
    "Educational purposes only. This application does not "
    "provide medical diagnoses or replace professional medical care."
)

st.divider()

st.header("Patient Information")

with st.form("medical_form"):

    uploaded_image = st.file_uploader(
        "Upload Medical Image (JPG, JPEG, PNG)",
        type=["jpg", "jpeg", "png"]
    )

    uploaded_pdf = st.file_uploader(
        "Upload Medical Report (PDF) - Optional",
        type=["pdf"]
    )

    symptoms = st.text_area(
        "Patient Symptoms",
        placeholder="Describe the reported symptoms..."
    )

    medical_history = st.text_area(
        "Medical History",
        placeholder="Enter relevant medical history..."
    )

    research_topic = st.text_input(
        "Medical Research Topic",
        placeholder="Example: Pneumonia detection using chest X-rays"
    )

    st.subheader("Laboratory Results")

    lab_json = st.text_area(
        "Enter laboratory results as JSON",
        placeholder='''[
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
  }
]''',
        height=200
    )

    submitted = st.form_submit_button(
        "Run Medical Assistant",
        type="primary",
        use_container_width=True
    )


if submitted:

    if (
        not symptoms.strip()
        and not uploaded_image
        and not uploaded_pdf
        and not lab_json.strip()
    ):
        st.error(
            "Please provide at least an image, PDF report, "
            "symptoms, or laboratory results."
        )

    else:

        image_path = None

        try:

            # Process uploaded image
            if uploaded_image is not None:

                extension = os.path.splitext(
                    uploaded_image.name
                )[1].lower()

                with tempfile.NamedTemporaryFile(
                    delete=False,
                    suffix=extension
                ) as temp_file:

                    temp_file.write(uploaded_image.getvalue())
                    image_path = temp_file.name

            # Process uploaded PDF
            pdf_text = ""

            if uploaded_pdf is not None:

                with st.spinner("Extracting medical report text..."):

                    pdf_result = extract_pdf_text(
                        uploaded_pdf.getvalue()
                    )

                    pdf_text = pdf_result["extracted_text"]

                st.success(
                    f"Successfully extracted text from "
                    f"{pdf_result['page_count']} PDF page(s)."
                )

            # Combine medical history with extracted PDF text
            combined_medical_history = (
                medical_history.strip() or "Not provided"
            )

            if pdf_text:

                combined_medical_history += (
                    "\n\nEXTRACTED MEDICAL PDF REPORT:\n"
                    + pdf_text[:20000]
                )

            # Process laboratory JSON
            lab_results = []

            if lab_json.strip():

                lab_results = json.loads(lab_json)

                if not isinstance(lab_results, list):
                    raise ValueError(
                        "Laboratory results must be a JSON list."
                    )

            # Run the existing LangGraph workflow
            with st.spinner(
                "Running medical agents and verifying results..."
            ):

                result = run_medical_assistant(
                    image_path=image_path,
                    symptoms=symptoms,
                    medical_history=combined_medical_history,
                    lab_results=lab_results,
                    research_topic=research_topic
                )

            st.session_state["medical_result"] = result

            st.success("Medical assistant workflow completed!")

        except json.JSONDecodeError:
            st.error(
                "Invalid laboratory JSON. Please check your input."
            )

        except Exception as error:
            st.error(f"Workflow failed: {error}")

        finally:

            if image_path and os.path.exists(image_path):
                os.remove(image_path)


# Display results
if "medical_result" in st.session_state:

    result = st.session_state["medical_result"]

    st.divider()
    st.header("Analysis Results")

    st.subheader("Verification Results")

    verification = result.get("verification_result", {})

    st.json(verification)

    st.subheader("Final Educational Assessment Report")

    report = result.get("final_report", "")

    st.text_area(
        "Generated Report",
        value=report,
        height=450
    )

    st.download_button(
        label="Download Medical Report",
        data=report,
        file_name="medical_assessment_report.txt",
        mime="text/plain",
        use_container_width=True
    )

    if result.get("error_messages"):
        st.warning("Some agents encountered errors:")

        for error in result["error_messages"]:
            st.write(f"- {error}")
