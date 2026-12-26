# Intelligent Medical Assistant
### Agentic AI-Powered Multimodal Medical Assessment System

## 1. Project Overview

The **Intelligent Medical Assistant** is an Agentic AI system designed to analyze medical images, patient symptoms, medical history, and laboratory results to generate structured educational medical assessments.

The system uses a multi-agent architecture in which specialized AI agents collaborate to analyze different types of medical information, retrieve relevant medical research, verify findings, and generate a final report.

**Important:** This project is an educational prototype and is not intended to replace professional medical diagnosis or medical advice.

## 2. Key Features

- **Medical Image Analysis:** Analyzes uploaded medical images, such as X-rays, to identify possible visual findings and limitations.
- **Clinical Analysis:** Evaluates patient symptoms and medical history.
- **Laboratory Analysis:** Processes laboratory values and identifies results outside the supplied reference ranges.
- **Medical Research:** Retrieves relevant scientific literature using PubMed.
- **Evidence Verification:** Checks consistency between agent findings and identifies uncertainty or insufficient evidence.
- **Automated Report Generation:** Produces a structured educational assessment.
- **Multi-Agent Collaboration:** Uses specialized agents coordinated through a LangGraph workflow.
- **PDF Input Support:** Supports extracting text from uploaded medical PDF reports.

## 3. System Architecture

The project consists of the following agents:

| Agent | Responsibility |
|---|---|
| Orchestrator | Coordinates agents and manages workflow execution. |
| Image Analysis Agent | Analyzes uploaded medical images. |
| Clinical Analysis Agent | Evaluates symptoms and medical history. |
| Laboratory Analysis Agent | Analyzes laboratory values against reference ranges. |
| Research Agent | Retrieves relevant medical publications from PubMed. |
| Verification Agent | Checks consistency, evidence, and uncertainty. |
| Report Agent | Generates the final structured assessment. |

### Workflow

1. The user provides medical information.
2. The orchestrator distributes tasks to specialized agents.
3. The agents analyze their assigned inputs.
4. The Research Agent retrieves relevant medical literature.
5. The Verification Agent evaluates the findings.
6. If necessary, the workflow requests additional analysis.
7. The Report Agent generates the final educational assessment.

## 4. Technologies Used

- **Python** – Main programming language.
- **LangGraph** – Agent orchestration and workflow management.
- **Groq API** – Language model inference.
- **Google Gemini API** – Medical image analysis.
- **Streamlit** – User interface.
- **Pandas** – Laboratory data processing.
- **PyMuPDF** – PDF text extraction.
- **PubMed E-utilities** – Medical research retrieval.
- **Pillow** – Image processing.

## 5. Project Structure

```text
intelligent-medical-assistant/
│
├── agents/
│   ├── __init__.py
│   ├── clinical_agent.py
│   ├── image_agent.py
│   ├── laboratory_agent.py
│   ├── report_agent.py
│   ├── research_agent.py
│   └── verification_agent.py
│
├── tools/
│   ├── __init__.py
│   ├── image_tools.py
│   ├── laboratory_tools.py
│   └── pubmed_tools.py
│
├── reports/
│
├── app.py
├── main.py
├── requirements.txt
├── project_structure.txt
├── .gitignore
└── README.md
```

## 6. Installation and Setup

### Prerequisites

- Python 3.10 or later
- Git
- Groq API key
- Google Gemini API key

### Step 1: Clone the Repository

```bash
git clone https://github.com/SajedAyman/intelligent-medical-assistant.git
cd intelligent-medical-assistant
```

### Step 2: Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it:

**Windows:**
```powershell
.venv\Scripts\activate
```

**Linux / macOS:**
```bash
source .venv/bin/activate
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Configure API Keys

Create a `.env` file in the project root directory and add your API credentials using the environment variable names expected by the application.

Example:

```env
GROQ_API_KEY=your_groq_api_key
GOOGLE_API_KEY=your_google_api_key
```

Never upload your actual `.env` file or API keys to GitHub.

## 7. Running the Application

Start the Streamlit application:

```bash
streamlit run app.py
```

Open the local URL displayed in your terminal, usually:

```text
http://localhost:850
