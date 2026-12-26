
import os

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage

from tools.pubmed_tools import search_pubmed

load_dotenv()


def get_research_model():

    api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        raise ValueError("GROQ_API_KEY is missing from .env")

    return ChatGroq(
        model="openai/gpt-oss-20b",
        temperature=0.2,
        max_tokens=1500
    )


def research_medical_topic(topic, max_results=5):

    # Retrieve scientific articles from PubMed
    articles = search_pubmed(
        topic,
        max_results=max_results
    )

    if not articles:
        return {
            "topic": topic,
            "articles": [],
            "research_summary": "No relevant PubMed articles were found."
        }

    # Prepare retrieved evidence for the AI model
    evidence = ""

    for index, article in enumerate(articles, start=1):

        evidence += f"""
        ARTICLE {index}
        Title: {article['title']}
        Journal: {article['journal']}
        Year: {article['year']}
        PMID: {article['pmid']}
        Abstract: {article['abstract']}
        Link: {article['url']}
        """

    model = get_research_model()

    system_prompt = """
    You are the Research Agent in an Intelligent Medical Assistant.

    Your task is to summarize scientific research retrieved from PubMed.

    RULES:
    - Use only the supplied article information.
    - Do not invent studies, results, statistics, or citations.
    - Distinguish research findings from established medical facts.
    - Mention limitations when they are apparent from the abstracts.
    - Do not claim that research confirms a patient's diagnosis.
    - Do not provide treatment recommendations.
    - If the evidence is insufficient, clearly say so.
    - Include article titles and PubMed links when relevant.

    Organize your response into:

    1. RESEARCH OVERVIEW
    2. KEY FINDINGS
    3. RESEARCH LIMITATIONS
    4. RELEVANCE TO THE SEARCH TOPIC
    5. EVIDENCE SOURCES
    """

    user_prompt = f"""
    Search topic: {topic}

    Retrieved PubMed articles:

    {evidence}

    Summarize the research using the required structure.
    """

    response = model.invoke([
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_prompt)
    ])

    return {
        "topic": topic,
        "articles": articles,
        "research_summary": response.content
    }


if __name__ == "__main__":

    topic = input(
        "Enter a medical research topic: "
    ).strip()

    try:

        result = research_medical_topic(topic)

        print("\n===== RESEARCH SUMMARY =====")
        print(result["research_summary"])

        print("\n===== RETRIEVED SOURCES =====")

        for article in result["articles"]:
            print(f"\nTitle: {article['title']}")
            print(f"Year: {article['year']}")
            print(f"PMID: {article['pmid']}")
            print(f"Link: {article['url']}")

    except Exception as error:
        print("Error:", error)
