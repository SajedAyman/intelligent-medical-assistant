
import requests
import xml.etree.ElementTree as ET


BASE_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"


def search_pubmed(query, max_results=5):

    if not query or not query.strip():
        raise ValueError("Search query cannot be empty.")

    # Step 1: Search PubMed
    search_url = f"{BASE_URL}/esearch.fcgi"

    search_params = {
        "db": "pubmed",
        "term": query,
        "retmax": max_results,
        "retmode": "xml",
        "sort": "relevance"
    }

    search_response = requests.get(
        search_url,
        params=search_params,
        timeout=30
    )

    search_response.raise_for_status()

    search_root = ET.fromstring(search_response.content)

    article_ids = [
        item.text
        for item in search_root.findall(".//Id")
        if item.text
    ]

    if not article_ids:
        return []

    # Step 2: Retrieve article information
    fetch_url = f"{BASE_URL}/efetch.fcgi"

    fetch_params = {
        "db": "pubmed",
        "id": ",".join(article_ids),
        "retmode": "xml"
    }

    fetch_response = requests.get(
        fetch_url,
        params=fetch_params,
        timeout=30
    )

    fetch_response.raise_for_status()

    fetch_root = ET.fromstring(fetch_response.content)

    articles = []

    for article in fetch_root.findall(".//PubmedArticle"):

        pmid = article.findtext(
            ".//PMID",
            default="Not available"
        )

        title = article.findtext(
            ".//ArticleTitle",
            default="Title unavailable"
        )

        abstract_parts = []

        for part in article.findall(
            ".//Abstract/AbstractText"
        ):
            text = "".join(part.itertext()).strip()

            if text:
                abstract_parts.append(text)

        abstract = " ".join(abstract_parts)

        journal = article.findtext(
            ".//Journal/Title",
            default="Not available"
        )

        pub_date = article.find(".//PubDate")

        if pub_date is not None:
            year = pub_date.findtext("Year")

            if not year:
                year = pub_date.findtext("MedlineDate")

            publication_year = year or "Not available"
        else:
            publication_year = "Not available"

        articles.append({
            "pmid": pmid,
            "title": title,
            "journal": journal,
            "year": publication_year,
            "abstract": abstract or "Abstract not available",
            "url": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/"
        })

    return articles


if __name__ == "__main__":

    query = input(
        "Enter a medical research topic: "
    ).strip()

    try:
        results = search_pubmed(query)

        print(f"\nFound {len(results)} articles.\n")

        for index, article in enumerate(results, start=1):

            print(f"===== ARTICLE {index} =====")
            print("Title:", article["title"])
            print("Journal:", article["journal"])
            print("Year:", article["year"])
            print("PMID:", article["pmid"])
            print("Abstract:", article["abstract"])
            print("Link:", article["url"])
            print()

    except Exception as error:
        print("Error:", error)
