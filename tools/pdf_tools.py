
import fitz


def extract_pdf_text(pdf_file):
    """
    Extract text from an uploaded medical PDF report.
    Accepts PDF bytes or a file-like object.
    """

    try:
        if hasattr(pdf_file, "getvalue"):
            pdf_bytes = pdf_file.getvalue()
        elif hasattr(pdf_file, "read"):
            pdf_bytes = pdf_file.read()
        else:
            pdf_bytes = pdf_file

        if not isinstance(pdf_bytes, bytes) or not pdf_bytes:
            raise ValueError("The PDF file is empty or invalid.")

        document = fitz.open(
            stream=pdf_bytes,
            filetype="pdf"
        )

        if document.is_encrypted:
            document.close()
            raise ValueError("Password-protected PDFs are not supported.")

        if len(document) == 0:
            document.close()
            raise ValueError("The PDF contains no pages.")

        extracted_text = []

        for page_number, page in enumerate(document, start=1):
            page_text = page.get_text().strip()

            if page_text:
                extracted_text.append(
                    f"Page {page_number}:\n{page_text}"
                )

        page_count = len(document)
        document.close()

        full_text = "\n\n".join(extracted_text)

        if not full_text.strip():
            raise ValueError(
                "No readable text found. The PDF may contain scanned images."
            )

        return {
            "success": True,
            "page_count": page_count,
            "extracted_text": full_text
        }

    except Exception as error:
        raise ValueError(f"PDF extraction failed: {error}")
