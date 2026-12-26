
import os
import base64

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, SystemMessage

from tools.image_tools import validate_medical_image

load_dotenv()


def get_image_model():

    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        raise ValueError("GEMINI_API_KEY is missing from .env")

    return ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    google_api_key=api_key,
    temperature=0.2,
    max_tokens=1500
)


def analyze_medical_image(image_path):

    # Validate image before sending it to Gemini
    image_info = validate_medical_image(image_path)

    # Read and encode the image
    with open(image_path, "rb") as image_file:
        image_data = base64.b64encode(
            image_file.read()
        ).decode("utf-8")

    # Determine image format
    extension = os.path.splitext(image_path)[1].lower()

    mime_types = {
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".png": "image/png"
    }

    mime_type = mime_types[extension]

    model = get_image_model()

    system_prompt = """
    You are the Image Analysis Agent in an
    Intelligent Medical Assistant.

    Analyze the supplied medical image for educational purposes.

    Your responsibilities:

    1. Identify the type of image if possible.
    2. Describe visible findings.
    3. Identify areas that may require professional review.
    4. Distinguish observations from interpretations.
    5. State image quality limitations.
    6. Clearly communicate uncertainty.

    Important rules:

    - Do not invent image findings.
    - Do not claim a confirmed diagnosis.
    - Do not assume missing patient information.
    - Do not claim the image is normal if it cannot be
      reliably interpreted.
    - If the image is not a medical image, say so.
    - Recommend professional medical interpretation.

    Output format:

    IMAGE TYPE:
    IMAGE QUALITY:
    OBSERVED FINDINGS:
    POSSIBLE SIGNIFICANCE:
    LIMITATIONS:
    UNCERTAINTY:
    """

    message = HumanMessage(
        content=[
            {
                "type": "text",
                "text": system_prompt
            },
            {
                "type": "image_url",
                "image_url": {
                    "url": (
                        f"data:{mime_type};base64,{image_data}"
                    )
                }
            }
        ]
    )

    response = model.invoke([message])

    return {
        "image_information": image_info,
        "image_analysis": "\n".join(
    block["text"]
    for block in response.content
    if block.get("type") == "text"
)
    }


# Independent test
if __name__ == "__main__":

    image_path = input(
        "Enter the full path of a medical image: "
    ).strip().strip('"')

    try:
        result = analyze_medical_image(image_path)

        print("\n===== IMAGE INFORMATION =====")
        print(result["image_information"])

        print("\n===== AI IMAGE ANALYSIS =====")
        print(result["image_analysis"])

    except Exception as error:
        print(f"Error: {error}")
