
from PIL import Image
import os


SUPPORTED_FORMATS = (".jpg", ".jpeg", ".png")


def validate_medical_image(image_path):

    if not os.path.exists(image_path):
        raise FileNotFoundError("Image file not found.")

    if not image_path.lower().endswith(SUPPORTED_FORMATS):
        raise ValueError(
            "Only JPG, JPEG, and PNG images are supported."
        )

    try:
        image = Image.open(image_path)
        image.verify()

        image = Image.open(image_path)

        return {
            "valid": True,
            "format": image.format,
            "dimensions": image.size,
            "mode": image.mode
        }

    except Exception as error:
        raise ValueError(
            f"Invalid image file: {error}"
        )


if __name__ == "__main__":

    print("Image validation tool is ready.")
    print("Supported formats:", SUPPORTED_FORMATS)
