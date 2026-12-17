
import os
import string
import cv2 as cv
import numpy as np
from PIL import Image, ImageDraw, ImageFont

CELL = 64

FONTS = {
    "arial": r"C:\Windows\Fonts\arial.ttf",
    "times": r"C:\Windows\Fonts\times.ttf",
    "courier": r"C:\Windows\Fonts\cour.ttf",
    "verdana": r"C:\Windows\Fonts\verdana.ttf",
    "georgia": r"C:\Windows\Fonts\georgia.ttf",
    "tahoma": r"C:\Windows\Fonts\tahoma.ttf"
}


def generate_template(letter, font_path):
    # إنشاء صورة لرسم الحرف
    font = ImageFont.truetype(font_path, 48)

    image = Image.new("L", (CELL, CELL), 0)
    draw = ImageDraw.Draw(image)

    # حساب حدود الحرف ووضعه في المنتصف
    bbox = draw.textbbox((0, 0), letter, font=font)
    w = bbox[2] - bbox[0]
    h = bbox[3] - bbox[1]

    x = (CELL - w) // 2 - bbox[0]
    y = (CELL - h) // 2 - bbox[1]

    draw.text((x, y), letter, fill=255, font=font)

    return np.array(image)



def show_templates():
    generated_dir = os.path.join(
        os.path.dirname(__file__),
        "generated"
    )

    for font_name in FONTS:
        image_path = os.path.join(
            generated_dir,
            font_name,
            "A.png"
        )

        image = cv.imread(image_path, cv.IMREAD_GRAYSCALE)

        if image is not None:
            cv.imshow(font_name, cv.resize(image, (256, 256)))

    cv.waitKey(0)
    cv.destroyAllWindows()



def generate_all_templates():
    for font_name, font_path in FONTS.items():

        output_dir = os.path.join(
            os.path.dirname(__file__),
            "generated",
            font_name
        )

        os.makedirs(output_dir, exist_ok=True)

        for letter in string.ascii_uppercase:

            template = generate_template(letter, font_path)

            output_path = os.path.join(
                output_dir,
                f"{letter}.png"
            )

            cv.imwrite(output_path, template)

    print("Templates generated successfully!")


if __name__ == "__main__":
    generate_all_templates()
    show_templates()
