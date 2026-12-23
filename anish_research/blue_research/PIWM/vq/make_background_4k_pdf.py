import os
import glob
from PIL import Image, ImageOps, ImageDraw

INPUT_DIR = "background_weight_200_50_fixedheat"
OUTPUT_PDF = "background_stability_w200_50_fixedheat_4K.pdf"

PAGE_W = 3840
PAGE_H = 2160

MARGIN_X = 100
MARGIN_Y = 90
GAP = 60

BG_COLOR = "white"

files = sorted(
    glob.glob(
        os.path.join(
            INPUT_DIR,
            "hard_example_*.png"
        )
    )
)

if len(files) == 0:
    raise RuntimeError(
        f"No images found in {INPUT_DIR}"
    )

print(
    f"Found {len(files)} images"
)

pages = []

# Two examples per 4K page.
slot_h = (
    PAGE_H
    - 2 * MARGIN_Y
    - GAP
) // 2

slot_w = (
    PAGE_W
    - 2 * MARGIN_X
)


def fit_image(
    img,
    target_w,
    target_h
):
    img = img.convert("RGB")

    img.thumbnail(
        (
            target_w,
            target_h
        ),
        Image.Resampling.LANCZOS
    )

    canvas = Image.new(
        "RGB",
        (
            target_w,
            target_h
        ),
        BG_COLOR
    )

    x = (
        target_w
        - img.width
    ) // 2

    y = (
        target_h
        - img.height
    ) // 2

    canvas.paste(
        img,
        (
            x,
            y
        )
    )

    return canvas


for page_idx in range(
    0,
    len(files),
    2
):

    page = Image.new(
        "RGB",
        (
            PAGE_W,
            PAGE_H
        ),
        BG_COLOR
    )

    page_files = files[
        page_idx:
        page_idx + 2
    ]

    for slot_idx, path in enumerate(
        page_files
    ):

        img = Image.open(
            path
        )

        fitted = fit_image(
            img,
            slot_w,
            slot_h
        )

        x = MARGIN_X

        y = (
            MARGIN_Y
            +
            slot_idx
            * (
                slot_h
                + GAP
            )
        )

        page.paste(
            fitted,
            (
                x,
                y
            )
        )

    pages.append(
        page
    )

    print(
        f"Created page "
        f"{len(pages)} "
        f"from examples "
        f"{page_idx:02d}"
        f"-"
        f"{min(page_idx + 1, len(files)-1):02d}"
    )


pages[0].save(
    OUTPUT_PDF,
    "PDF",
    resolution=240.0,
    save_all=True,
    append_images=pages[1:]
)

print()
print(
    "======================================="
)
print(
    "4K PDF CREATED"
)
print(
    "======================================="
)
print(
    f"Images: {len(files)}"
)
print(
    f"Pages: {len(pages)}"
)
print(
    f"Page resolution: {PAGE_W} x {PAGE_H}"
)
print(
    f"Output: {OUTPUT_PDF}"
)
