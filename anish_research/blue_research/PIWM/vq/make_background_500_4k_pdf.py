import os
import glob
from PIL import Image

# ============================================================
# SETTINGS
# ============================================================

INPUT_DIR = "background_weight_200_500"

OUTPUT_PDF = (
    "background_stability_w200_500_250pages_4K.pdf"
)

# 4K UHD page
PAGE_W = 3840
PAGE_H = 2160

# Two examples per page
MARGIN_X = 100
MARGIN_Y = 80
GAP = 50

BACKGROUND_COLOR = "white"


# ============================================================
# FIND IMAGES
# ============================================================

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
        f"No hard_example_*.png files found in {INPUT_DIR}"
    )

print(
    f"Found {len(files)} images"
)

if len(files) != 500:
    print(
        f"WARNING: Expected 500 images, found {len(files)}"
    )


# ============================================================
# PAGE LAYOUT
# ============================================================

slot_width = (
    PAGE_W
    - 2 * MARGIN_X
)

slot_height = (
    PAGE_H
    - 2 * MARGIN_Y
    - GAP
) // 2


def fit_image_to_slot(
    image,
    target_width,
    target_height,
):
    """
    Resize while keeping aspect ratio.
    Center image inside a white slot.
    """

    image = image.convert(
        "RGB"
    )

    image.thumbnail(
        (
            target_width,
            target_height,
        ),
        Image.Resampling.LANCZOS,
    )

    slot = Image.new(
        "RGB",
        (
            target_width,
            target_height,
        ),
        BACKGROUND_COLOR,
    )

    x = (
        target_width
        - image.width
    ) // 2

    y = (
        target_height
        - image.height
    ) // 2

    slot.paste(
        image,
        (
            x,
            y,
        ),
    )

    return slot


# ============================================================
# BUILD 250 PAGES
# ============================================================

pages = []

for start_idx in range(
    0,
    len(files),
    2,
):

    page = Image.new(
        "RGB",
        (
            PAGE_W,
            PAGE_H,
        ),
        BACKGROUND_COLOR,
    )

    page_files = files[
        start_idx:
        start_idx + 2
    ]

    for slot_idx, image_path in enumerate(
        page_files
    ):

        with Image.open(
            image_path
        ) as image:

            fitted = fit_image_to_slot(
                image,
                slot_width,
                slot_height,
            )

        paste_x = MARGIN_X

        paste_y = (
            MARGIN_Y
            +
            slot_idx
            * (
                slot_height
                + GAP
            )
        )

        page.paste(
            fitted,
            (
                paste_x,
                paste_y,
            ),
        )

    pages.append(
        page
    )

    first_example = start_idx

    second_example = min(
        start_idx + 1,
        len(files) - 1,
    )

    print(
        f"Created page {len(pages):03d} "
        f"with examples "
        f"{first_example:03d} and "
        f"{second_example:03d}"
    )


# ============================================================
# SAVE PDF
# ============================================================

if len(pages) == 0:
    raise RuntimeError(
        "No pages generated."
    )

pages[0].save(
    OUTPUT_PDF,
    format="PDF",
    save_all=True,
    append_images=pages[1:],
    resolution=240.0,
)


# ============================================================
# FINAL SUMMARY
# ============================================================

print()
print(
    "============================================"
)
print(
    "500-IMAGE 4K BACKGROUND PDF CREATED"
)
print(
    "============================================"
)

print(
    f"Input images:     {len(files)}"
)

print(
    f"PDF pages:        {len(pages)}"
)

print(
    f"Images per page:  2"
)

print(
    f"Page size:        {PAGE_W} x {PAGE_H}"
)

print(
    f"Output PDF:       {OUTPUT_PDF}"
)

expected_pages = (
    len(files) + 1
) // 2

if len(pages) == expected_pages:

    print(
        "Page-count check: PASS"
    )

else:

    print(
        "Page-count check: FAIL"
    )

