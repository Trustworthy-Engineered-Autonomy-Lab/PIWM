import os
import glob
from PIL import Image, ImageDraw, ImageFont

# ============================================================
# SETTINGS
# ============================================================


INPUT_DIR = "./qualitative_hard_background_robust_v3_50"

OUTPUT_PDF = "./qualitative_hard_background_robust_v3_50/hard_background_robust_v3_50_4K.pdf"

OUTPUT_PAGE_DIR = (
    "./qualitative_hard_background_stress_50/"
    "4k_pages"
)

# True UHD 4K landscape
PAGE_W = 3840
PAGE_H = 2160

BACKGROUND = "white"

# Two examples per page gives much better readability
EXAMPLES_PER_PAGE = 2

MARGIN_X = 80
MARGIN_Y = 80

HEADER_H = 90
BETWEEN = 50


os.makedirs(
    OUTPUT_PAGE_DIR,
    exist_ok=True
)


# ============================================================
# FONT
# ============================================================

font = None

font_candidates = [
    "/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/dejavu/DejaVuSans.ttf",
]


for path in font_candidates:
    if os.path.exists(path):
        font = ImageFont.truetype(
            path,
            42
        )
        break


if font is None:
    font = ImageFont.load_default()


# ============================================================
# INPUT FILES
# ============================================================

files = sorted(
    glob.glob(
        os.path.join(
            INPUT_DIR,
            "hard_example_*.png"
        )
    )
)


if not files:
    raise RuntimeError(
        f"No hard_example PNG files found in {INPUT_DIR}"
    )


print(
    f"Found {len(files)} images"
)


# ============================================================
# PAGE LAYOUT
# ============================================================

usable_w = (
    PAGE_W
    - 2 * MARGIN_X
)


usable_h = (
    PAGE_H
    - 2 * MARGIN_Y
    - HEADER_H
)


cell_h = (
    usable_h
    - BETWEEN
) // 2


pages = []


for page_index in range(
    0,
    len(files),
    EXAMPLES_PER_PAGE
):

    page_files = files[
        page_index:
        page_index + EXAMPLES_PER_PAGE
    ]


    page = Image.new(
        "RGB",
        (
            PAGE_W,
            PAGE_H
        ),
        BACKGROUND
    )


    draw = ImageDraw.Draw(
        page
    )


    page_number = (
        page_index
        // EXAMPLES_PER_PAGE
        + 1
    )


    total_pages = (
        len(files)
        + EXAMPLES_PER_PAGE
        - 1
    ) // EXAMPLES_PER_PAGE


    title = (
        "Intrinsic PIWM - Hard Background Stress Test "
        f"({page_number}/{total_pages})"
    )


    draw.text(
        (
            MARGIN_X,
            30
        ),
        title,
        fill="black",
        font=font
    )


    for local_idx, image_path in enumerate(
        page_files
    ):

        img = Image.open(
            image_path
        ).convert(
            "RGB"
        )


        # Preserve aspect ratio
        scale = min(
            usable_w
            / img.width,

            cell_h
            / img.height
        )


        new_w = int(
            img.width
            * scale
        )


        new_h = int(
            img.height
            * scale
        )


        img = img.resize(
            (
                new_w,
                new_h
            ),
            Image.Resampling.LANCZOS
        )


        y_base = (
            MARGIN_Y
            + HEADER_H
            + local_idx
            * (
                cell_h
                + BETWEEN
            )
        )


        x = (
            PAGE_W
            - new_w
        ) // 2


        y = (
            y_base
            + (
                cell_h
                - new_h
            ) // 2
        )


        page.paste(
            img,
            (
                x,
                y
            )
        )


    page_path = os.path.join(
        OUTPUT_PAGE_DIR,
        f"page_{page_number:02d}.png"
    )


    page.save(
        page_path,
        format="PNG",
        compress_level=2
    )


    print(
        "Saved:",
        page_path
    )


    pages.append(
        page
    )


# ============================================================
# PDF
# ============================================================

pages[0].save(
    OUTPUT_PDF,
    "PDF",
    save_all=True,
    append_images=pages[1:],
    resolution=240.0,
)


print("\n========================================")
print("DONE")
print("========================================")

print(
    "4K pages:",
    OUTPUT_PAGE_DIR
)

print(
    "PDF:",
    OUTPUT_PDF
)

print(
    "Examples:",
    len(files)
)

print(
    "Pages:",
    len(pages)
)

print(
    "Page resolution:",
    f"{PAGE_W}x{PAGE_H}"
)
