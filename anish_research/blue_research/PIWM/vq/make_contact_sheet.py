import os
import math
from PIL import Image, ImageDraw, ImageFont

# -------- SETTINGS --------
input_dir = "./qualitative_hard_background_stress"
output_png = "./qualitative_hard_background_stress/contact_sheet.png"
output_pdf = "./qualitative_hard_background_stress/contact_sheet.pdf"

pattern_prefix = "hard_example_"
extensions = (".png", ".jpg", ".jpeg")

thumb_width = 350
thumb_height = 260
cols = 3
padding = 20
label_height = 30
bg_color = "white"
text_color = "black"
# --------------------------

# Collect files
files = sorted([
    f for f in os.listdir(input_dir)
    if f.startswith(pattern_prefix) and f.lower().endswith(extensions)
])

if not files:
    raise RuntimeError(f"No matching images found in {input_dir}")

rows = math.ceil(len(files) / cols)

sheet_width = cols * (thumb_width + padding) + padding
sheet_height = rows * (thumb_height + label_height + padding) + padding

sheet = Image.new("RGB", (sheet_width, sheet_height), bg_color)
draw = ImageDraw.Draw(sheet)

try:
    font = ImageFont.truetype("DejaVuSans.ttf", 18)
except:
    font = ImageFont.load_default()

for idx, fname in enumerate(files):
    path = os.path.join(input_dir, fname)
    img = Image.open(path).convert("RGB")
    img.thumbnail((thumb_width, thumb_height))

    row = idx // cols
    col = idx % cols

    x = padding + col * (thumb_width + padding)
    y = padding + row * (thumb_height + label_height + padding)

    # center thumbnail inside cell
    paste_x = x + (thumb_width - img.width) // 2
    paste_y = y
    sheet.paste(img, (paste_x, paste_y))

    # label
    draw.text((x, y + thumb_height + 5), fname, fill=text_color, font=font)

# Save PNG
sheet.save(output_png)

# Save PDF
sheet.save(output_pdf, "PDF", resolution=150.0)

print("Saved:")
print(output_png)
print(output_pdf)
