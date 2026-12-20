"""Draws the Pitchside app icon (a pitch with a chat bubble).

    python tools/make_icon.py

Writes pitchside/assets/icon.png and icon.ico.
"""

from pathlib import Path

from PIL import Image, ImageDraw

S = 1024
OUT = Path(__file__).resolve().parent.parent / "pitchside" / "assets"


def draw() -> Image.Image:
    img = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    # background: rounded square with a vertical green gradient
    grad = Image.new("RGBA", (S, S))
    gd = ImageDraw.Draw(grad)
    top, bottom = (34, 160, 84), (14, 92, 48)
    for y in range(S):
        t = y / (S - 1)
        gd.line([(0, y), (S, y)], fill=tuple(round(a + (b - a) * t) for a, b in zip(top, bottom)) + (255,))
    mask = Image.new("L", (S, S), 0)
    ImageDraw.Draw(mask).rounded_rectangle([24, 24, S - 24, S - 24], radius=220, fill=255)
    img.paste(grad, (0, 0), mask)

    d = ImageDraw.Draw(img)
    white = (255, 255, 255, 235)
    w = 34
    # pitch markings
    d.rounded_rectangle([150, 200, S - 150, S - 200], radius=18, outline=white, width=w)
    d.line([(S // 2, 200), (S // 2, S - 200)], fill=white, width=w)
    r = 120
    d.ellipse([S // 2 - r, S // 2 - r, S // 2 + r, S // 2 + r], outline=white, width=w)
    d.ellipse([S // 2 - 26, S // 2 - 26, S // 2 + 26, S // 2 + 26], fill=white)

    # chat bubble in the bottom-right corner
    bx0, by0, bx1, by1 = 560, 600, 930, 860
    shadow = (8, 60, 30, 160)
    d.rounded_rectangle([bx0 + 14, by0 + 18, bx1 + 14, by1 + 18], radius=90, fill=shadow)
    d.rounded_rectangle([bx0, by0, bx1, by1], radius=90, fill=(255, 255, 255, 255))
    d.polygon([(bx0 + 70, by1 - 20), (bx0 + 30, by1 + 90), (bx0 + 170, by1 - 20)], fill=(255, 255, 255, 255))
    green = (22, 130, 66, 255)
    cy = (by0 + by1) // 2
    for i in range(3):
        cx = bx0 + 105 + i * 80
        d.ellipse([cx - 30, cy - 30, cx + 30, cy + 30], fill=green)
    return img


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    img = draw()
    img.resize((256, 256), Image.LANCZOS).save(OUT / "icon.png")
    img.save(OUT / "icon.ico", sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])
    print("wrote", OUT / "icon.png", "and", OUT / "icon.ico")


if __name__ == "__main__":
    main()
