"""Exports the simulator page's pixel sprites as transparent PNGs, read from experiments/simulator_template.html.

Each sprite is saved at its native size and upscaled 32x with nearest-neighbour, so pixels stay sharp.
Run from the project root: uv run python figures/sprites/export_sprites.py
"""

import re
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
TEMPLATE = HERE.parents[1] / "experiments" / "simulator_template.html"
SCALE = 32


def block(text, start):
    """The source between `start` and the next line that closes it with '};'."""
    begin = text.index(start) + len(start)
    return text[begin : text.index("\n};", begin)]


def colours(source):
    return dict(re.findall(r'(\w): "(#[0-9a-fA-F]{6})"', source))


def save(name, rows, palette):
    image = Image.new("RGBA", (len(rows[0]), len(rows)), (0, 0, 0, 0))
    for y, row in enumerate(rows):
        for x, key in enumerate(row):
            if key != ".":
                image.putpixel((x, y), Image.new("RGB", (1, 1), palette[key]).getpixel((0, 0)))
    image.save(HERE / f"{name}.png")
    big = image.resize((image.width * SCALE, image.height * SCALE), Image.Resampling.NEAREST)
    big.save(HERE / f"{name}_x{SCALE}.png")


if __name__ == "__main__":
    text = TEMPLATE.read_text()
    base = colours(block(text, "const SPRITE_COLORS = {"))
    agents = {
        name: {"h": colour, "H": shade}
        for name, colour, shade in re.findall(
            r'(leader|follower): \{ color: "(#\w+)", shade: "(#\w+)"', text
        )
    }
    sprites = block(text, "const SPRITES = {")
    for name, body in re.findall(r"(\w+): \[[^\n]*\n(.*?)\n  \]", sprites, re.S):
        save(name, re.findall(r'"([^"]+)"', body), {**base, **agents.get(name, {})})
    for key, name in (("1", "raw_patty"), ("2", "cooked_patty")):
        line = re.search(rf"  {key}: \{{ colors: (\{{.*?\}}), rows: \[(.*?)\]", text).groups()
        save(name, re.findall(r'"([^"]+)"', line[1]), colours(line[0]))
    print(f"Saved {len(list(HERE.glob('*.png')))} PNGs to {HERE}")
