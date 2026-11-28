"""把启动序列的四个关键帧拼成一张分镜图（设计样张用）。"""

from PIL import Image, ImageDraw, ImageFont

BASE = "D:/Vibe Coding/jszx-/docs/design/specimen"
STAGE_BOX = (32, 143, 1308, 861)

FRAMES = [
    ("_launch-300.png", "t = 300 ms", "发丝线展开 · 方块落位"),
    ("_launch-620.png", "t = 620 ms", "字标收拢 · 自检行出现"),
    ("_launch-980.png", "t = 980 ms", "骨架就位 · 数字开始滚动"),
    ("_launch-1600.png", "t = 1600 ms", "首帧归位 · LIVE 呼吸"),
]

TILE_W = 620
GAP = 20
LABEL_H = 34
PAD = 24
BG = (8, 9, 10)
INK = (236, 239, 234)
DIM = (118, 125, 128)

font_label = ImageFont.truetype("C:/Windows/Fonts/consola.ttf", 13)
font_note = ImageFont.truetype("C:/Windows/Fonts/MiSans-Regular.otf", 13)

tile_h = round(TILE_W * (STAGE_BOX[3] - STAGE_BOX[1]) / (STAGE_BOX[2] - STAGE_BOX[0]))
sheet = Image.new("RGB", (PAD * 2 + TILE_W * 2 + GAP, PAD * 2 + (tile_h + LABEL_H) * 2 + GAP), BG)
draw = ImageDraw.Draw(sheet)

for index, (name, label, note) in enumerate(FRAMES):
    image = Image.open(f"{BASE}/{name}").convert("RGB").crop(STAGE_BOX).resize((TILE_W, tile_h))
    column = index % 2
    row = index // 2
    x = PAD + column * (TILE_W + GAP)
    y = PAD + row * (tile_h + LABEL_H + GAP)
    sheet.paste(image, (x, y))
    draw.text((x, y + tile_h + 10), label, font=font_label, fill=INK)
    draw.text((x + 96, y + tile_h + 10), note, font=font_note, fill=DIM)

out = f"{BASE}/launch-storyboard.png"
sheet.save(out)
print(out, sheet.size)
