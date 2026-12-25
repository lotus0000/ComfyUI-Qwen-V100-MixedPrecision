#!/usr/bin/env python3
"""Write the README speed charts. Change a number in CASES, then run this file."""

from pathlib import Path

# name_en, name_zh, before_s, after_s, before_en, after_en, before_zh, after_zh
CASES = [
    ("Qwen Image 2.1 edit", "Qwen Image 2.1 编辑", 43.51, 23.53, "43.51 s", "23.53 s", "43.51 秒", "23.53 秒"),
    ("MiniMax-H3 5 s clip", "MiniMax-H3 5 秒视频", 197.3, 125.5, "197.3 s", "125.5 s", "197.3 秒", "125.5 秒"),
    ("Qwen Rapid", "Qwen Rapid", 92.1, 64.7, "92.1 s", "64.7 s", "92.1 秒", "64.7 秒"),
]

WIDTH = 360
LEFT = 12
BAR_X = 62
BAR_MAX = 210
TIME_GAP = 6
ROW_H = 92
TOP = 8
HEIGHT = TOP + ROW_H * len(CASES)
DISPLAY_W = 480
DISPLAY_H = round(HEIGHT * DISPLAY_W / WIDTH)

THEMES = {
    "light": {
        "bg": "#ffffff",
        "ink": "#1f2328",
        "muted": "#656d76",
        "before": "#8b949e",
        "after": "#1a7f37",
    },
    "dark": {
        "bg": "#0d1117",
        "ink": "#e6edf3",
        "muted": "#8b949e",
        "before": "#8b949e",
        "after": "#3fb950",
    },
}


def factor(before, after, lang):
    value = f"{before / after:.2f}"
    return f"{value}× faster" if lang == "en" else f"提速 {value}×"


def svg(lang, theme):
    colors = THEMES[theme]
    rows = []
    for i, (name_en, name_zh, before, after, before_en, after_en, before_zh, after_zh) in enumerate(CASES):
        name = name_en if lang == "en" else name_zh
        before_label = before_en if lang == "en" else before_zh
        after_label = after_en if lang == "en" else after_zh
        before_word = "before" if lang == "en" else "加速前"
        after_word = "after" if lang == "en" else "加速后"
        y = TOP + i * ROW_H
        after_w = BAR_MAX * (after / before)
        rows.append(
            f'  <text class="ink name" x="{LEFT}" y="{y + 20}">{name}</text>\n'
            f'  <text class="factor" x="{WIDTH - LEFT}" y="{y + 22}" text-anchor="end">{factor(before, after, lang)}</text>\n'
            f'  <text class="muted word" x="{LEFT}" y="{y + 46}">{before_word}</text>\n'
            f'  <rect class="before" x="{BAR_X}" y="{y + 34}" width="{BAR_MAX:.2f}" height="16" rx="2"/>\n'
            f'  <text class="ink time" x="{BAR_X + BAR_MAX + TIME_GAP:.2f}" y="{y + 46}">{before_label}</text>\n'
            f'  <text class="muted word" x="{LEFT}" y="{y + 70}">{after_word}</text>\n'
            f'  <rect class="after" x="{BAR_X}" y="{y + 58}" width="{after_w:.2f}" height="16" rx="2"/>\n'
            f'  <text class="ink time" x="{BAR_X + after_w + TIME_GAP:.2f}" y="{y + 70}">{after_label}</text>'
        )
    title = (
        "Tesla V100 speed-up: before and after"
        if lang == "en"
        else "Tesla V100 加速前后耗时"
    )
    desc_bits = []
    for name_en, name_zh, before, after, before_en, after_en, before_zh, after_zh in CASES:
        name = name_en if lang == "en" else name_zh
        before_label = before_en if lang == "en" else before_zh
        after_label = after_en if lang == "en" else after_zh
        if lang == "en":
            desc_bits.append(f"{name} {before_label} to {after_label}, {factor(before, after, lang)}")
        else:
            desc_bits.append(f"{name}从 {before_label}降至 {after_label}，{factor(before, after, lang)}")
    desc = (". ".join(desc_bits) + ".") if lang == "en" else ("。".join(desc_bits) + "。")
    body = "\n".join(rows)
    return f'''<svg xmlns="http://www.w3.org/2000/svg" width="{DISPLAY_W}" height="{DISPLAY_H}" viewBox="0 0 {WIDTH} {HEIGHT}" role="img" aria-labelledby="title desc">
  <title id="title">{title}</title>
  <desc id="desc">{desc}</desc>
  <style>
    .bg {{ fill: {colors["bg"]}; }}
    .ink {{ fill: {colors["ink"]}; }}
    .muted {{ fill: {colors["muted"]}; }}
    .before {{ fill: {colors["before"]}; }}
    .after {{ fill: {colors["after"]}; }}
    .factor {{ fill: {colors["after"]}; font: 700 18px ui-sans-serif, system-ui, sans-serif; }}
    .name {{ font: 600 15px ui-sans-serif, system-ui, sans-serif; }}
    .word {{ font: 13px ui-sans-serif, system-ui, sans-serif; }}
    .time {{ font: 14px ui-sans-serif, system-ui, sans-serif; }}
  </style>
  <rect class="bg" width="{WIDTH}" height="{HEIGHT}"/>
{body}
</svg>
'''


def main():
    here = Path(__file__).resolve().parent
    for lang, prefix in (("en", "speed"), ("zh", "speed-zh")):
        for theme in ("light", "dark"):
            (here / f"{prefix}-{theme}.svg").write_text(svg(lang, theme), encoding="utf-8")
    for old in ("speed.svg", "speed-zh.svg"):
        path = here / old
        if path.exists():
            path.unlink()


if __name__ == "__main__":
    main()
