"""Render a Markdown subset to a typeset PDF, offline, with CJK support.

Written for this repo's handover report because ds05 has no pandoc, no headless
browser and no pip. It uses matplotlib (already a dependency) plus two fonts
that happen to be exactly complementary on this machine: matplotlib's bundled
DejaVu Sans covers Latin and symbols, and the system Droid Sans Fallback covers
CJK (it carries no Latin glyphs at all, which is why fonts are chosen per
character rather than per run).

    python docs/md2pdf.py docs/handover-node2vec.md docs/handover-node2vec.pdf

Supported Markdown: '#'/'##'/'###' headings, paragraphs, '-' and 'N.' lists,
pipe tables, fenced code blocks, '> ' quotes, '![alt](path)' images, '---'
rules, and the
inline spans '**bold**' and '`code`'. Everything before the first '---' becomes
the cover page. Anything fancier renders as plain text rather than vanishing.
"""

from __future__ import annotations

import os
import re
import sys
import unicodedata
from dataclasses import dataclass, field

import matplotlib

matplotlib.use("Agg")
import matplotlib.image as mpimg
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.font_manager import FontProperties
from matplotlib.ft2font import FT2Font

# --- page geometry, in PostScript points --------------------------------------
PAGE_W, PAGE_H = 595.276, 841.890          # A4 portrait
MARGIN_L, MARGIN_R, MARGIN_T, MARGIN_B = 64.0, 64.0, 64.0, 60.0
BODY_W = PAGE_W - MARGIN_L - MARGIN_R

# --- type scale ---------------------------------------------------------------
S_BODY, S_H1, S_H2, S_H3 = 9.3, 15.4, 12.6, 10.4
S_CODE, S_TABLE, S_CAPTION, S_FOOT = 8.2, 8.3, 8.2, 7.3
LEAD = 1.68                                 # line-height multiplier; CJK needs air

# --- palette ------------------------------------------------------------------
INK = "#1a1a1a"
MUTED = "#6e6e6e"
ACCENT = "#0f5172"
RULE = "#d6d9dc"
RULE_STRONG = "#9aa0a6"
ZEBRA = "#f4f6f8"
CODE_BG = "#f0f1ef"

_MPL_TTF = os.path.join(os.path.dirname(matplotlib.__file__), "mpl-data/fonts/ttf")
FONT_FILES = {
    "latin": os.path.join(_MPL_TTF, "DejaVuSans.ttf"),
    "latin-bold": os.path.join(_MPL_TTF, "DejaVuSans-Bold.ttf"),
    "mono": os.path.join(_MPL_TTF, "DejaVuSansMono.ttf"),
    "mono-bold": os.path.join(_MPL_TTF, "DejaVuSansMono-Bold.ttf"),
    "cjk": "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
}

_charmaps: dict[str, set[int]] = {}
_props: dict[tuple, FontProperties] = {}
_widths: dict[tuple, float] = {}


def covers(key: str, ch: str) -> bool:
    if key not in _charmaps:
        _charmaps[key] = set(FT2Font(FONT_FILES[key]).get_charmap())
    return ord(ch) in _charmaps[key]


def pick(ch: str, mono: bool, bold: bool) -> str:
    """Which face can actually draw this character."""
    base = ("mono" if mono else "latin") + ("-bold" if bold else "")
    if covers(base, ch):
        return base
    if not bold and covers(base + "-bold", ch):
        return base + "-bold"
    if bold and covers(base.removesuffix("-bold"), ch):
        return base.removesuffix("-bold")
    if covers("cjk", ch):
        return "cjk"
    return base


def prop(key: str, size: float) -> FontProperties:
    k = (key, round(size, 2))
    if k not in _props:
        _props[k] = FontProperties(fname=FONT_FILES[key], size=size)
    return _props[k]


# Droid Sans Fallback ships no bold face, so CJK bold is stroked rather than
# substituted — substituting would fall back to a Latin-only font and tofu.
def faux_bold(size: float, color: str):
    return [pe.Stroke(linewidth=size * 0.045, foreground=color), pe.Normal()]


def segments(text: str, mono: bool, bold: bool) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    for ch in text:
        key = pick(ch, mono, bold)
        if out and out[-1][0] == key:
            out[-1] = (key, out[-1][1] + ch)
        else:
            out.append((key, ch))
    return out


# =============================================================================
# inline spans
# =============================================================================

@dataclass
class Run:
    text: str
    bold: bool = False
    code: bool = False


_BOLD = re.compile(r"\*\*(.+?)\*\*")
_CODE = re.compile(r"`([^`]+?)`")


def _split_code(s: str, bold: bool) -> list[Run]:
    out, pos = [], 0
    for m in _CODE.finditer(s):
        if m.start() > pos:
            out.append(Run(s[pos : m.start()], bold, False))
        out.append(Run(m.group(1), bold, True))
        pos = m.end()
    if pos < len(s):
        out.append(Run(s[pos:], bold, False))
    return out


def parse_inline(s: str) -> list[Run]:
    """Bold first, then code inside it, so '**a `b` c**' keeps both."""
    runs, pos = [], 0
    for m in _BOLD.finditer(s):
        if m.start() > pos:
            runs += _split_code(s[pos : m.start()], False)
        runs += _split_code(m.group(1), True)
        pos = m.end()
    if pos < len(s):
        runs += _split_code(s[pos:], False)
    return [r for r in runs if r.text]


# =============================================================================
# measuring and line breaking
# =============================================================================

# The Agg renderer rounds text widths to whole device pixels, so measuring at
# 72 dpi would lose ~0.3 pt on every CJK glyph and let a long line drift into
# itself. Measure 10x oversampled and scale back.
_PROBE_DPI = 720
_SCALE = _PROBE_DPI / 72
_probe = plt.figure(figsize=(1, 1), dpi=_PROBE_DPI)
_renderer = _probe.canvas.get_renderer()


def char_w(ch: str, size: float, key: str) -> float:
    k = (ch, round(size, 2), key)
    if k not in _widths:
        w, _, _ = _renderer.get_text_width_height_descent(ch, prop(key, size), False)
        _widths[k] = w / _SCALE
    return _widths[k]


def run_size(size: float, r: Run) -> float:
    return size * (0.95 if r.code else 1.0)


def run_w(r: Run, size: float) -> float:
    s = run_size(size, r)
    return sum(
        char_w(ch, s, key)
        for key, chunk in segments(r.text, r.code, r.bold)
        for ch in chunk
    )


def text_w(runs: list[Run], size: float) -> float:
    return sum(run_w(r, size) for r in runs)


def is_wide(ch: str) -> bool:
    return unicodedata.east_asian_width(ch) in ("W", "F")


_LATIN = re.compile(r"[A-Za-z0-9_@#$%&'\"+=<>/\\.,:;!?()\[\]{}*~^|`\-±–—]+")
NO_START = set("。，、；：）」』】》？！%,.);:!?’”")


def tokenise(runs: list[Run]) -> list[Run]:
    """Split runs into atomic tokens: one CJK char, or one Latin word."""
    out: list[Run] = []
    for r in runs:
        i, n = 0, len(r.text)
        while i < n:
            ch = r.text[i]
            if ch == " ":
                out.append(Run(" ", r.bold, r.code))
                i += 1
            elif is_wide(ch):
                out.append(Run(ch, r.bold, r.code))
                i += 1
            else:
                m = _LATIN.match(r.text, i)
                if m:
                    out.append(Run(m.group(0), r.bold, r.code))
                    i = m.end()
                else:
                    out.append(Run(ch, r.bold, r.code))
                    i += 1
    return out


def wrap(runs: list[Run], size: float, width: float) -> list[list[Run]]:
    lines: list[list[Run]] = []
    cur: list[Run] = []
    cur_w = 0.0
    queue = list(tokenise(runs))
    while queue:
        tok = queue.pop(0)
        w = run_w(tok, size)
        if w > width and len(tok.text) > 1:
            cut = len(tok.text)
            while cut > 1 and run_w(Run(tok.text[:cut], tok.bold, tok.code),
                                    size) > width:
                cut -= 1
            queue.insert(0, Run(tok.text[cut:], tok.bold, tok.code))
            tok = Run(tok.text[:cut], tok.bold, tok.code)
            w = run_w(tok, size)
        if cur and cur_w + w > width:
            # Never open a line with closing punctuation; let it overhang.
            if tok.text[0] in NO_START:
                cur.append(tok)
                while queue and queue[0].text[0] in NO_START:
                    cur.append(queue.pop(0))
                lines.append(cur)
                cur, cur_w = [], 0.0
                continue
            lines.append(cur)
            cur, cur_w = [], 0.0
            if tok.text == " ":
                continue
        if tok.text == " " and not cur:
            continue
        cur.append(tok)
        cur_w += w
    if cur:
        lines.append(cur)
    return lines or [[]]


def merge(line: list[Run]) -> list[Run]:
    out: list[Run] = []
    for r in line:
        if out and out[-1].bold == r.bold and out[-1].code == r.code:
            out[-1] = Run(out[-1].text + r.text, r.bold, r.code)
        else:
            out.append(Run(r.text, r.bold, r.code))
    return out


# =============================================================================
# block parsing
# =============================================================================

@dataclass
class Block:
    kind: str
    text: str = ""
    rows: list[list[str]] = field(default_factory=list)
    marker: str = ""


_BREAK = re.compile(r"\s*([-*]|\d+\.)\s|#|\||```|!\[|>|-{3,}$")


def parse(md: str) -> list[Block]:
    lines = md.split("\n")
    blocks: list[Block] = []
    i, n = 0, len(lines)
    while i < n:
        line = lines[i].rstrip()
        if not line.strip():
            i += 1
            continue
        if line.startswith("```"):
            i += 1
            buf = []
            while i < n and not lines[i].startswith("```"):
                buf.append(lines[i].rstrip())
                i += 1
            i += 1
            blocks.append(Block("code", "\n".join(buf)))
            continue
        if re.fullmatch(r"-{3,}", line.strip()):
            blocks.append(Block("rule"))
            i += 1
            continue
        m = re.match(r"(#{1,4})\s+(.*)", line)
        if m:
            blocks.append(Block(f"h{len(m.group(1))}", m.group(2).strip()))
            i += 1
            continue
        m = re.match(r"!\[(.*?)\]\((.*?)\)", line.strip())
        if m:
            blocks.append(Block("image", m.group(2).strip()))
            i += 1
            continue
        if line.lstrip().startswith("|"):
            rows = []
            while i < n and lines[i].lstrip().startswith("|"):
                cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                if not all(set(c) <= set("-: ") for c in cells):
                    rows.append(cells)
                i += 1
            if rows:
                blocks.append(Block("table", rows=rows))
            continue
        if line.lstrip().startswith(">"):
            buf = []
            while i < n and lines[i].lstrip().startswith(">"):
                buf.append(lines[i].lstrip()[1:].strip())
                i += 1
            blocks.append(Block("quote", " ".join(buf).strip()))
            continue
        m = re.match(r"(\s*)([-*]|\d+\.)\s+(.*)", line)
        if m:
            marker = "•" if m.group(2) in "-*" else m.group(2)
            buf = [m.group(3).strip()]
            i += 1
            while i < n and lines[i].strip() and not _BREAK.match(lines[i].strip()):
                buf.append(lines[i].strip())
                i += 1
            blocks.append(Block("li", " ".join(buf), marker=marker))
            continue
        buf = [line.strip()]
        i += 1
        while i < n and lines[i].strip() and not _BREAK.match(lines[i].strip()):
            buf.append(lines[i].strip())
            i += 1
        text = " ".join(buf)
        em = re.fullmatch(r"\*(?!\*)(.+?)(?<!\*)\*", text)
        blocks.append(Block("caption", em.group(1)) if em else Block("p", text))
    return blocks


# =============================================================================
# rendering
# =============================================================================

class Doc:
    def __init__(self, pdf: PdfPages, running_head: str):
        self.pdf = pdf
        self.head = running_head
        self.page_no = 0
        self.fig = None
        self.y = 0.0

    # -- page plumbing --------------------------------------------------------
    def new_page(self, numbered: bool = True):
        self.flush()
        self.fig = plt.figure(figsize=(PAGE_W / 72, PAGE_H / 72), dpi=72)
        self.fig.patch.set_facecolor("white")
        self.page_no += 1
        if numbered and self.page_no > 1:
            foot = MARGIN_B - 28
            self.text_at(MARGIN_L, foot, [Run(self.head)], S_FOOT, color=MUTED)
            self.text_at(PAGE_W - MARGIN_R, foot, [Run(str(self.page_no - 1))],
                         S_FOOT, color=MUTED, ha="right")
        self.y = PAGE_H - MARGIN_T

    def flush(self):
        if self.fig is not None:
            self.pdf.savefig(self.fig)
            plt.close(self.fig)
            self.fig = None

    def need(self, h: float):
        if self.y - h < MARGIN_B:
            self.new_page()

    # -- primitives -----------------------------------------------------------
    def text_at(self, x, y, runs, size, color=INK, ha="left"):
        if ha == "right":
            x -= text_w(runs, size)
        elif ha == "center":
            x -= text_w(runs, size) / 2
        for r in merge(runs):
            s = run_size(size, r)
            if r.code:
                w = run_w(r, size)
                self.rect(x - 1.2, y - s * 0.30, w + 2.4, s * 1.30, CODE_BG, z=0.5)
            for key, chunk in segments(r.text, r.code, r.bold):
                self.fig.text(
                    x / PAGE_W, y / PAGE_H, chunk,
                    fontproperties=prop(key, s),
                    color=ACCENT if r.code else color,
                    va="baseline", ha="left", zorder=2,
                    path_effects=(
                        faux_bold(s, ACCENT if r.code else color)
                        if r.bold and key == "cjk" else None
                    ),
                )
                x += sum(char_w(ch, s, key) for ch in chunk)

    def hline(self, y, x0=None, x1=None, color=RULE, lw=0.6):
        x0 = MARGIN_L if x0 is None else x0
        x1 = PAGE_W - MARGIN_R if x1 is None else x1
        self.fig.add_artist(
            plt.Line2D([x0 / PAGE_W, x1 / PAGE_W], [y / PAGE_H, y / PAGE_H],
                       transform=self.fig.transFigure, color=color, lw=lw, zorder=1)
        )

    def rect(self, x, y, w, h, color, z=0.4):
        self.fig.patches.append(
            plt.Rectangle((x / PAGE_W, y / PAGE_H), w / PAGE_W, h / PAGE_H,
                          transform=self.fig.transFigure, facecolor=color,
                          edgecolor="none", zorder=z)
        )

    def para(self, runs, size, indent=0.0, color=INK, lead=LEAD, space_after=0.0):
        for ln in wrap(runs, size, BODY_W - indent):
            self.need(size * lead)
            self.y -= size * lead
            self.text_at(MARGIN_L + indent, self.y, ln, size, color=color)
        self.y -= space_after

    # -- block renderers ------------------------------------------------------
    def cover(self, blocks):
        self.new_page(numbered=False)
        y = PAGE_H - 232
        self.text_at(MARGIN_L, y, [Run(blocks[0].text, bold=True)], 29, color=ACCENT)
        self.hline(y - 25, x1=MARGIN_L + 132, color=ACCENT, lw=2.2)
        y -= 64
        for b in blocks[1:]:
            if b.kind.startswith("h"):
                for ln in wrap(parse_inline(b.text), 13.6, BODY_W):
                    self.text_at(MARGIN_L, y, ln, 13.6, color=INK)
                    y -= 13.6 * 1.62
                y -= 12
            else:
                for ln in wrap(parse_inline(b.text), S_BODY, BODY_W - 46):
                    self.text_at(MARGIN_L, y, ln, S_BODY, color=MUTED)
                    y -= S_BODY * LEAD
                y -= 7

    def h1(self, b):
        self.new_page()
        self.y -= S_H1 * 0.35
        self.para([Run(b.text, bold=True)], S_H1, color=ACCENT, lead=1.34)
        self.hline(self.y - 8, color=ACCENT, lw=1.1)
        self.y -= 21

    def h2(self, b):
        self.need(S_H2 * 4.4)
        self.y -= S_H2 * 1.0
        self.para([Run(r.text, True, r.code) for r in parse_inline(b.text)],
                  S_H2, color=ACCENT, lead=1.4)
        self.y -= 7

    def h3(self, b):
        self.need(S_H3 * 4.2)
        self.y -= S_H3 * 0.9
        self.para([Run(r.text, True, r.code) for r in parse_inline(b.text)],
                  S_H3, color=INK, lead=1.42)
        self.y -= 4

    def li(self, b):
        mw = text_w([Run(b.marker + " ")], S_BODY) + 2
        lines = wrap(parse_inline(b.text), S_BODY, BODY_W - mw - 6)
        self.need(S_BODY * LEAD * min(len(lines), 3))
        for k, ln in enumerate(lines):
            self.need(S_BODY * LEAD)
            self.y -= S_BODY * LEAD
            if k == 0:
                self.text_at(MARGIN_L + 5, self.y, [Run(b.marker)], S_BODY,
                             color=ACCENT)
            self.text_at(MARGIN_L + mw + 5, self.y, ln, S_BODY, color=INK)
        self.y -= 4

    def code(self, b):
        body = b.text.split("\n")
        # Long shell commands get soft-wrapped so nothing runs off the page.
        wrapped: list[str] = []
        for ln in body:
            while text_w([Run(ln, code=True)], S_CODE) > BODY_W - 22 and " " in ln:
                cut = len(ln)
                while cut > 0 and text_w([Run(ln[:cut], code=True)], S_CODE) > BODY_W - 22:
                    cut = ln.rfind(" ", 0, cut)
                    if cut <= 0:
                        break
                if cut <= 0:
                    break
                wrapped.append(ln[:cut])
                ln = "    " + ln[cut + 1 :]
            wrapped.append(ln)
        h = S_CODE * 1.52 * len(wrapped) + 15
        self.need(h + 9)
        top = self.y - 4
        self.rect(MARGIN_L, top - h, BODY_W, h, CODE_BG)
        self.y = top - 12
        for ln in wrapped:
            self.text_at(MARGIN_L + 10, self.y, [Run(ln, code=True)], S_CODE,
                         color="#243b4a")
            self.y -= S_CODE * 1.52
        self.y = top - h - 10

    def quote(self, b):
        """An aside: indented, with a rule down its left edge."""
        indent = 20.0
        lines = wrap(parse_inline(b.text), S_BODY, BODY_W - indent - 10)
        h = len(lines) * S_BODY * LEAD
        self.need(h + 14)
        self.y -= 6
        top = self.y
        for ln in lines:
            self.y -= S_BODY * LEAD
            self.text_at(MARGIN_L + indent, self.y, ln, S_BODY, color=INK)
        self.rect(MARGIN_L + 6, self.y + S_BODY * 0.22, 2.0,
                  top - self.y - S_BODY * 0.1, ACCENT, z=1.5)
        self.y -= 9

    def caption(self, b):
        self.para(parse_inline(b.text), S_CAPTION, indent=12, color=MUTED, lead=1.56)
        self.y -= 7

    def rule(self, b):
        self.need(20)
        self.y -= 10
        self.hline(self.y, x0=MARGIN_L + BODY_W * 0.43, x1=MARGIN_L + BODY_W * 0.57)
        self.y -= 12

    def image(self, b, base):
        path = os.path.normpath(os.path.join(base, b.text))
        if not os.path.exists(path):
            self.para([Run(f"[missing image: {b.text}]")], S_BODY, color=MUTED)
            return
        img = mpimg.imread(path)
        ih, iw = img.shape[0], img.shape[1]
        w, h = BODY_W, BODY_W * ih / iw
        cap = PAGE_H - MARGIN_T - MARGIN_B - 40
        if h > cap:
            h, w = cap, cap * iw / ih
        self.need(h + 15)
        self.y -= h + 6
        ax = self.fig.add_axes([(MARGIN_L + (BODY_W - w) / 2) / PAGE_W,
                                self.y / PAGE_H, w / PAGE_W, h / PAGE_H])
        ax.imshow(img)
        ax.axis("off")
        self.y -= 10

    def table(self, b):
        rows = [[parse_inline(c) for c in r] for r in b.rows]
        ncol = max(len(r) for r in rows)
        for r in rows:
            r += [[] for _ in range(ncol - len(r))]
        pad = 7.0
        nat = [max(text_w(r[c], S_TABLE) for r in rows) + 2 * pad for c in range(ncol)]
        total = sum(nat)
        if total > BODY_W:
            # Squeeze the widest columns first so narrow numeric ones stay put.
            floors = [min(w, 44.0) for w in nat]
            slack = [nat[c] - floors[c] for c in range(ncol)]
            if sum(slack) > 0:
                over = total - BODY_W
                nat = [nat[c] - over * slack[c] / sum(slack) for c in range(ncol)]
        widths = [w * BODY_W / sum(nat) for w in nat]

        wrapped = [[wrap(r[c], S_TABLE, widths[c] - 2 * pad) for c in range(ncol)]
                   for r in rows]
        heights = [max(len(c) for c in wr) * S_TABLE * 1.56 + 7 for wr in wrapped]

        self.need(heights[0] + (heights[1] if len(heights) > 1 else 0) + 16)
        self.y -= 8
        self.hline(self.y, color=RULE_STRONG, lw=0.9)

        for ri, (wr, hh) in enumerate(zip(wrapped, heights)):
            if self.y - hh < MARGIN_B:
                self.hline(self.y, color=RULE_STRONG, lw=0.9)
                self.new_page()
                self.y -= 8
                self.hline(self.y, color=RULE_STRONG, lw=0.9)
            top = self.y
            if ri > 0 and ri % 2 == 0:
                self.rect(MARGIN_L, top - hh, BODY_W, hh, ZEBRA)
            x = MARGIN_L
            for c in range(ncol):
                yy = top - S_TABLE * 1.24
                for ln in wr[c]:
                    runs = [Run(r.text, True, r.code) for r in ln] if ri == 0 else ln
                    self.text_at(x + pad, yy, runs, S_TABLE, color=INK)
                    yy -= S_TABLE * 1.56
                x += widths[c]
            self.y = top - hh
            if ri == 0:
                self.hline(self.y, color=RULE_STRONG, lw=0.7)
            elif ri < len(wrapped) - 1:
                self.hline(self.y, color=RULE, lw=0.4)
        self.hline(self.y, color=RULE_STRONG, lw=0.9)
        self.y -= 14


DISPATCH = {
    "h1": "h1", "h2": "h2", "h3": "h3", "h4": "h3",
    "li": "li", "code": "code", "table": "table", "caption": "caption",
    "quote": "quote",
    "rule": "rule",
}


def render(md_path: str, pdf_path: str):
    md = open(md_path, encoding="utf-8").read()
    base = os.path.dirname(os.path.abspath(md_path))
    blocks = parse(md)

    cut = next((i for i, b in enumerate(blocks) if b.kind == "rule"), 0)
    cover_blocks, body = blocks[:cut], blocks[cut + 1 :]
    head = cover_blocks[0].text if cover_blocks else os.path.basename(md_path)

    with PdfPages(pdf_path) as pdf:
        doc = Doc(pdf, head)
        if cover_blocks:
            doc.cover(cover_blocks)
        doc.new_page()
        for b in body:
            if b.kind == "image":
                doc.image(b, base)
            elif b.kind in DISPATCH:
                getattr(doc, DISPATCH[b.kind])(b)
            else:
                doc.para(parse_inline(b.text), S_BODY, space_after=8)
        doc.flush()
        info = pdf.infodict()
        info["Title"] = head
        info["Subject"] = "sldl-ddi handover report"
    print(f"wrote {pdf_path}: {doc.page_no} pages, "
          f"{os.path.getsize(pdf_path) / 1024:.0f} KB")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    render(sys.argv[1], sys.argv[2])
