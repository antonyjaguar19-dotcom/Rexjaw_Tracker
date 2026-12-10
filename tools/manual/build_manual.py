"""Build the user manual PDF from the control inventory, the screenshots and content.py.

    python tools/manual/controls.py build/manual/controls.json          (app venv)
    python tools/qa_inventory.py build/manual/inventory.json            (app venv)
    python tools/manual/screens.py SOLVED.rjt PLATE.0001.exr            (app venv, real desktop)
    python tools/manual/build_manual.py [--out docs/RexJaw_Tracker_User_Manual.pdf]
                                                                         (any Python with reportlab + Pillow)

Every menu command comes from the inventory, so a new command shows up in the
manual on the next build; its description comes from content.ACTIONS.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import subprocess
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (BaseDocTemplate, CondPageBreak, Frame, Image as RLImage, KeepTogether, NextPageTemplate,
                                PageBreak, PageTemplate, Paragraph, Spacer, Table, TableStyle)
from reportlab.platypus.tableofcontents import TableOfContents

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import content as C  # noqa: E402

ACCENT = colors.HexColor("#E8A33D")      # the app's orange
INK = colors.HexColor("#1F2328")
MUTED = colors.HexColor("#5A6270")
RULE = colors.HexColor("#D8DCE2")
BAND = colors.HexColor("#F4F5F7")


def _fonts() -> tuple[str, str, str]:
    win = Path("C:/Windows/Fonts")
    try:
        pdfmetrics.registerFont(TTFont("UI", str(win / "segoeui.ttf")))
        pdfmetrics.registerFont(TTFont("UI-Bold", str(win / "segoeuib.ttf")))
        pdfmetrics.registerFont(TTFont("Mono", str(win / "consola.ttf")))
        pdfmetrics.registerFontFamily("UI", normal="UI", bold="UI-Bold", italic="UI", boldItalic="UI-Bold")
        return "UI", "UI-Bold", "Mono"
    except Exception:
        return "Helvetica", "Helvetica-Bold", "Courier"


F, FB, FM = _fonts()
ST = {
    "title": ParagraphStyle("title", fontName=FB, fontSize=30, leading=36, textColor=INK),
    "subtitle": ParagraphStyle("subtitle", fontName=F, fontSize=14, leading=19, textColor=MUTED),
    "h1": ParagraphStyle("h1", fontName=FB, fontSize=19, leading=24, textColor=INK, spaceBefore=4, spaceAfter=8),
    "h2": ParagraphStyle("h2", fontName=FB, fontSize=13, leading=17, textColor=INK, spaceBefore=10, spaceAfter=4),
    "body": ParagraphStyle("body", fontName=F, fontSize=9.5, leading=13.5, textColor=INK, spaceAfter=4),
    "muted": ParagraphStyle("muted", fontName=F, fontSize=8.5, leading=11.5, textColor=MUTED, spaceAfter=4),
    "cell": ParagraphStyle("cell", fontName=F, fontSize=8.5, leading=11, textColor=INK),
    "cellb": ParagraphStyle("cellb", fontName=FB, fontSize=8.5, leading=11, textColor=INK),
    "cellm": ParagraphStyle("cellm", fontName=FM, fontSize=8, leading=11, textColor=INK),
    "step": ParagraphStyle("step", fontName=F, fontSize=9.5, leading=13.5, textColor=INK, leftIndent=14,
                           bulletIndent=0, spaceAfter=3),
    "caption": ParagraphStyle("caption", fontName=F, fontSize=8, leading=10, textColor=MUTED, alignment=TA_CENTER,
                              spaceBefore=2, spaceAfter=8),
    "toc1": ParagraphStyle("toc1", fontName=FB, fontSize=10.5, leading=16, textColor=INK),
    "toc2": ParagraphStyle("toc2", fontName=F, fontSize=9.5, leading=13, leftIndent=14, textColor=INK),
}
PAGE_W, PAGE_H = A4
MARGIN = 16 * mm
TEXT_W = PAGE_W - 2 * MARGIN


def esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


class Doc(BaseDocTemplate):
    def __init__(self, path, **kw):
        super().__init__(str(path), pagesize=A4, leftMargin=MARGIN, rightMargin=MARGIN, topMargin=18 * mm,
                         bottomMargin=16 * mm, title="RexJaw Tracker User Manual", author="RexJaw Tracker team",
                         subject="Artist beta user manual", **kw)
        frame = Frame(self.leftMargin, self.bottomMargin, self.width, self.height, id="f")
        self.addPageTemplates([PageTemplate("cover", [frame], onPage=lambda c, d: None),
                               PageTemplate("body", [frame], onPage=self._decor)])

    def _decor(self, canv, doc):
        canv.saveState()
        canv.setStrokeColor(RULE)
        canv.setLineWidth(0.5)
        canv.line(MARGIN, PAGE_H - 12 * mm, PAGE_W - MARGIN, PAGE_H - 12 * mm)
        canv.setFont(F, 8)
        canv.setFillColor(MUTED)
        canv.drawString(MARGIN, PAGE_H - 10.5 * mm, "RexJaw Tracker  ·  User Manual  ·  Artist beta")
        canv.drawRightString(PAGE_W - MARGIN, 9 * mm, str(doc.page))
        canv.restoreState()

    def afterFlowable(self, flowable):
        if isinstance(flowable, Paragraph) and flowable.style.name in ("h1", "h2"):
            level = 0 if flowable.style.name == "h1" else 1
            text = flowable.getPlainText()
            key = f"h{id(flowable)}"
            self.canv.bookmarkPage(key)
            self.canv.addOutlineEntry(text, key, level=level, closed=level > 0)
            self.notify("TOCEntry", (level, text, self.page, key))


def h1(t):
    return Paragraph(esc(t), ST["h1"])


def h2(t):
    return Paragraph(esc(t), ST["h2"])


def p(t, style="body"):
    return Paragraph(t, ST[style])


def image(path: Path, max_w=TEXT_W, max_h=150 * mm, caption: str = ""):
    with Image.open(path) as im:
        w, h = im.size
    k = min(max_w / w, max_h / h)
    img = RLImage(str(path), width=w * k, height=h * k)
    img.hAlign = "CENTER"
    out = [img]
    if caption:
        out.append(Paragraph(esc(caption), ST["caption"]))
    return KeepTogether(out)


def table(rows, widths, header=None, mono_first=False):
    data = []
    if header:
        data.append([Paragraph(esc(h), ST["cellb"]) for h in header])
    for r in rows:
        cells = []
        for i, v in enumerate(r):
            st = ST["cellm"] if (mono_first and i == 0) else (ST["cellb"] if i == 0 else ST["cell"])
            cells.append(Paragraph(esc(v), st))
        data.append(cells)
    t = Table(data, colWidths=widths, repeatRows=1 if header else 0)
    style = [("VALIGN", (0, 0), (-1, -1), "TOP"),
             ("LINEBELOW", (0, 0), (-1, -1), 0.4, RULE),
             ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
             ("LEFTPADDING", (0, 0), (-1, -1), 4), ("RIGHTPADDING", (0, 0), (-1, -1), 4)]
    if header:
        style += [("BACKGROUND", (0, 0), (-1, 0), BAND), ("LINEBELOW", (0, 0), (-1, 0), 0.8, INK)]
    t.setStyle(TableStyle(style))
    return t


def annotate(src: Path, dst: Path, marks):
    """Numbered orange markers on a screenshot."""
    im = Image.open(src).convert("RGB")
    d = ImageDraw.Draw(im)
    try:
        font = ImageFont.truetype("C:/Windows/Fonts/segoeuib.ttf", 26)
    except OSError:
        font = ImageFont.load_default()
    for n, (x, y) in enumerate(marks, 1):
        r = 20
        d.ellipse((x - r, y - r, x + r, y + r), fill=(232, 163, 61), outline=(20, 20, 20), width=3)
        d.text((x, y), str(n), fill=(20, 20, 20), font=font, anchor="mm")
    im.save(dst)
    return dst


def shortcut_rows(inv):
    rows = [(a["key"], a["text"].replace("...", ""), a["menus"][0].split("/")[0] if a["menus"] else "")
            for a in inv["actions"] if a.get("key")]
    order = {m: i for i, m in enumerate(C.MENU_ORDER)}
    rows.sort(key=lambda r: (order.get(r[2], 99), r[1]))
    return rows


def git_rev() -> str:
    try:
        return subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], capture_output=True,
                              text=True, check=True).stdout.strip()
    except Exception:
        return "unknown"


def build(out: Path, screens: Path, inv_path: Path) -> None:
    inv = json.loads(inv_path.read_text(encoding="utf-8"))
    tmp = out.parent / "_manual_tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    S = lambda name: screens / f"{name}.png"  # noqa: E731
    story = []

    # ------------------------------------------------------------- cover
    story += [Spacer(1, 40 * mm), p("RexJaw Tracker", "title"), Spacer(1, 4 * mm),
              p("User manual: every button, and a workflow from plate to export", "subtitle"), Spacer(1, 10 * mm)]
    story.append(image(S("layout_tracking"), max_h=95 * mm))
    story += [Spacer(1, 10 * mm),
              p(f"Artist beta  ·  build {git_rev()}  ·  {dt.date.today():%d %B %Y}", "muted"),
              p("Screenshots are from the build itself, on a synthetic handheld shot (48 frames, 960 x 540).", "muted"),
              NextPageTemplate("body"), PageBreak()]

    # ------------------------------------------------------------- contents
    toc = TableOfContents()
    toc.levelStyles = [ST["toc1"], ST["toc2"]]
    story += [h1("Contents"), toc, PageBreak()]

    # ------------------------------------------------------------- 1 the window
    story.append(h1("1  The window"))
    story.append(p("RexJaw Tracker is a matchmove application: it tracks points on a plate, solves the camera and lens, "
                   "and exports the result to Maya, Nuke, 3DE, Blender, Houdini, Flame and FBX. Start it with "
                   "<b>run_rexjaw.bat</b> in the RexJaw_Tracker folder."))
    marks = [(560, 12), (430, 33), (190, 300), (940, 430), (1700, 300), (1700, 760), (640, 837), (960, 960),
             (1680, 1068)]
    ann = annotate(S("layout_tracking"), tmp / "annotated.png", marks)
    story.append(image(ann, caption="The Tracking layout with a solved shot"))
    legend = [("1  Menu bar", "Every command. Section 4 lists them all."),
              ("2  Toolbar", "Create camera, lens, object group and point; the active camera; the layout."),
              ("3  Left panels", "Points (the point list and actions) and the Object Browser, as tabs."),
              ("4  Viewer", "The plate with tracked points, their names and errors. Can be split into 2D and 3D panes."),
              ("5  Right panels", "Footage and Image Controls, as tabs."),
              ("6  Right panels", "Attributes, Tracking settings and Pattern Zoom, as tabs."),
              ("7  Playback bar", "Frame, playback range, loop, real time, proxy, and the cache line."),
              ("8  Bottom panels", "Track Frames and the Timeline (Graph Editor and Log in other layouts)."),
              ("9  Status bar", "Undo steps and the project file.")]
    story.append(table(legend, [38 * mm, TEXT_W - 38 * mm]))
    story.append(h2("Layouts"))
    story.append(p("Three built-in layouts arrange the panels for each stage of the work. Switch with the toolbar's "
                   "<b>Layout</b> list or Window > Layouts. Move, tab or float any panel, then save the arrangement with "
                   "Window > Save Layout As... Window > Panels shows any panel that is closed."))
    story.append(table([("Tracking", "Points list, viewer, Footage, Tracking settings, Pattern Zoom, Track Frames."),
                        ("Solving", "Points list, viewer, Solver, Pivot Editor, Constraints, Survey, Outliers, Graph Editor, Log."),
                        ("Lineup", "Viewer with geometry over the plate, Image Controls, Geometry, Timeline.")],
                       [30 * mm, TEXT_W - 30 * mm]))
    story.append(h2("Mouse and keyboard"))
    story.append(table(C.MOUSE, [30 * mm, TEXT_W - 30 * mm]))
    story.append(PageBreak())

    # ------------------------------------------------------------- 2 workflow
    story.append(h1("2  Workflow example: a handheld shot"))
    story.append(p("This walks through a complete shot: a handheld camera moving through a scene, 48 frames. "
                   "The same steps apply to most free-move shots. For a tripod pan, choose Nodal in step 4."))
    for n, (title, shot, steps) in enumerate(C.WORKFLOW, 1):
        block = [h2(f"Step {n}: {title}")]
        block += [Paragraph(esc(s), ST["step"], bulletText="•") for s in steps]
        story.append(KeepTogether(block))
        story.append(image(S(shot), max_h=88 * mm if shot.startswith(("wf", "layout")) else 110 * mm))
    story.append(h2("Before you deliver"))
    story += [Paragraph(esc(s), ST["step"], bulletText="•") for s in (
        "The solve report has no warnings, or you have read and handled them.",
        "The average error is low and the Deviation view shows no bad frames.",
        "Geometry sticks to the plate in the lineup for the whole shot.",
        "The export verified (Re-read and verify after export) without errors.")]
    story.append(PageBreak())

    # ------------------------------------------------------------- 3 panels
    story.append(h1("3  Panels"))
    story.append(p("Every panel, what it shows, and what each of its controls does. Open any panel from Window > Panels."))
    for key, title, intro, rows in C.PANELS:
        shot = S(f"panel_{key}")
        block = [CondPageBreak(70 * mm), h2(title), p(esc(intro))]
        story += block
        if shot.exists():
            with Image.open(shot) as im:
                w, h = im.size
                wide = w > 2 * h
                if wide:  # full-width strips: keep the left part, where the controls are
                    shot = tmp / f"crop_{key}.png"
                    im.crop((0, 0, min(w, 1100), h)).save(shot)
            story.append(image(shot, max_w=TEXT_W if wide else 80 * mm, max_h=40 * mm if wide else 95 * mm))
        if rows:
            story.append(table(rows, [52 * mm, TEXT_W - 52 * mm], header=["Control", "What it does"]))
        story.append(Spacer(1, 4 * mm))
    story.append(PageBreak())

    # ------------------------------------------------------------- 4 menus
    story.append(h1("4  Menus: every command"))
    story.append(p("Listed from the application itself. Hotkeys are the defaults; change them in Window > Hotkeys..."))
    by_menu: dict[str, list] = {m: [] for m in C.MENU_ORDER}
    for a in inv["actions"]:
        for path in a["menus"]:
            # the command's own text may hold a slash ("CSV/JSON"): split only the submenu part
            prefix = path[:-len(a["text"])].rstrip("/") if path.endswith(a["text"]) else path.rsplit("/", 1)[0]
            top, _, sub = prefix.partition("/")
            label = " > ".join([*([sub.replace("/", " > ")] if sub else []), a["text"]])
            by_menu.setdefault(top, []).append((label, a["key"], C.ACTIONS.get(a["id"], "")))
    for menu in C.MENU_ORDER:
        rows = sorted(by_menu.get(menu, []), key=lambda r: r[0])
        if not rows:
            continue
        story.append(CondPageBreak(40 * mm))
        story.append(h2(f"{menu} menu"))
        story.append(p(esc(C.MENU_INTRO.get(menu, "")), "muted"))
        story.append(table(rows, [55 * mm, 26 * mm, TEXT_W - 81 * mm], header=["Command", "Hotkey", "What it does"]))
    story.append(h2("Other menu entries"))
    story.append(table(C.EXTRA_MENU_ROWS, [70 * mm, TEXT_W - 70 * mm]))
    story.append(h2("Toolbar"))
    story.append(table(C.TOOLBAR, [55 * mm, TEXT_W - 55 * mm]))
    story.append(h2("Playback bar"))
    story.append(table(C.PLAYBACK, [55 * mm, TEXT_W - 55 * mm]))
    story.append(PageBreak())

    # ------------------------------------------------------------- 5 dialogs
    story.append(h1("5  Windows and dialogs"))
    for key, title, rows in C.DIALOGS:
        story.append(CondPageBreak(90 * mm))
        story.append(h2(title))
        if S(key).exists():
            story.append(image(S(key), max_w=120 * mm if key != "dlg_adjust" else TEXT_W, max_h=95 * mm))
        story.append(table(rows, [55 * mm, TEXT_W - 55 * mm], header=["Control", "What it does"]))
    story.append(PageBreak())

    # ------------------------------------------------------------- 6 shortcuts
    story.append(h1("6  Hotkeys"))
    story.append(p("Every default hotkey, by menu."))
    rows = shortcut_rows(inv)
    half = (len(rows) + 1) // 2
    left = table([(k, t) for k, t, _ in rows[:half]], [27 * mm, TEXT_W / 2 - 31 * mm], header=["Key", "Command"],
                 mono_first=True)
    right = table([(k, t) for k, t, _ in rows[half:]], [27 * mm, TEXT_W / 2 - 31 * mm], header=["Key", "Command"],
                  mono_first=True)
    two = Table([[left, right]], colWidths=[TEXT_W / 2, TEXT_W / 2])
    two.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 0)]))
    story.append(two)
    story.append(PageBreak())

    # ------------------------------------------------------------- 7 batch, limits
    story.append(h1("7  Batch mode"))
    story.append(p("Every solve, render and export also runs without the window, for the farm: "
                   "<font face='%s'>python -m rexjaw.cli &lt;command&gt;</font>. Exit codes: 0 success, 1 failure, "
                   "2 bad arguments, 3 feature not available, 4 project cannot be opened, 5 verification failed or "
                   "error / warning limit hit, 130 cancelled." % FM))
    story.append(table(C.CLI, [62 * mm, TEXT_W - 62 * mm], header=["Command", "What it does"], mono_first=True))
    story.append(h1("8  Known limits of the beta"))
    for title, text in C.BETA_LIMITS:
        story.append(p(f"<b>{esc(title)}</b> {esc(text)}"))
    story.append(p("The full list and QA results are in docs/BETA_NOTES.md and docs/QA_REPORT.md.", "muted"))

    doc = Doc(out)
    doc.multiBuild(story)
    print(f"wrote {out}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "docs" / "RexJaw_Tracker_User_Manual.pdf"))
    ap.add_argument("--screens", default=str(ROOT / "build" / "manual" / "screens"))
    ap.add_argument("--inventory", default=str(ROOT / "build" / "manual" / "inventory.json"))
    a = ap.parse_args(argv)
    build(Path(a.out), Path(a.screens), Path(a.inventory))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
