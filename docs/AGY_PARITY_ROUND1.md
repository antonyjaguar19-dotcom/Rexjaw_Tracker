# Agy: 3DE parity round 1 (menus, right-click menus, Config, panel titles)

Claude compared every menu of RexJaw with 3DEqualizer4 R8 on screen. The
differences are the to-do items in `E:/QC_3DE_vs_RexJaw/dashboard/tasks.json`
(owner "agy"). Each item has `title`, `tde` (what 3DE shows) and `rexjaw`
(what RexJaw does now).

Screenshots of 3DE's menus, named after the menu:

- `E:/QC_3DE_vs_RexJaw/parity/3de_f6/*.png` — every top-level menu of the 3DE
  layout (ob_ = Object Browser, pb_ = Point Browser, db_ = Deviation Browser,
  ce_ = Curve Editor, tl_ = Timeline Editor, or_ = 3D Orientation, ae_ =
  Attribute Editor, main_ = main menu bar, rc_ = right-click menus).
- `E:/QC_3DE_vs_RexJaw/parity/3de_sub/*.png` — submenus of the right-click menus.
- `E:/QC_3DE_vs_RexJaw/parity/ocr_f6.txt` — the same images read as text (OCR,
  may have small mistakes: "vl.3" means "v1.3").
- `E:/QC_3DE_vs_RexJaw/parity/rexjaw_menus.json` — every RexJaw menu today
  (made by `tools/parity/dump_menus.py`).

## How to work

1. Take the items one at a time, in the order of the list.
2. Before you start an item, mark it:
   `.venv/Scripts/python.exe tools/dashboard/status.py task <ID> doing agy`
   When it is done and tested:
   `.venv/Scripts/python.exe tools/dashboard/status.py task <ID> done agy "<one line: what you changed>"`
   If you cannot do it, or the item says ASK THE USER:
   `.venv/Scripts/python.exe tools/dashboard/status.py task <ID> blocked agy "<the question>"`
   and go on with the next item.
3. Log anything worth knowing: `.venv/Scripts/python.exe tools/dashboard/status.py log agy "<text>"`
4. Add a test for each item (pytest, offscreen) in `tests/test_parity_round1.py`,
   and run the tests of the files you touched. Do not run the whole suite;
   Claude runs it at the end.
5. Do not commit. Claude checks every item and commits.

## Rules

- Never decompile, disassemble or reverse engineer 3DE4.exe (EULA). Never copy
  3DE's help text, icons, images, fonts or script code. Names, order and
  behaviour only.
- Keep the RexJaw name and logo; no SDV trademarks.
- 3DE's bundled-script entries are orange (`menu_look.orange`, or a `*` before
  the action id in `pane_menus.py`). RexJaw-only entries go at the bottom of a
  menu, after a separator.
- Shortcuts are scoped by the pane under the mouse (see `rexjaw/ui/actions.py`).
- Scripts that open MainWindow must set a temporary `REXJAW_CONFIG_DIR`.
- A window closed in a test must be marked clean first
  (`w.session.undo_stack.set_clean()`) or it waits on a "discard changes?" box.
- Run tests with `QT_QPA_PLATFORM=offscreen .venv/Scripts/python.exe -m pytest -q -p no:cacheprovider <files>`.

## Where things are

- Panel menus: `rexjaw/ui/pane_menus.py` (`PANE_MENUS`), and
  `rexjaw/ui/extensions/windows_panels.py`.
- View pane header menus (Edit / View / Options / Config of the main views):
  `class ViewArea` (`rexjaw/ui/view3d/panes.py`), `rexjaw/ui/main_window.py` (search "Add Horizontal Pane") and the `windows_*.py` extensions
  (`windows_orientation.py`, `windows_lineup.py`, `track_window.py` ...).
- Object Browser right-click: `rexjaw/ui/object_browser.py` (`_context_menu`).
- Point Browser right-click: `rexjaw/ui/extensions/track_panels.py` (`_menu`).
- 3D view right-click: `rexjaw/ui/view3d/widget3d.py` (`contextMenuEvent`).
- Curve Editor channel list right-click: `rexjaw/ui/curves/graph_editor.py` (`_tree_menu`).
- Main menus: `rexjaw/ui/extensions/windows_main_menus.py`.

## Questions for the user

When you need the user to decide something (what a 3DE button does, whether to
build a feature), do not guess. Ask on the dashboard and go on with the next
task:

    .venv/Scripts/python.exe tools/dashboard/status.py ask agy <TASK-ID> "<question>" "<option 1>|<option 2>"

or mark the task blocked with the question as its note (that also asks it).
The user's answer is typed into this terminal as "Answer to Qn (task X): ...".
Tasks MAIN-1, MAIN-8, VER-1 and ENV-2e are waiting for answers: skip them.
