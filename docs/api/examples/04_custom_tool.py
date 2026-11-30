"""Select points with a large solve error (a custom tool template).

Copy into <config folder>/tools/ or <project folder>/tools/ and it appears in
Tools > Custom Tools.  In the app `window` is defined as well as `session`.
"""
TOOL_NAME = "Report Bad Points"
LIMIT_PX = 1.0

bad = [p for p in session.project.points() if p.solved and p.error_px > LIMIT_PX]  # noqa: F821
for p in bad:
    print(f"{p.name}: {p.error_px:.2f} px")
print(f"{len(bad)} point(s) above {LIMIT_PX} px")
if "window" in globals() and bad:
    window.browser.select([p.id for p in bad])  # noqa: F821
