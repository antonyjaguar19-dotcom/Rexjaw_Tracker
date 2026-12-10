"""Qt user interface of RexJaw Tracker. Talks to the core only through rexjaw.api."""
import os as _os

# PyOpenGL checks glGetError after every call, which costs more than the
# drawing itself in Python. Off unless REXJAW_GL_DEBUG is set (must happen
# before the first ``from OpenGL import GL``).
if not _os.environ.get("REXJAW_GL_DEBUG"):
    try:
        import OpenGL as _gl

        _gl.ERROR_CHECKING = False
        _gl.ERROR_LOGGING = False
    except ImportError:          # no OpenGL: the views say so themselves
        pass
