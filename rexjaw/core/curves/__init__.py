"""Curve maths for the timeline and graph editor: channels, key edits, filters.

Pure Python and NumPy; no Qt. The UI in ``rexjaw.ui.curves`` drives these and
writes every change through ``rexjaw.api.Session`` so it can be undone.
"""
