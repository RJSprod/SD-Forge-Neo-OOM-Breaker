"""Forge Neo VRAM Guard - dependency installer.

The extension deliberately has no third-party dependencies: it uses only the
standard library plus the ``torch``, ``gradio`` and Forge modules that Forge
Neo already provides. This file exists so the extension's layout matches
Forge's expectations, and so there is an obvious place to add a dependency if
one ever becomes necessary.

Nothing is installed here, and nothing is executed at import time.
"""
