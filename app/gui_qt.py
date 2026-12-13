"""The desktop app's Qt: PyQt6 (the venv's, from PyPI), else PySide6. QtDBus and QtSvg are None where the binding
has none."""
try:
    from PyQt6 import QtCore, QtGui, QtNetwork, QtWidgets
    from PyQt6.QtCore import Qt, pyqtSignal as Signal
    try:
        from PyQt6 import QtDBus
    except ImportError:
        QtDBus = None
    try:
        from PyQt6 import QtSvg
    except ImportError:
        QtSvg = None
except ImportError:
    from PySide6 import QtCore, QtGui, QtNetwork, QtWidgets
    from PySide6.QtCore import Qt, Signal
    try:
        from PySide6 import QtDBus
    except ImportError:
        QtDBus = None
    try:
        from PySide6 import QtSvg
    except ImportError:
        QtSvg = None

__all__ = ["Qt", "QtCore", "QtDBus", "QtGui", "QtNetwork", "QtSvg", "QtWidgets", "Signal"]
