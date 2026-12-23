"""Entry point for the GN7 Camera Intrinsic Parameter Reader & Converter UI."""

from __future__ import annotations

import sys

from PyQt6.QtGui import QColor, QFont, QPalette
from PyQt6.QtWidgets import QApplication

from main_window import MainWindow


def apply_light_theme(app: QApplication) -> None:
    """Force a clean, high-contrast Light palette regardless of OS Dark Mode."""
    app.setStyle("Fusion")

    pal = QPalette()
    window_bg = QColor("#F1F5F9")
    surface_bg = QColor("#FFFFFF")
    alt_bg = QColor("#F8FAFC")
    text_fg = QColor("#0F172A")
    muted_fg = QColor("#94A3B8")
    btn_bg = QColor("#F8FAFC")
    highlight_bg = QColor("#DBEAFE")

    for group in (QPalette.ColorGroup.Active, QPalette.ColorGroup.Inactive):
        pal.setColor(group, QPalette.ColorRole.Window, window_bg)
        pal.setColor(group, QPalette.ColorRole.WindowText, text_fg)
        pal.setColor(group, QPalette.ColorRole.Base, surface_bg)
        pal.setColor(group, QPalette.ColorRole.AlternateBase, alt_bg)
        pal.setColor(group, QPalette.ColorRole.ToolTipBase, text_fg)
        pal.setColor(group, QPalette.ColorRole.ToolTipText, surface_bg)
        pal.setColor(group, QPalette.ColorRole.Text, text_fg)
        pal.setColor(group, QPalette.ColorRole.Button, btn_bg)
        pal.setColor(group, QPalette.ColorRole.ButtonText, text_fg)
        pal.setColor(group, QPalette.ColorRole.BrightText, surface_bg)
        pal.setColor(group, QPalette.ColorRole.Link, QColor("#2563EB"))
        pal.setColor(group, QPalette.ColorRole.Highlight, highlight_bg)
        pal.setColor(group, QPalette.ColorRole.HighlightedText, text_fg)
        pal.setColor(group, QPalette.ColorRole.PlaceholderText, muted_fg)

    pal.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.WindowText, muted_fg)
    pal.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.Text, muted_fg)
    pal.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.ButtonText, muted_fg)
    pal.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.Base, alt_bg)
    pal.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.Button, QColor("#F1F5F9"))

    app.setPalette(pal)

    default_font = QFont("Malgun Gothic", 9)
    app.setFont(default_font)


def main() -> int:
    app = QApplication(sys.argv)
    apply_light_theme(app)

    window = MainWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
