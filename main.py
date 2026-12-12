"""Anime Cutout Studio — entry point.

    python main.py                 # empty window
    python main.py video.mp4       # open a video
    python main.py project.acsproj # open a project
"""
from __future__ import annotations

import logging
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config.settings import APP_DISPLAY_NAME, APP_NAME, APP_VERSION, AppSettings  # noqa: E402
from utils.logging_setup import setup_logging  # noqa: E402


def main() -> int:
    log_file = setup_logging()
    log = logging.getLogger("main")
    log.info("Запуск %s %s, лог: %s", APP_DISPLAY_NAME, APP_VERSION, log_file)

    try:
        from PySide6.QtWidgets import QApplication, QMessageBox
    except ImportError:
        msg = ("PySide6 не установлен.\nВыполните install.bat или:\n"
               "  python -m pip install -r requirements.txt")
        log.critical(msg)
        print(msg, file=sys.stderr)
        return 1

    from gui.main_window import MainWindow
    from gui.theme import apply_dark_theme

    app = QApplication(sys.argv)
    app.setApplicationName(APP_NAME)
    app.setApplicationDisplayName(APP_DISPLAY_NAME)
    app.setOrganizationName(APP_NAME)
    apply_dark_theme(app)

    previous_hook = sys.excepthook

    def gui_excepthook(exc_type, exc, tb):
        previous_hook(exc_type, exc, tb)  # logs it
        if issubclass(exc_type, KeyboardInterrupt):
            return
        details = "".join(traceback.format_exception(exc_type, exc, tb))[-2000:]
        box = QMessageBox(QMessageBox.Icon.Critical, "Непредвиденная ошибка",
                          f"{exc_type.__name__}: {exc}\n\nПодробности записаны в лог:\n{log_file}")
        box.setDetailedText(details)
        box.exec()

    sys.excepthook = gui_excepthook

    settings = AppSettings.load()
    win = MainWindow(settings)
    win.show()
    if len(sys.argv) > 1:
        win.open_path(sys.argv[1])
    code = app.exec()
    log.info("Завершение, код %s", code)
    return code


if __name__ == "__main__":
    sys.exit(main())
