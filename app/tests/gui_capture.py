"""Capture the real desktop widgets on the native Qt Windows backend (offscreen on Linux).
Input: the bundled CC BY 4.0 Pepper&Carrot samples. No credentials, models or downloads.
Run: python -I tests/gui_capture.py DEST/desktop.png [--viewer DEST/viewer.png]
"""
import argparse
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

APP = Path(__file__).resolve().parents[1]
SAMPLES = APP.parent / "samples" / "color"


def capture(root, dest, viewer):
    # The window shows paths relative to ~. Use an isolated home and don't read anyone's provider settings.
    os.environ.update(HOME=str(root), USERPROFILE=str(root), DBUS_SESSION_BUS_ADDRESS="unix:path=/nonexistent",
                      QT_QPA_PLATFORM="windows" if os.name == "nt" else "offscreen")
    sys.path.insert(0, str(APP))
    import gui

    gui.deepseek_key = lambda: False
    gui.provider = lambda: {"host": "api.deepseek.com"}
    app = gui.QtWidgets.QApplication(["s-translator"])
    assert app.platformName() == os.environ["QT_QPA_PLATFORM"], app.platformName()
    window = gui.Main(root / "state.json", root / "jobs")
    window.tell = lambda message: sys.exit(message)  # never leave CI waiting on a modal dialog
    window.resize(1152, 840)
    window.show()
    window.options.set({"offline": True, "about": "Pepper&Carrot by David Revoy"})
    inputs = []
    for n, title in ((31, "The Fight"), (37, "The Tears of the Phoenix")):
        folder = root / "Pepper & Carrot" / f"{n} · {title}"
        folder.mkdir(parents=True)
        for page in sorted((SAMPLES / "pages").glob(f"pc_e{n}p*.jpg")):
            shutil.copyfile(page, folder / page.name)
        inputs.append(str(folder))
    assert window.add_inputs(inputs) == 2
    window.select(window.chapters[-1])
    window.set_panel("pages")
    until = time.monotonic() + 30
    while True:
        app.processEvents()
        window.refresh_pages()
        window.update_covers()
        if (window.pages.count() == 3 and all(not window.pages.item(i).icon().isNull() for i in range(3))
                and all(row.cover_img is not None and not row.cover_img.isNull() for _, row in window.items.values())):
            break
        if time.monotonic() > until:
            raise TimeoutError("chapter covers and page thumbnails did not finish loading")
        time.sleep(0.02)

    def save(widget, path):
        app.processEvents()
        image = widget.grab().toImage()
        image.setText("Description", (SAMPLES / "LICENSE.txt").read_text(encoding="utf-8"))
        path.parent.mkdir(parents=True, exist_ok=True)
        assert not image.isNull() and image.save(str(path), "PNG"), path
        print(f"{app.platformName()} / {image.width()} x {image.height()} / {path.name}")

    save(window, dest)
    license_path = dest.parent / "LICENSE.txt"
    if not license_path.exists():
        shutil.copyfile(SAMPLES / "LICENSE.txt", license_path)
    if viewer:
        window.open_viewer(0)
        window.viewer.resize(1000, 1150)
        window.viewer.refresh()
        save(window.viewer, viewer)
    window.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("desktop", type=Path)
    parser.add_argument("--viewer", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="s-translator-desktop-") as home:
        capture(Path(home).resolve(), args.desktop, args.viewer)
