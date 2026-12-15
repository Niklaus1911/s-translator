"""Generate a hash-pinned desktop-only CI subset from the product lock, not a second requirements list."""
from pathlib import Path
import tomllib

if __name__ == "__main__":
    needed = {"pillow", "pyphen", "fonttools", "numpy", "opencv-python-headless", "pyqt6", "pyqt6-sip", "pyqt6-qt6"}
    lock = Path(__file__).resolve().parents[1] / "uv.lock"
    with lock.open("rb") as f:
        for p in tomllib.load(f)["package"]:
            if p["name"] in needed:
                print(p["name"] + "==" + p["version"], *("--hash=" + w["hash"] for w in p["wheels"]))
                needed.remove(p["name"])
    if needed:
        raise SystemExit(f"Missing desktop packages in uv.lock: {sorted(needed)}")
