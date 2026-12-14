"""The DeepSeek provider set by the user: the API's address, key and model in the repo's .env
(chapters.provider / chapters.set_provider), as translate.py then reads them (load_env, ds_endpoint); the desktop
app's Provider window (offscreen); the web app showing only the host. Works on a .env in a temporary folder, never
the repo's own. No GPU, no network, a few seconds. Run from app/:
  .venv/bin/python -I tests/provider_test.py
"""
import json
import os
import sys
import tempfile
from pathlib import Path

APP = Path(__file__).resolve().parents[1]
os.environ["QT_QPA_PLATFORM"] = "offscreen"
os.environ["DBUS_SESSION_BUS_ADDRESS"] = "unix:path=/nonexistent"  # (no taskbar progress, no notifications)
for k in ("DEEPSEEK_URL", "DEEPSEEK_API_KEY", "MODEL"):  # (the environment's own would win over the test's file)
    os.environ.pop(k, None)
sys.path.insert(0, str(APP))
import chapters  # noqa: E402
import translate  # noqa: E402

fails = []
KEY = "sk-test-0123456789"  # (a stand-in: no request is made)


def expect(name, ok):
    print(f"  {'ok  ' if ok else 'FAIL'} {name}")
    if not ok:
        fails.append(name)


def main():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        (tmp / "app").mkdir()
        chapters.ROOT = translate.ROOT = tmp / "app"  # (so .env is tmp/.env)
        env = tmp / ".env"
        p = chapters.provider()
        expect("no .env: DeepSeek's own API, deepseek-flash, no key",
               (p["url"], p["host"], p["model"], p["key"]) == ("https://api.deepseek.com", "api.deepseek.com",
                                                               "deepseek-flash", False))
        chapters.set_provider("https://host.example/v1/", KEY, "deepseek-v4-flash")
        p = chapters.provider()
        expect("saved: the address, the key and the model; the file readable only by its owner",
               (p["host"], p["model"], p["key"]) == ("host.example", "deepseek-v4-flash", True)
               and env.stat().st_mode & 0o777 == 0o600 and not (tmp / ".env.tmp").exists())
        expect("the key is never in what provider() gives", KEY not in json.dumps(p))
        for k in ("DEEPSEEK_URL", "DEEPSEEK_API_KEY", "MODEL"):
            os.environ.pop(k, None)
        translate.load_env()
        expect("translate.py reads the same: the endpoint, the key and the model",
               translate.ds_endpoint() == "https://host.example/v1/chat/completions"
               and os.environ.get("DEEPSEEK_API_KEY") == KEY and os.environ.get("MODEL") == "deepseek-v4-flash")
        for k in ("DEEPSEEK_URL", "DEEPSEEK_API_KEY", "MODEL"):
            os.environ.pop(k, None)

        env.write_text(f"# my notes\nOTHER=1\nexport DEEPSEEK_API_KEY='{KEY}'\nDEEPSEEK_URL=https://a.example\n"
                       "DEEPSEEK_URL=https://b.example\n# OLD_DEEPSEEK_API_KEY=old\n")
        chapters.set_provider("https://c.example/v1", None, "")
        lines = env.read_text().splitlines()
        expect("another address, the key kept: the other lines and comments stay, the address once",
               lines == ["# my notes", "OTHER=1", f"export DEEPSEEK_API_KEY='{KEY}'", "DEEPSEEK_URL=https://c.example/v1",
                         "# OLD_DEEPSEEK_API_KEY=old"] and chapters.provider()["model"] == "deepseek-flash")
        chapters.set_provider("", None, "")
        expect("an empty address: DeepSeek's own again (the line goes)",
               "DEEPSEEK_URL" not in env.read_text() and chapters.provider()["host"] == "api.deepseek.com")
        before = env.read_bytes()
        for args, why in ((("http://c.example/v1", None, ""), "an address that isn't https"),
                          (("https://", None, ""), "an address without a host"),
                          (("", "two words", ""), "a key with a space"),
                          (("", "line\nbreak", ""), "a key of two lines"),
                          (("", "  ", ""), "a blank key"),
                          (("", None, "deepseek flash"), "a model with a space")):
            try:
                chapters.set_provider(*args)
                raised = False
            except ValueError:
                raised = True
            expect(f"refused: {why}, the file as it was", raised and env.read_bytes() == before)
        os.environ["DEEPSEEK_URL"] = "https://env.example"
        p = chapters.provider()
        expect("an address in the environment wins over the file, and is said",
               p["host"] == "env.example" and p["from_env"] == ["DEEPSEEK_URL"])
        os.environ.pop("DEEPSEEK_URL")

        # the desktop app's window
        from gui_qt import QtWidgets
        import gui_panels
        app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([sys.argv[0]])
        chapters.set_provider("https://host.example/v1", KEY, "deepseek-v4-flash")
        opts = gui_panels.Options()
        opts._changed()
        expect("desktop: the settings say which provider", opts.provider_b.text() == "Provider: host.example · change")
        opts.open_provider()
        w = opts.provider_w
        app.processEvents()
        expect("desktop: the window shows the address and model, never the key",
               w.url.text() == "https://host.example/v1" and w.model.text() == "deepseek-v4-flash" and w.key.text() == ""
               and "keep" in w.key.placeholderText())
        w.url.setText("http://host.example/v1")
        w.save()
        expect("desktop: a plain-http address is not saved, and says why",
               "Not saved" in w.status.text() and "host.example/v1" in env.read_text()
               and "http://host" not in env.read_text())
        w.url.setText("https://other.example/v1")
        w.save()
        app.processEvents()
        expect("desktop: saved with the key kept (its field left empty); the settings follow",
               chapters.provider()["host"] == "other.example" and f"DEEPSEEK_API_KEY={KEY}" in env.read_text()
               and opts.provider_b.text() == "Provider: other.example · change" and not w.isVisible())

        # the web app: the host, never the key
        import web
        lib = web.Library(tmp / "web", tmp / "jobs")
        try:
            view = lib.view()
            expect("web: the settings get the provider's host, never the key",
                   view["provider"] == "other.example" and view["key"] is True and KEY not in json.dumps(view))
        finally:
            lib.quitting = True
            lib.shutdown()
    print("provider test:", "FAILED: " + "; ".join(fails) if fails else "all passed")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
