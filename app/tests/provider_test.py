"""The DeepSeek provider set by the user: the API's address, key and model in the repo's .env
(chapters.provider / chapters.set_provider), read by translate.py the same way (provider_settings, ds_provider,
ds_endpoint); the desktop app's Provider window (offscreen); the web app showing only the host. Works on a .env in a
temporary folder, never the repo's own. No GPU, no network, a few seconds. Run from app/:
  .venv/bin/python -I tests/provider_test.py
"""
import contextlib
import json
import os
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

APP = Path(__file__).resolve().parents[1]
os.environ["QT_QPA_PLATFORM"] = "offscreen"
os.environ["DBUS_SESSION_BUS_ADDRESS"] = "unix:path=/nonexistent"  # (no taskbar progress, no notifications)
NAMES = ("DEEPSEEK_URL", "DEEPSEEK_API_KEY", "MODEL")
for k in NAMES:  # (the environment's own would win over the test's file)
    os.environ.pop(k, None)
sys.path.insert(0, str(APP / "tests"))
sys.path.insert(0, str(APP))
from private_file_check import private_to_owner  # noqa: E402
import chapters  # noqa: E402
import translate  # noqa: E402

fails = []
KEY, KEY2 = "sk-test-0123456789", "sk-test-other-98765"  # (stand-ins: no request is made)


def expect(name, ok):
    print(f"  {'ok  ' if ok else 'FAIL'} {name}")
    if not ok:
        fails.append(name)


def clean():
    for k in NAMES:
        os.environ.pop(k, None)
    translate.IN_USE.clear()


def used():
    """What this process would send its requests with, resolved afresh."""
    translate.IN_USE.clear()
    u = translate.ds_provider()
    return u["endpoint"], u["key"], u["model"]


def main():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        (tmp / "app").mkdir()
        chapters.ROOT = translate.ROOT = tmp / "app"  # (so .env is tmp/.env)
        env = tmp / ".env"
        p = chapters.provider()
        expect("no .env: DeepSeek's own API, deepseek-flash, no key",
               (p["host"], p["model"], p["key"]) == ("api.deepseek.com", "deepseek-flash", False))
        chapters.set_provider("https://host.example/v1/", KEY, "deepseek-v4-flash")
        p = chapters.provider()
        expect("saved: the address, the key and the model; the file readable only by its owner, no temporary file",
               (p["host"], p["model"], p["key"]) == ("host.example", "deepseek-v4-flash", True)
               and private_to_owner(env) and sorted(f.name for f in tmp.iterdir()) == [".env", "app"])
        expect("the key is never in what provider() gives", KEY not in json.dumps(p))
        expect("translate.py sends with the same: the endpoint, the key and the model",
               used() == ("https://host.example/v1/chat/completions", KEY, "deepseek-v4-flash"))
        clean()

        # one process keeps one provider: changed while a chapter runs, it is used from the next chapter
        translate.ds_provider()
        chapters.set_provider("https://other.example/v1", KEY2, "")
        u = translate.ds_provider()
        expect("changed while a chapter runs: its requests keep the address and the key they started with",
               (u["endpoint"], u["key"]) == ("https://host.example/v1/chat/completions", KEY))
        clean()  # (a new process: the chapter's own environment is gone with it)
        expect("...and the next process has the new ones together",
               used() == ("https://other.example/v1/chat/completions", KEY2, "deepseek-flash"))
        clean()

        # the environment against the file: the apps say what translate.py does
        env.write_text(f"DEEPSEEK_URL=https://file.example/v1\nDEEPSEEK_API_KEY={KEY}\nMODEL=file-model\n")
        for given, host, why in (("https://env.example/v1", "env.example", "a value in the environment wins"),
                                 ("", "file.example", "an empty one doesn't"),
                                 ("   ", "file.example", "nor a blank one")):
            clean()
            os.environ["DEEPSEEK_URL"] = given
            p = chapters.provider()
            expect(f"the environment against the file: {why}, the same for the apps and the requests",
                   p["host"] == host and used()[0] == f"https://{host}/v1/chat/completions")
        clean()
        env.write_text(f"DEEPSEEK_API_KEY=\nDEEPSEEK_API_KEY={KEY}\nMODEL=\n")
        translate.load_env()
        expect("an empty assignment sets nothing: the key after it is the key, an empty MODEL is deepseek-flash, "
               "for the apps, load_env and the requests alike",
               chapters.deepseek_key() and chapters.provider()["model"] == "deepseek-flash"
               and os.environ.get("DEEPSEEK_API_KEY") == KEY and "MODEL" not in os.environ
               and used()[1:] == (KEY, "deepseek-flash"))
        clean()
        env.write_text("DEEPSEEK_URL=https://h.example:8443/v1\n")
        expect("the host shown has its port, and nothing else of the address",
               chapters.provider()["host"] == "h.example:8443")

        env.write_text(f"# my notes\nOTHER=1\nexport DEEPSEEK_API_KEY='{KEY}'\nDEEPSEEK_URL=https://a.example\n"
                       "DEEPSEEK_URL=https://b.example\n# OLD_DEEPSEEK_API_KEY=old")
        chapters.set_provider("https://c.example/v1", None, "")
        lines = env.read_text(encoding="utf-8").splitlines()
        expect("another address, the key kept: the other lines and comments stay, the address once",
               lines == ["# my notes", "OTHER=1", f"export DEEPSEEK_API_KEY='{KEY}'", "DEEPSEEK_URL=https://c.example/v1",
                         "# OLD_DEEPSEEK_API_KEY=old"] and chapters.provider()["model"] == "deepseek-flash")
        chapters.set_provider("", None, "")
        expect("an empty address: DeepSeek's own again (the line goes)",
               "DEEPSEEK_URL" not in env.read_text(encoding="utf-8") and chapters.provider()["host"] == "api.deepseek.com")
        before = env.read_bytes()
        for args, why in ((("http://c.example/v1", None, ""), "an address that isn't https"),
                          (("https://", None, ""), "an address without a host"),
                          (("https://c.example/v1\nMODEL=x", None, ""), "an address of two lines"),
                          (("https://[::1/v1", None, ""), "an address that isn't a URL"),
                          (("https://c.example/v1?x=1", None, ""), "an address with a query"),
                          (("https://me:pw@c.example/v1", None, ""), "an address with a user"),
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
        # chmod(0) does not deny reads on Windows or for a POSIX superuser.
        chmod = os.name != "nt" and os.geteuid() != 0
        if chmod:
            os.chmod(env, 0)
        try:
            with contextlib.nullcontext() if chmod else patch.object(Path, "read_text", side_effect=PermissionError):
                chapters.set_provider("https://d.example/v1", None, "")
            err = None
        except OSError as e:
            err = e
        finally:
            if chmod:
                os.chmod(env, 0o600)
        expect("a .env that can't be read is never written over (its key and lines would be lost)",
               isinstance(err, PermissionError) and env.read_bytes() == before)
        env.write_bytes(before + b"NOTE=\xff\xfe\n")
        before = env.read_bytes()
        try:
            chapters.set_provider("https://d.example/v1", None, "")
            raised = False
        except ValueError:
            raised = True
        expect("...nor one that isn't UTF-8 text", raised and env.read_bytes() == before)
        env.write_bytes(before.replace(b"NOTE=\xff\xfe\n", b""))
        clean()

        # the desktop app's window
        from gui_qt import QtWidgets
        import gui_panels
        app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([sys.argv[0]])
        chapters.set_provider("https://host.example/v1", KEY, "deepseek-v4-flash")
        opts = gui_panels.Options()
        opts.set(chapters.DEFAULT_OPTS)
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
               "Not saved" in w.status.text() and "host.example/v1" in env.read_text(encoding="utf-8")
               and "http://host" not in env.read_text(encoding="utf-8"))
        w.url.setText("https://other.example/v1")
        w.save()
        app.processEvents()
        expect("desktop: saved with the key kept (its field left empty); the settings follow",
               chapters.provider()["host"] == "other.example" and f"DEEPSEEK_API_KEY={KEY}" in env.read_text(encoding="utf-8")
               and private_to_owner(env)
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
