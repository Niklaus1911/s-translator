"""The web app's page in a real browser, without the GPU: headless Firefox, driven over its Marionette port (a few
lines of standard library, nothing to install), opens the app served by web.py with tests/fake_pipeline.py behind
it, the size of a phone (390 x 844 at 2x, dark) and then of a desktop window (1280 x 800, light).

Checks, with real clicks (a button under another element fails the click): signing in (a wrong code, the address
with the code in it), the empty list, uploading a CBZ and page images through the file pickers, the settings sheet,
a names glossary made in the browser, Translate with the progress on the row and the strip, a chapter's pages
updating live, Stop and Resume, the page viewer (versions, the next page by a tap, a swipe and a key, the page
alone), the chapter's menu and messages, adding from the PC's folders, removing an upload (its question), the
phone's Back closing a sheet, and no script error on the way. With a finished job of samples/color/pages (as
tests/edit_test.py needs: a job folder as the argument, or one under app/out/): Edit text, a balloon picked on the
page, a draft that survives a reload, Letter again, Back to the machine translation. Screenshots go to
app/out/web/. About 40 seconds.

Needs Firefox (any recent one, from the distro); without it it says SKIPPED and exits 77.

Run from app/ with the venv:   .venv/bin/python -I tests/web_ui_test.py [FINISHED_JOB]
It takes the GPU lock (~/s-translator-jobs/gpu.lock) as a real job does: don't run it beside one."""
import base64
import json
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
import zipfile
from pathlib import Path

APP = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(APP))
sys.path.insert(0, str(APP / "tests"))
import cli  # noqa: E402
import web  # noqa: E402
from web_test import DEMO, N, demo_cbz, find_job  # noqa: E402  (it points cli.py at the stand-in pipeline)

os.environ["FAKE_S"] = str(0.3 * 9 / N)  # (as long a chapter as the 9-page one these waits were made for)

SHOTS = APP / "out" / "web"
TMP = SHOTS / "ui_tmp"
ELEMENT = "element-6066-11e4-a52e-4f735466cecf"
PREFS = {  # a quiet Firefox: nothing of its own on the network, no first-run pages
    "marionette.port": None, "browser.shell.checkDefaultBrowser": False, "browser.aboutwelcome.enabled": False,
    "browser.startup.homepage_override.mstone": "ignore", "startup.homepage_welcome_url": "about:blank",
    "datareporting.policy.dataSubmissionEnabled": False, "datareporting.healthreport.uploadEnabled": False,
    "toolkit.telemetry.enabled": False, "toolkit.telemetry.unified": False, "app.update.auto": False,
    "app.normandy.enabled": False, "app.shield.optoutstudies.enabled": False, "extensions.update.enabled": False,
    "network.captive-portal-service.enabled": False, "network.connectivity-service.enabled": False,
    "browser.safebrowsing.malware.enabled": False, "browser.safebrowsing.phishing.enabled": False,
    "browser.safebrowsing.downloads.enabled": False, "services.settings.server": "http://127.0.0.1:9/",
    "browser.newtabpage.enabled": False, "browser.search.update": False, "network.prefetch-next": False,
    "network.dns.disablePrefetch": True, "media.gmp-manager.url": "http://127.0.0.1:9/",
    "dom.w3c_touch_events.enabled": 1, "ui.prefersReducedMotion": 1, "browser.tabs.warnOnClose": False,
    "browser.zoom.siteSpecific": False}
MIN_WIDTH = 500  # Firefox's window is never narrower (CSS pixels): a phone's width comes from zooming the page 4:3


class StaleElementError(RuntimeError):
    """This element changed between lookup and the browser command."""


class Firefox:
    """A headless Firefox whose page is width x height CSS pixels, and its Marionette connection."""
    def __init__(self, exe, profile, width, height, scale=1, dark=False):
        zoom = 4 / 3 if width < MIN_WIDTH else 1  # (4:3 on 1.5 device pixels a pixel: 2 after the zoom, exactly)
        s = socket.socket()
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
        s.close()
        profile.mkdir(parents=True)
        prefs = {**PREFS, "marionette.port": port, "layout.css.devPixelsPerPx": str(scale / zoom),
                 "layout.css.prefers-color-scheme.content-override": 0 if dark else 1}
        (profile / "user.js").write_text("".join(f"user_pref({json.dumps(k)}, {json.dumps(v)});\n" for k, v in prefs.items()))
        env = {**os.environ, "MOZ_HEADLESS": "1", "MOZ_HEADLESS_WIDTH": str(width * scale),
               "MOZ_HEADLESS_HEIGHT": str(height * scale), "DBUS_SESSION_BUS_ADDRESS": "unix:path=/nonexistent",
               "MOZ_REMOTE_ALLOW_SYSTEM_ACCESS": "1"}  # (to zoom the page: this Firefox is the test's own)
        self.proc = subprocess.Popen([exe, "--headless", "--kiosk", "--no-remote", "--profile", str(profile),
                                      "--marionette", "about:blank"], env=env, stdout=subprocess.DEVNULL,
                                     stderr=subprocess.DEVNULL)
        end = time.time() + 60
        while True:
            try:
                self.sock = socket.create_connection(("127.0.0.1", port), timeout=120)
                break
            except OSError:
                if time.time() > end or self.proc.poll() is not None:
                    raise RuntimeError("Firefox didn't open its Marionette port")
                time.sleep(0.2)
        self.buf, self.n = b"", 0
        try:
            self.read()  # (its greeting)
            self.cmd("WebDriver:NewSession", {})
            if zoom > 1:
                self.cmd("Marionette:SetContext", {"value": "chrome"})
                self.js("ZoomManager.setZoomForBrowser(gBrowser.selectedBrowser, arguments[0])", zoom)
                self.cmd("Marionette:SetContext", {"value": "content"})
            got = self.js("return [innerWidth, innerHeight, devicePixelRatio]")
            assert got == [width, height, scale], f"the page is {got}, not {[width, height, scale]}"
        except BaseException:
            self.close()
            raise

    def read(self):
        while b":" not in self.buf:
            self.buf += self.sock.recv(65536)
        size, _, self.buf = self.buf.partition(b":")
        while len(self.buf) < int(size):
            self.buf += self.sock.recv(1 << 20)
        msg, self.buf = self.buf[:int(size)], self.buf[int(size):]
        return json.loads(msg)

    def cmd(self, name, params):
        self.n += 1
        data = json.dumps([0, self.n, name, params]).encode()
        self.sock.sendall(str(len(data)).encode() + b":" + data)
        _, _, err, result = self.read()
        if err:
            kind = StaleElementError if err.get("error") == "stale element reference" else RuntimeError
            raise kind(f"{name}: {err.get('message', err)}")
        return result.get("value") if isinstance(result, dict) and "value" in result else result

    def go(self, url):
        self.cmd("WebDriver:Navigate", {"url": url})

    def js(self, script, *args):
        return self.cmd("WebDriver:ExecuteScript", {"script": script, "args": list(args)})

    def find(self, css, text=None):
        """A shown element by its CSS selector (and its text, when given), or None."""
        return self.js("""const [css, text] = arguments;
            return [...document.querySelectorAll(css)].find(e => e.getClientRects().length
                && (text === null || e.textContent.trim() === text)) || null;""", css, text)

    def click(self, css, text=None):
        """A real click on a shown element: it fails when something else covers it."""
        def click_current():
            el = self.find(css, text)
            if el is None:
                return False
            try:
                self.cmd("WebDriver:ElementClick", {"id": el[ELEMENT]})
            except StaleElementError:
                return False  # a redraw replaced the old node before the click
            return True

        wait(f"{css} {text or ''} to click", click_current, 20)

    def type(self, css, text, clear=True):
        el = wait(f"{css} to type in", lambda: self.find(css), 20)
        if clear:
            self.cmd("WebDriver:ElementClear", {"id": el[ELEMENT]})
        self.cmd("WebDriver:ElementSendKeys", {"id": el[ELEMENT], "text": text})

    def files(self, css, paths):
        """Choose files in a (hidden) file picker."""
        el = self.js("return document.querySelector(arguments[0])", css)
        self.cmd("WebDriver:ElementSendKeys", {"id": el[ELEMENT], "text": "\n".join(map(str, paths))})

    def text(self, css):
        return self.js("""const e = [...document.querySelectorAll(arguments[0])].find(e => e.getClientRects().length);
            return e ? e.textContent : null;""", css)

    def texts(self, css):
        return self.js("""return [...document.querySelectorAll(arguments[0])].filter(e => e.getClientRects().length)
            .map(e => e.textContent)""", css)

    def shot(self, name):
        (SHOTS / f"{name}.png").write_bytes(base64.b64decode(self.cmd("WebDriver:TakeScreenshot", {"full": False})))

    def close(self):
        try:
            self.cmd("Marionette:Quit", {"flags": ["eForceQuit"]})
        except (RuntimeError, OSError, ValueError):
            pass
        try:
            self.proc.wait(15)
        except subprocess.TimeoutExpired:
            self.proc.kill()


def wait(what, pred, timeout=90):
    end = time.time() + timeout
    while True:
        got = pred()
        if got:
            return got
        if time.time() > end:
            raise AssertionError(f"timed out waiting for: {what}")
        time.sleep(0.1)


def watch_errors(fx):
    """Script errors from now on are kept on the page (the test ends with none)."""
    fx.js("""const keep = t => document.documentElement.dataset.errors = (document.documentElement.dataset.errors || "") + t + "\\n";
        window.addEventListener("error", e => keep(e.message));
        window.addEventListener("unhandledrejection", e => keep(String(e.reason)));""")


def errors(fx):
    return fx.js("return document.documentElement.dataset.errors || ''")


def main(argv):
    exe = shutil.which("firefox")
    if exe is None:
        print("web_ui_test: SKIPPED, nothing was checked: no firefox on the PATH")
        return 77
    shutil.rmtree(TMP, ignore_errors=True)
    home, jobs, pc = TMP / "home", TMP / "jobs", TMP / "pc"
    (pc / "series").mkdir(parents=True)
    shutil.copytree(DEMO, pc / "series" / "ch7")
    demo_cbz(pc / "series" / "ch8.cbz")
    ch1 = demo_cbz(TMP / "ch1.cbz")
    src = Path(argv[0]).resolve() if argv else find_job()
    if src is not None:  # a finished job of the demo chapter, for Edit text (the stand-in letters nothing)
        shutil.copytree(DEMO, pc / "full")
        job = jobs / f"job-{cli.sha256_of([pc / 'full'])[:12]}-fast"
        assert json.loads((src / "job.json").read_text())["sha256"] == cli.sha256_of([pc / "full"]), src
        shutil.copytree(src, job)
        with zipfile.ZipFile(pc / "full.en.cbz", "w", zipfile.ZIP_STORED) as z:
            for p in json.loads((job / "job.json").read_text())["pages"]:
                f = next((job / "final").glob(p["stem"] + ".*"))
                z.write(f, str(Path(p["name"]).with_suffix(f.suffix)))
        shutil.rmtree(pc / "series" / "ch7")  # (the same pages: it would share the job folder)
    web.deepseek_key = lambda: True  # the test doesn't depend on the repo's .env (the stand-in translates nothing)
    server, lib, access = web.serve(home, jobs, "127.0.0.1", 0, [pc])
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_address[1]}"
    fx = Firefox(exe, TMP / "profile-phone", 390, 844, scale=2, dark=True)
    try:
        phone(fx, url, lib, access, ch1, src is not None)
        fx.close()
        fx = Firefox(exe, TMP / "profile-desktop", 1280, 800)
        desktop(fx, url, access, lib if src is not None else None)
    finally:
        fx.close()
        lib.quitting = True
        lib.shutdown()
        server.shutdown()
    shutil.rmtree(TMP)
    print(f"web_ui_test: all checks passed; screenshots in {SHOTS}"
          + ("" if src is not None else "\nweb_ui_test: Edit text NOT checked: no finished job of samples/color/pages "
             "(see tests/edit_test.py)"))
    return 0


def phone(fx, url, lib, access, ch1, edit):
    fx_tmp = ch1.parent
    # --- signing in: a wrong code, then the address the PC shows (the code in it)
    fx.go(url)
    wait("the sign-in screen", lambda: fx.find(".login input"))
    fx.shot("phone-0-sign-in")
    fx.type(".login input", "aaaaaaaa")
    assert fx.js("return document.querySelector('.login input').value") == "AAAA-AAAA"
    fx.click(".login button", "Open")
    wait("the wrong code said", lambda: fx.text(".login .box") == "That isn't the code")
    access.fails = 0
    fx.go(f"{url}/#code={access.shown}")
    wait("the empty list", lambda: fx.find(".empty h2", "Add chapters") and not fx.find(".login"))
    watch_errors(fx)
    assert fx.js("return location.hash") == ""  # (the code left the address)
    assert not fx.find(".side") and not fx.find(".dock")  # (the settings are a sheet here; nothing to translate yet)
    fx.shot("phone-1-empty")

    # --- uploads through the file pickers: a CBZ, then three page images as one chapter
    fx.click(".empty button", "Add chapters")
    wait("the Add sheet", lambda: len(fx.texts(".sheet .choice b")) == 3)
    assert fx.texts(".sheet .choice b") == ["CBZ or ZIP files", "Page images", "From the PC"]
    fx.shot("phone-2-add")
    fx.files(".sheet input[type=file]:not([accept])", [ch1])
    wait("the uploaded chapter", lambda: fx.texts(".card .name") == ["ch1.cbz"])
    wait("its toast", lambda: any("1 chapter added" in t for t in fx.texts(".toast")))
    assert not fx.find(".sheet") and fx.texts(".card .badge") == ["○Waiting"], fx.texts(".card .badge")
    wait("its cover", lambda: fx.js("const i = document.querySelector('.card .cover'); return i.naturalWidth > 0"))
    fx.click(".top button", "Add")
    wait("the Add sheet", lambda: fx.find(".sheet .choice"))
    fx.files(".sheet input[type=file][accept='image/*']", sorted(DEMO.iterdir())[:3])
    wait("the name question", lambda: fx.find(".sheet h2", "3 pages: one chapter"))
    fx.type(".sheet input[type=text]", "My pages")
    fx.click(".sheet footer button", "Upload")
    wait("both chapters", lambda: fx.texts(".card .name") == ["ch1.cbz", "My pages"])
    assert fx.text(".dock .status") == "2 chapters waiting · press Translate", fx.text(".dock .status")

    # a file over the limit is refused before a byte is sent; a CBZ that isn't one is said so after
    huge, fake = fx_tmp / "huge.cbz", fx_tmp / "fake.cbz"
    with open(huge, "wb") as f:
        f.truncate(3001 * 2**20)  # (a hole: no disk used)
    fake.write_text("not a ZIP")
    for path, what in ((huge, "huge.cbz: over 3000 MB"), (fake, "fake.cbz: not a readable CBZ/ZIP")):
        fx.click(".top button", "Add")
        wait("the Add sheet", lambda: fx.find(".sheet .choice"))
        fx.files(".sheet input[type=file]:not([accept])", [path])
        wait(what, lambda: any(what in t for t in fx.texts(".toast")))
        wait("no sheet left", lambda: not fx.find(".sheet"))
    assert fx.texts(".card .name") == ["ch1.cbz", "My pages"] and len(list(lib.uploads.iterdir())) == 2, list(lib.uploads.iterdir())
    huge.unlink()

    # --- the settings, in a sheet on a phone; the phone's Back closes it
    fx.click(".top button[aria-label=Settings]")
    wait("the settings", lambda: fx.find(".sheet .settings"))
    fx.click(".sheet .tile b", "Quality")
    wait("Quality on the chapters", lambda: fx.texts(".card .chips")[0].startswith("Quality"))
    assert fx.js("return document.querySelector('.tile:nth-child(2)').getAttribute('aria-pressed')") == "true"
    fx.shot("phone-3-settings")
    fx.click(".sheet .tile b", "Fast")
    wait("Fast again", lambda: fx.texts(".card .chips")[0].startswith("Fast"))
    pick = "const s = document.querySelector('.settings select.target'); s.value = '%s'; s.dispatchEvent(new Event('change'))"
    fx.js(pick % "fr")  # (another language: its chip, and the note that the glossary is English only)
    wait("Into French on the chapters", lambda: lib.options["target"] == "fr" and "Into French" in fx.texts(".card .chips")[0])
    assert "only for English" in fx.text(".settings .target-note")
    fx.js(pick % "en")
    wait("English again", lambda: lib.options["target"] == "en" and "Into" not in fx.texts(".card .chips")[0])
    fx.type(".settings input[type=text]", "a witch and her cat")
    wait("the line about the series", lambda: lib.options["about"] == "a witch and her cat")
    fx.js("history.back()")
    wait("the sheet closed", lambda: not fx.find(".sheet"))
    assert not fx.find(".settings") and "About the series" in fx.texts(".card .chips")[0]

    # --- a names glossary made in the browser
    fx.click(".top button[aria-label=Settings]")
    fx.click(".settings button[aria-label^='Change this glossary']")
    wait("the glossary sheet", lambda: fx.find(".sheet h2", "A new names glossary"))
    top = "#modals .veil:last-child "  # (the sheet on top: the settings' sheet is under it)
    fx.type(top + ".field input", "Pepper")
    fx.type(top + ".pairs input:nth-child(1)", "小辣椒")
    fx.type(top + ".pairs input:nth-child(2)", "Pepper")
    fx.shot("phone-3b-glossary")
    fx.click(top + "footer button", "Save")
    wait("the glossary in use", lambda: lib.options["names"].endswith("/glossaries/Pepper.json"))
    assert json.loads(Path(lib.options["names"]).read_text()) == {"小辣椒": "Pepper"}
    wait("it is chosen", lambda: fx.js("return document.querySelector('.settings .names select').value") == "own/Pepper")
    assert "Names glossary" in fx.js("return document.querySelector('.card .chips').textContent")
    fx.click(".settings button[aria-label^='Change this glossary']")  # the same sheet changes it, or deletes it
    wait("the glossary's own sheet", lambda: fx.find(".sheet h2", "Names: Pepper"))
    assert fx.js(f"return document.querySelector('{top} .pairs input').value") == "小辣椒"
    fx.click(top + "footer button", "Delete")
    wait("no glossary again", lambda: lib.options["names"] == "" and not list(lib.own_names.iterdir()))
    wait("None is chosen", lambda: fx.js("return document.querySelector('.settings .names select').value") == "")
    fx.click(".sheet footer button", "Done")
    wait("the settings closed", lambda: not fx.find(".sheet"))

    # --- Translate: the progress on the row, on the strip and in the title; the chapter's pages, live
    fx.click(".dock button", "Translate")
    wait("ch1 running", lambda: (fx.text(".card.current .badge") or "").startswith("●Translating · "))
    wait("the steps on its row", lambda: fx.find(".card.current .meter"))
    assert fx.texts(".card.current .meter span")[0].startswith("Read") and fx.find(".strip")
    assert fx.js("return document.title").endswith("% · ch1.cbz — s-translator"), fx.js("return document.title")
    assert fx.find(".dock button", "Stop") and not fx.find(".dock button", "Translate")
    fx.shot("phone-4-running")
    fx.click(".card.current .name")
    wait("the pages, live", lambda: len(fx.texts(".page")) == N and fx.find(".page.working"))
    wait("an erased page's thumbnail", lambda: fx.js(
        "return [...document.querySelectorAll('.page.erased img')].some(i => i.naturalWidth > 0)"))
    assert fx.js("return location.hash").startswith("#/c/") and fx.find(".tab[aria-pressed=true]", "Pages")
    fx.shot("phone-5-pages-live")

    # --- Stop and Resume, from the chapter's own screen
    fx.click(".screen header button", "Stop")
    wait("stopped", lambda: fx.text(".screen header .badge").startswith("●Stopped"))
    wait("no page in work any more", lambda: not fx.find(".page.working"))
    assert lib.chapters[0].state == "stopped"
    fx.click(".screen header button", "Resume")
    wait("both chapters done", lambda: [c.state for c in lib.chapters] == ["done", "done"], 120)
    wait("all pages translated", lambda: fx.texts(".page i") == ["translated"] * N)
    fx.click(".tab", "Messages")
    wait("the messages", lambda: "resuming where it stopped" in (fx.text(".log") or ""))
    fx.click(".screen .link", "Full log")
    wait("the full log", lambda: "pages in" in (fx.text(".log") or ""))
    fx.click(".tab", "Pages")

    # --- the page viewer: versions, the next page by a tap, a swipe and a key, the page alone
    fx.click(".screen header button", "Read")
    wait("the viewer", lambda: fx.text(".viewer .where") == f"Page 1 of {N}")
    wait("its page", lambda: fx.js("const i = document.querySelector('.sheetpage img'); return !!i && i.naturalWidth > 0"))
    box, stage = fx.js("""const r = e => { const q = document.querySelector(e).getBoundingClientRect();
        return [q.left, q.top, q.right, q.bottom]; }; return [r('.sheetpage'), r('.stage')]""")
    assert stage[0] <= box[0] and box[2] <= stage[2] and stage[1] <= box[1] and box[3] <= stage[3], (box, stage)
    assert box[2] - box[0] > 300, box  # (as large as the phone allows)
    assert fx.find(".viewer .seg button[aria-pressed=true]", "Translated")
    assert "/view/1/translated" in fx.js("return document.querySelector('.sheetpage img').src")
    fx.shot("phone-6-viewer")
    fx.click(".viewer .seg button", "Original")
    wait("the original", lambda: "/view/1/original" in fx.js("return document.querySelector('.sheetpage img').src"))

    def tap(fraction):
        fx.js("""const s = document.querySelector('.stage'), r = s.getBoundingClientRect();
            s.dispatchEvent(new MouseEvent('click', {bubbles: true, clientX: r.left + r.width * arguments[0],
                                                     clientY: r.top + r.height / 2}));""", fraction)
    tap(0.9)
    wait("page 2 by a tap", lambda: fx.text(".viewer .where") == f"Page 2 of {N}")
    assert fx.find(".viewer .seg button[aria-pressed=true]", "Original")  # (the version chosen stays chosen)
    fx.js("""const s = document.querySelector('.stage'), at = x => new Touch({identifier: 1, target: s, clientX: x, clientY: 300});
        s.dispatchEvent(new TouchEvent('touchstart', {bubbles: true, touches: [at(300)], changedTouches: [at(300)]}));
        s.dispatchEvent(new TouchEvent('touchend', {bubbles: true, touches: [], changedTouches: [at(80)]}));""")
    wait("page 3 by a swipe", lambda: fx.text(".viewer .where") == f"Page 3 of {N}")
    fx.js("document.dispatchEvent(new KeyboardEvent('keydown', {key: 'ArrowLeft', bubbles: true}))")
    wait("page 2 by a key", lambda: fx.text(".viewer .where") == f"Page 2 of {N}")
    assert fx.js("return location.hash").endswith("/p/2")
    tap(0.5)
    wait("the page alone", lambda: not fx.find(".viewer > header") and not fx.find(".viewer > footer"))
    tap(0.5)
    wait("its bars again", lambda: fx.find(".viewer > header"))
    fx.click(".viewer header button[aria-label='Back to the pages']")
    wait("the pages again", lambda: fx.find(".pages") and not fx.find(".viewer"))
    fx.click(".screen header button[aria-label='Back to the list']")
    wait("the list again", lambda: not fx.find(".screen") and fx.js("return location.hash") in ("", "#/"))
    wait("the list as it is now", lambda: fx.text(".head .summary") == "2 done")
    assert fx.js("return document.querySelector('.card a.iconbtn').getAttribute('href')").endswith("/download")
    fx.shot("phone-7-done")

    # --- a chapter's menu; from the PC's folders; removing an upload asks first
    fx.click(".card:nth-child(2) button[aria-label=More]")
    wait("the menu", lambda: fx.texts(".menu button") == ["Pages", "Messages", "Translate again", "Move up", "Move down",
                                                           "Use the current settings", "Remove"])
    assert fx.js("return document.querySelector('.menu button:nth-of-type(5)').disabled")  # (Move down: it is the last)
    fx.shot("phone-8-menu")
    fx.click(".menu button", "Move up")
    wait("moved up", lambda: fx.texts(".card .name") == ["My pages", "ch1.cbz"])
    fx.click(".top button", "Add")
    fx.click(".sheet .choice b", "From the PC")
    wait("the PC's folder", lambda: fx.find(".rowitem .open", None) and "series" in "".join(fx.texts(".rowitem")))
    fx.click(".rowitem .open", "series")
    wait("its chapters", lambda: any("ch8.cbz" in t for t in fx.texts(".rowitem")))
    fx.shot("phone-9-from-the-pc")
    fx.js("""const row = [...document.querySelectorAll('.rowitem')].find(r => r.textContent.includes('ch8.cbz'));
        row.querySelector('input').click();""")
    fx.click(".sheet footer button", "Add 1 chapter")
    wait("the PC's chapter", lambda: fx.texts(".card .name") == ["My pages", "ch1.cbz", "ch8.cbz"])
    assert fx.texts(".card .where")[-1].endswith("/pc/series/ch8.en.cbz") and len(fx.texts(".card .where")) == 1
    fx.click(".card:nth-child(1) button[aria-label=More]")
    fx.click(".menu button", "Remove")
    wait("the question", lambda: fx.find(".dialog h2", "Remove My pages?"))
    assert "uploaded from a browser" in fx.text(".dialog p") and "Download the translation first" in fx.text(".dialog p")
    fx.click(".dialog button", "Cancel")
    wait("still there", lambda: not fx.find(".dialog") and len(lib.chapters) == 3)
    fx.click(".card:nth-child(1) button[aria-label=More]")
    fx.click(".menu button", "Remove")
    fx.click(".dialog button", "Remove")
    wait("removed", lambda: fx.texts(".card .name") == ["ch1.cbz", "ch8.cbz"])
    assert not list((lib.uploads).glob("*/My pages*"))

    fx.click(".head .link", "Clear finished")  # an upload's files would go with it: it asks first
    wait("the question", lambda: fx.find(".dialog h2", "Clear the finished chapters?"))
    assert "1 finished chapter leaves the list." in fx.texts(".dialog p")[0] and "uploaded from a browser" in fx.texts(".dialog p")[1]
    fx.click(".dialog button", "Cancel")
    wait("nothing cleared", lambda: not fx.find(".dialog") and len(lib.chapters) == 2)
    lib.notice = "Something the list has to say"  # (as when DeepSeek has no key)
    wait("the notice", lambda: fx.text(".notice span") == "Something the list has to say")
    fx.click(".notice button", "OK")
    wait("the notice gone", lambda: not fx.find(".notice") and lib.notice == "")
    if edit:
        edit_text(fx, lib)
    assert errors(fx) == "", errors(fx)


def edit_text(fx, lib):
    """Edit text on the demo chapter's finished job: a balloon picked on the page, its English changed, a draft
    kept over a reload, Letter again, Back to the machine translation."""
    fx.click(".top button", "Add")
    fx.click(".sheet .choice b", "From the PC")
    wait("the PC's folder", lambda: any(f"{N} pages" in t for t in fx.texts(".rowitem")))
    fx.js("""const row = [...document.querySelectorAll('.rowitem')].find(r => r.textContent.includes('full'));
        row.querySelector('input').click();""")
    fx.click(".sheet footer button", "Add 1 chapter")
    wait("the finished chapter", lambda: fx.texts(".card .badge")[-1] == "✓Already translated")
    full = lib.chapters[-1]
    fx.js(f"location.hash = '#/c/{full.id}/p/1'")
    wait("its first page", lambda: fx.text(".viewer .where") == f"Page 1 of {N}")
    wait("Edit text allowed", lambda: "Change a balloon" in (fx.js(
        "return document.querySelector('.viewer header .btn')?.title") or ""))
    fx.click(".viewer header .btn", "Edit text")
    wait("the balloons outlined", lambda: len(fx.texts(".balloon")) > 1)
    assert fx.text(".editor b") == "Edit text" and "Tap a balloon" in fx.text(".editor .hint")
    n = len(fx.texts(".balloon"))
    fx.shot("phone-10-edit-text")
    # every outline lies where the letterer set the English: the server's box, in the picture's own pixels
    off = fx.js("""return fetch(arguments[0]).then(r => r.json()).then(d => {
        const p = document.querySelector('.sheetpage').getBoundingClientRect(), [W, H] = d.size;
        return Math.max(...d.balloons.map((b, i) => {
            const q = b.text_box || b.box, e = document.querySelector(`.balloon[aria-label='Balloon ${i + 1}']`).getBoundingClientRect();
            return Math.max(Math.abs(e.left - (p.left + q[0] / W * p.width - 3)), Math.abs(e.top - (p.top + q[1] / H * p.height - 3)),
                            Math.abs(e.right - (p.left + q[2] / W * p.width + 3)), Math.abs(e.bottom - (p.top + q[3] / H * p.height + 3)));
        })); })""", f"/api/chapter/{full.id}/balloons/1")
    assert off < 1.0, f"an outline is {off:.2f} px from its box"
    fx.click(".balloon[aria-label='Balloon 1']")
    wait("the balloon's text", lambda: fx.text(".editor b") == f"Balloon 1 of {n}")
    machine = fx.js("return document.querySelector('.editor textarea').value")
    assert machine and fx.text(".editor .src p") and fx.find(".balloon.sel[aria-label='Balloon 1']")
    box, stage = fx.js("""const r = e => { const q = document.querySelector(e).getBoundingClientRect();
        return [q.left, q.top, q.right, q.bottom]; }; return [r('.balloon.sel'), r('.stage')]""")
    assert stage[1] <= box[1] and box[3] <= stage[3] + 1, (box, stage)  # (the picked balloon is in view)
    fx.type(".editor textarea", "A fix of mine!")
    wait("the draft", lambda: fx.find(".balloon.draft.sel") and "1 balloon changed on this page" in fx.text(".editor .status"))
    fx.shot("phone-11-balloon")
    fx.cmd("WebDriver:Refresh", {})  # wait for navigation, not a match in the outgoing document
    wait("the viewer again", lambda: fx.text(".viewer .where") == f"Page 1 of {N}")
    watch_errors(fx)
    wait("Edit text allowed again", lambda: "Change a balloon" in (fx.js(  # (a click before that does nothing)
        "return document.querySelector('.viewer header .btn')?.title") or ""))
    fx.click(".viewer header .btn", "Edit text")
    wait("the draft is still there", lambda: fx.find(".balloon.draft"))
    assert "1 balloon changed on this page" in fx.text(".editor .status")
    fx.click(".balloon.draft")
    wait("its English", lambda: fx.js("const t = document.querySelector('.editor textarea'); return t && t.value") == "A fix of mine!")
    fx.click(".editor button[aria-label='Close this balloon']")  # Letter again letters the page's drafts: no balloon
    wait("no balloon picked", lambda: fx.text(".editor b") == "Edit text" and not fx.find(".balloon.sel"))  # need be picked
    fx.click(".editor button", "Letter again")
    wait("lettered", lambda: (fx.text(".editor .status") or "").startswith("Done: the page and full.en.cbz are updated."), 60)
    assert fx.find(".balloon.fix") and not fx.find(".balloon.draft") and full.fixes == 1
    assert not fx.find(".editor button", "Letter again")  # (nothing changed any more, nothing picked)
    fx.click(".balloon.fix")
    wait("the fixed balloon", lambda: fx.find(".balloon.fix.sel") and fx.find(".editor textarea"))
    assert fx.text(".editor .src + h3 + textarea + .hint") == f"Machine translation: {machine}"
    wait("the fix on the list", lambda: lib.chapters[-1].detail(False).endswith("1 fix of yours"))
    fx.click(".editor button", "Back to the machine translation")
    wait("taken back", lambda: full.fixes == 0 and not fx.find(".balloon.fix"), 60)
    assert fx.js("return document.querySelector('.editor textarea').value") == machine
    assert fx.js("return localStorage.getItem('st-drafts')") == "{}"
    fx.js("document.dispatchEvent(new KeyboardEvent('keydown', {key: 'e', bubbles: true}))")
    wait("Edit text closed", lambda: not fx.find(".editor") and not fx.find(".balloon"))
    fx.js("location.hash = '#/'")
    wait("the list", lambda: not fx.find(".screen"))


def desktop(fx, url, access, lib):
    """A desktop browser's window: the settings beside the list, Translate in the bar, a chapter's buttons on its
    row; side by side in the viewer; Edit text beside the page (lib: with the demo chapter's finished job)."""
    fx.go(f"{url}/#code={access.shown}")
    wait("the list", lambda: len(fx.texts(".card .name")) >= 2)
    watch_errors(fx)
    assert fx.find(".side .settings") and not fx.find(".top button[aria-label=Settings]") and not fx.find(".strip")
    side, main, acts, body = fx.js("""const r = e => { const q = document.querySelector(e).getBoundingClientRect();
        return [q.left, q.top, q.right, q.bottom]; }; return [r('.side'), r('.main'), r('.card .acts'), r('.card .body')]""")
    assert side[2] <= main[0] + 1 and acts[0] >= body[2] - 1 and abs(acts[1] - body[1]) < 12, (side, main, acts, body)
    assert fx.js("const d = document.querySelector('.dock').getBoundingClientRect(); return d.top < 60")
    fx.shot("desktop-1-list")
    fx.click(".card .btn", "Read")
    wait("the viewer", lambda: fx.find(".viewer .where"))
    fx.click(".viewer footer button", "Side by side")
    wait("the original beside it", lambda: len(fx.texts(".sheetpage")) == 2)
    srcs = fx.js("return [...document.querySelectorAll('.sheetpage img')].map(i => i.src)")
    assert "/original" in srcs[0] and "/translated" in srcs[1], srcs
    a, b = fx.js("return [...document.querySelectorAll('.sheetpage')].map(e => { const q = e.getBoundingClientRect(); "
                 "return [q.left, q.top, q.right, q.bottom]; })")
    assert a[2] <= b[0] and abs((a[3] - a[1]) - (b[3] - b[1])) < 3, (a, b)
    fx.shot("desktop-2-side-by-side")
    key = "document.dispatchEvent(new KeyboardEvent('keydown', {key: arguments[0], bubbles: true}))"
    fx.js(key, "s")
    wait("one page again", lambda: len(fx.texts(".sheetpage")) == 1)
    for k, stage in (("1", "original"), ("3", "translated"), (" ", "original"), (" ", "translated")):
        fx.js(key, k)
        wait(f"the page {stage}", lambda: f"/1/{stage}" in fx.js("return document.querySelector('.sheetpage img').src"))
    fitted = fx.js("return document.querySelector('.sheetpage').getBoundingClientRect().height")
    fx.js(key, "f")  # full size: the file itself, a picture pixel a screen pixel
    wait("the page at full size", lambda: "/full/1/translated" in fx.js("return document.querySelector('.sheetpage img').src"))
    full, natural = fx.js("const i = document.querySelector('.sheetpage img'); "
                          "return [i.getBoundingClientRect().height, i.naturalHeight]")
    assert abs(full - natural) < 2 and full > fitted, (full, natural, fitted)
    fx.js(key, "f")
    fx.js(key, "Escape")
    wait("the viewer closed", lambda: not fx.find(".viewer"))
    if lib is not None:  # Edit text in a wide window: its panel beside the page, the page's bar still there
        fx.js(f"location.hash = '#/c/{lib.chapters[-1].id}/p/1'")
        wait("the finished chapter's first page", lambda: fx.text(".viewer .where") == f"Page 1 of {N}")
        wait("Edit text allowed", lambda: "Change a balloon" in (fx.js(
            "return document.querySelector('.viewer header .btn')?.title") or ""))
        fx.js(key, "e")
        wait("the balloons outlined", lambda: len(fx.texts(".balloon")) > 1)
        fx.click(".balloon[aria-label='Balloon 1']")
        wait("the balloon's text", lambda: (fx.text(".editor b") or "").startswith("Balloon 1 of "))
        ed, stage, foot = fx.js("""const r = e => { const q = document.querySelector(e).getBoundingClientRect();
            return [q.left, q.top, q.right, q.bottom]; }; return [r('.editor'), r('.stage'), r('.viewer > footer')]""")
        assert abs(ed[0] - stage[2]) < 2 and abs((ed[2] - ed[0]) - 360) < 2 and foot[1] >= stage[3] - 1, (ed, stage, foot)
        fx.js("document.dispatchEvent(new KeyboardEvent('keydown', {key: 'ArrowDown', ctrlKey: true, bubbles: true}))")
        wait("the next balloon by Ctrl+Down", lambda: (fx.text(".editor b") or "").startswith("Balloon 2 of "))
        fx.shot("desktop-3-edit-text")
        fx.js(key, "Escape")  # (out of the English first, then out of the viewer: to the chapter's pages, as the
        fx.js(key, "Escape")  # address was typed and there is nothing to go back to)
        wait("the chapter's pages", lambda: not fx.find(".viewer") and fx.find(".pages"))
        fx.click(".screen header button[aria-label='Back to the list']")
        wait("the list", lambda: not fx.find(".screen"))
    fx.click(".settings button", "Sign out")
    wait("signed out", lambda: fx.find(".login input"))
    assert fx.js("return fetch('/api/state').then(r => r.status)") == 401
    assert errors(fx) == "", errors(fx)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
