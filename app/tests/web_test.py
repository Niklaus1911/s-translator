"""The web app (web.py) end to end over HTTP, without the GPU: the real cli.py drives tests/fake_pipeline.py
(S_TRANSLATOR_PIPELINE) on copies of samples/color/pages, in a scratch folder under app/out/web/.

Checks: nothing but the app's own page without the access code (wrong codes, the wait after too many, the cookie,
a request from another site's page), the code kept between starts; uploads (a CBZ, page images as one chapter, a
file that is no chapter, a name that tries to leave the folder, a file over the size limit); the settings going to
chapters not started yet; names glossaries; the PC's folders (and nothing outside them); no DeepSeek key; two
chapters translated one after the other with their progress, pages and pictures; Stop and Resume; Translate
again; a page kept untranslated, a refused input, a crash; moving, Use the current settings, removing (an upload's
files go, a PC chapter's stay); the list kept between starts (a chapter that was running comes back stopped) and
closing while a chapter runs; pages that are awkward pictures; the QR code; Edit text's balloons, a fix lettered
and taken back. Use a finished job of samples/color/pages (as tests/edit_test.py needs: a job folder as the
argument, or one under app/out/) or a synthetic two-page CBZ when unavailable. About a minute and a half.

Run from app/ with the venv:   .venv/bin/python -I tests/web_test.py [FINISHED_JOB]
It takes the GPU lock (~/s-translator-jobs/gpu.lock) as a real job does: don't run it beside one."""
import http.client
import io
import json
import os
import shutil
import socket
import struct
import sys
import threading
import time
import urllib.parse
import zipfile
from pathlib import Path
from unittest.mock import patch

APP = Path(__file__).resolve().parent.parent
os.environ["S_TRANSLATOR_PIPELINE"] = str(APP / "tests" / "fake_pipeline.py")
for k in ("FAKE_FAIL", "FAKE_REFUSE", "FAKE_CRASH"):
    os.environ.pop(k, None)
sys.path.insert(0, str(APP))
sys.path.insert(0, str(APP / "tests"))
from private_file_check import private_to_owner  # noqa: E402
import cli  # noqa: E402
import edits  # noqa: E402
import pipeline  # noqa: E402
import qr  # noqa: E402
import web  # noqa: E402

TMP = APP / "out" / "web" / "test_tmp"
DEMO = APP.parent / "samples" / "color" / "pages"  # Pepper&Carrot, CC BY 4.0
N = len(list(DEMO.iterdir()))  # its pages
os.environ["FAKE_S"] = str(0.25 * 9 / N)  # (a chapter takes as long as the 9-page one these waits were made for)


class Browser:
    """A browser as the web app sees one: its cookie, the app's own header."""
    def __init__(self, port):
        self.port, self.cookie = port, ""

    def ask(self, method, path, body=None, headers=None, raw=False, own=True):
        """(status, the answer's JSON or bytes, its headers)."""
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=120)
        hd = {"Cookie": self.cookie} if self.cookie else {}
        if own and method != "GET":
            hd["X-S-Translator"] = "1"
        if body is not None and not isinstance(body, bytes):
            body, hd["Content-Type"] = json.dumps(body).encode(), "application/json"
        c.request(method, path, body=body, headers={**hd, **(headers or {})})
        r = c.getresponse()
        data = r.read()
        got = dict(r.getheaders())
        if "Set-Cookie" in got:
            self.cookie = got["Set-Cookie"].split(";")[0]
        c.close()
        return r.status, (data if raw else json.loads(data) if data else None), got

    def get(self, path):
        code, data, _ = self.ask("GET", path)
        assert code == 200, (path, code, data)
        return data

    def post(self, path, body=None):
        code, data, _ = self.ask("POST", path, {} if body is None else body)
        assert code == 200, (path, code, data)
        return data

    def state(self):
        return self.get("/api/state")

    def chapter(self, cid):
        return next(c for c in self.state()["chapters"] if c["id"] == cid)


def wait(what, pred, timeout=90):
    end = time.time() + timeout
    while True:
        got = pred()
        if got:
            return got
        if time.time() > end:
            raise AssertionError(f"timed out waiting for: {what}")
        time.sleep(0.1)


def demo_cbz(path):
    with zipfile.ZipFile(path, "w") as z:
        for f in sorted(DEMO.iterdir()):
            z.write(f, f.name)
        z.writestr("order.txt", path.name)  # (not a page: makes each copy's checksum its own)
    return path


def find_job():
    """A finished private fast job of samples/color/pages under app/out/, made by the reader and eraser as they are
    now and without fixes (what tests/edit_test.py looks for), or None."""
    sha = cli.sha256_of([DEMO])
    for f in sorted((APP / "out").rglob("job.json")):
        job = f.parent
        if TMP in job.parents or "edit_tmp" in job.parts or (job / edits.FILE).exists():
            continue
        try:
            meta = json.loads(f.read_bytes())
        except (OSError, ValueError):
            continue
        if meta.get("sha256") == sha and (job / "progress" / "_complete").exists() and (job / "letter").is_dir() \
                and meta.get("options", {}).get("art") == "lama" and meta["options"].get("private") \
                and meta.get("revs") == pipeline.STEP_REVS:
            return job
    return None


def start(home, jobs, roots, new_code=False):
    server, lib, access = web.serve(home, jobs, "127.0.0.1", 0, roots, new_code)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, lib, access


def directory_link(link, target):
    if os.name == "nt":
        # A directory junction exercises the boundary without requiring Developer Mode.
        import _winapi
        _winapi.CreateJunction(str(target), str(link))
    else:
        link.symlink_to(target)


def synthetic_edit(b, pc, jobs):
    """Without an inference cache, still exercise actual Edit Text over HTTP on a Unicode archive."""
    import windows_smoke
    work = TMP / "synthetic"
    work.mkdir()
    original, source, translated = windows_smoke.check(work)
    raw = Path(shutil.copy(original, pc))
    out = Path(shutil.copy(translated, pc))
    job = cli.job_dir(jobs, "", [raw], "fast", private=True)
    shutil.copytree(source, job)
    ch = b.post("/api/add", {"root": 0, "paths": [raw.name]})["state"]["chapters"][-1]
    endpoint = f"/api/chapter/{ch['id']}"

    def ready():
        # can_edit means the job exists, not that a freshly copied final image has settled.
        # The browser only enables Edit Text for a page with its own edit flag.
        view = b.get(endpoint + "/pages")
        return (view["can_edit"] and len(view["pages"]) == 2 and
                all(p["edit"] and p["kind"] == "translated" for p in view["pages"]))

    wait("both CBZ pages translated and editable", ready)
    got = b.get(endpoint + "/balloons/2")
    block = got["balloons"][0]["blocks"][0]
    assert got["fixes"] == 1 and block["fix"] is None  # only the first page was fixed
    before = windows_smoke.unpacked(out)
    change = {"set": {block["key"]: {"src": block["src"], "text": "Voilà!"}}, "job": got["job"]}
    assert b.ask("POST", endpoint + "/letter/2", {**change, "job": got["job"] + "-fr"})[0] == 409
    fixed = b.post(endpoint + "/letter/2", change)
    assert fixed["fixes"] == 2 and fixed["balloons"][0]["blocks"][0]["fix"] == "Voilà!"
    after = windows_smoke.unpacked(out)
    assert before[0] == after[0] and before[1] != after[1] == (job / "final/p002.png").read_bytes()
    undo = b.post(endpoint + "/letter/2", {"drop": [block["key"]], "job": got["job"]})
    assert undo["fixes"] == 1 and windows_smoke.unpacked(out) == before
    b.post(endpoint + "/remove")
    print("ok: Edit text over HTTP with a synthetic Unicode CBZ, save and undo")


def main(argv):
    shutil.rmtree(TMP, ignore_errors=True)
    home, jobs, pc = TMP / "home", TMP / "jobs", TMP / "pc"
    for d in (TMP / "disk" / "home", pc / "series", pc / "solo", TMP / "elsewhere"):
        d.mkdir(parents=True)
    directory_link(home, TMP / "disk" / "home")  # (the web app's folder on another disk)
    for f in sorted(DEMO.iterdir())[:2]:
        shutil.copy(f, pc / "solo" / f.name)
    shutil.copytree(DEMO, pc / "series" / "ch7")
    demo_cbz(pc / "series" / "ch8.cbz")
    (pc / "series" / "ch0.en.cbz").write_bytes(b"")
    (pc / "series" / "notes.txt").write_text("not a chapter")
    demo_cbz(TMP / "elsewhere" / "secret.cbz")
    directory_link(pc / "out", TMP / "elsewhere")
    web.deepseek_key = lambda: True  # the test doesn't depend on the repo's .env (the stand-in translates nothing)
    server, lib, access = start(home, jobs, [pc, pc / "solo"])
    port = server.server_address[1]
    b = Browser(port)

    # --- without the code: the app's own page and nothing else
    code, page, hd = b.ask("GET", "/", raw=True)
    assert code == 200 and b"/static/app.js" in page and "default-src 'self'" in hd["Content-Security-Policy"], hd
    for name in ("app.js", "app.css", "icon.svg", "icon-192.png", "manifest.webmanifest"):
        code, data, hd = b.ask("GET", f"/static/{name}", raw=True)
        assert code == 200 and data and hd["Content-Type"] == web.TYPES[Path(name).suffix], (name, code, hd)
    tag = b.ask("GET", "/static/app.js", raw=True)[2]["ETag"]
    assert b.ask("GET", "/static/app.js", raw=True, headers={"If-None-Match": tag})[0] == 304
    for path in ("/static/../web.py", "/static/..%2Fweb.py", "/static/.hidden", "/web.py", "/static/nothing.js",
                 "/static/" + "%01" * 20000 + ".js"):
        assert b.ask("GET", path, raw=True)[0] == 404, path[:40]
    for method, path in (("GET", "/api/state"), ("POST", "/api/start"), ("GET", "/api/browse"),
                         ("GET", "/api/chapter/0123456789/pages"), ("POST", "/api/batch")):
        assert b.ask(method, path, {} if method == "POST" else None)[0] == 401, path
    assert b.ask("POST", "/api/login", {"code": access.shown}, own=False)[0] == 403  # (not the app's own page)
    assert b.ask("POST", "/api/login", {"code": access.shown}, headers={"Origin": "http://evil.example"})[0] == 403
    assert b.ask("POST", "/api/login", {"code": access.shown}, headers={"Origin": "http://["})[0] == 403
    assert b.ask("POST", "/api/login", b"[" * 100000)[0] == 400
    said, sys.stderr = sys.stderr, io.StringIO()  # browsers that vanish in the middle of a request: no word of it
    for data in (b"POST /api/login HTTP/1.1\r\nHost: x\r\nX-S-Translator: 1\r\nContent-Length: 500\r\n\r\n{\"code\":",
                 b"POST /api/start HTTP/1.1\r\nHost: x\r\nContent-Length: 100\r\n\r\n",
                 b"GET /static/app.js HTTP/1.1\r\nHost: x\r\n\r\n", b"garbage\r\n\r\n"):
        s = socket.create_connection(("127.0.0.1", port))
        s.sendall(data)
        # Winsock's linger contains two unsigned shorts, not two ints.
        s.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("HH" if os.name == "nt" else "ii", 1, 0))
        s.close()
    time.sleep(0.5)
    said, sys.stderr = sys.stderr.getvalue(), said
    assert said == "" and b.ask("GET", "/api/state")[0] == 401, said
    assert not (home / "web-errors.log").exists()  # (nothing a stranger sends is worth a traceback)
    for k in range(access.FREE):
        code, data, _ = b.ask("POST", "/api/login", {"code": "AAAA-AAAA"})
        assert (code, bool(data["wait"])) == ((403, False) if k < access.FREE - 1 else (429, True)), (k, code, data)
    code, data, _ = b.ask("POST", "/api/login", {"code": access.shown})  # the right code has to wait too
    assert code == 429 and data["wait"] > 0 and not b.cookie, (code, data)
    access.until = 0.0
    code, _, hd = b.ask("POST", "/api/login", {"code": access.shown.lower().replace("-", " ")})  # (as typed)
    assert code == 200 and "HttpOnly" in hd["Set-Cookie"] and "SameSite=Strict" in hd["Set-Cookie"], hd
    assert b.state()["chapters"] == [] and access.fails == 0
    assert private_to_owner(home / "access.json")
    assert access.code not in (home / "access.json").read_text().replace(f'"code": "{access.code}"', "")
    assert web.Access(home / "access.json").code == access.code  # kept between starts
    other = Browser(port)
    other.cookie = b.cookie + "x"
    assert other.ask("GET", "/api/state")[0] == 401
    assert b.ask("POST", "/api/start", {}, own=False)[0] == 403  # another site's page can't press Translate
    assert b.ask("POST", "/api/start", {}, headers={"Origin": "http://evil.example"})[0] == 403
    assert b.ask("POST", "/api/start", {}, headers={"Origin": f"http://127.0.0.1:{port}", "Host": f"127.0.0.1:{port}"})[0] == 200
    assert b.ask("GET", "/api/nothing")[0] == 404 and b.ask("GET", "/api/chapter/zz/pages")[0] == 404

    # --- uploads: a CBZ, three page images as one chapter, a file that is no chapter
    batch = b.post("/api/batch")["batch"]

    def up(name, data, to=batch):
        return b.ask("POST", f"/api/batch/{to}/file?name={urllib.parse.quote(name)}", data)
    cbz = demo_cbz(TMP / "ch1.cbz").read_bytes()
    assert up("ch1.cbz", cbz)[:2] == (200, {"name": "ch1.cbz"})
    assert up("../../evil.cbz", cbz)[:2] == (200, {"name": "evil.cbz"})  # (a name is only ever a name)
    assert (home / "uploads" / batch / "evil.cbz").is_file() and not (home / "evil.cbz").exists()
    assert up(". ..", b"PK")[0] == 415 and up("..", b"PK")[0] == 415  # (never a name that leads somewhere)
    assert sorted(f.name for f in (home / "uploads" / batch).iterdir()) == ["ch1.cbz", "evil.cbz"]
    code, data, _ = up("notes.txt", b"hello")
    assert code == 415 and "not a CBZ/ZIP" in data["error"], data
    assert up("book.pdf", b"%PDF")[0] == 415
    pages = sorted(DEMO.iterdir())[:3]
    for f in pages:
        assert up(f.name, f.read_bytes())[0] == 200
    assert up(pages[0].name, pages[0].read_bytes())[1] == {"name": f"{pages[0].stem}~2{pages[0].suffix}"}
    c = http.client.HTTPConnection("127.0.0.1", port)  # over the limit: refused from its size, before any of it is read
    c.putrequest("POST", f"/api/batch/{batch}/file?name=big.cbz")
    for k, v in (("Cookie", b.cookie), ("X-S-Translator", "1"), ("Content-Length", str(4000 * 2**20))):
        c.putheader(k, v)
    c.endheaders()
    r = c.getresponse()
    assert r.status == 413 and "over 3000 MB" in json.loads(r.read())["error"]
    c.close()
    assert b.ask("POST", "/api/batch/000000000000/file?name=a.cbz", b"x")[0] == 404
    (home / "uploads" / batch / "evil.cbz").unlink()
    lib.options["names"] = str(TMP / "gone.json")  # settings that can't be used: said, and the upload stays as it is
    code, data, _ = b.ask("POST", f"/api/batch/{batch}/add", {"name": "My pages"})
    assert code == 409 and "names glossary can't be used" in data["error"] and (home / "uploads" / batch / "ch1.cbz").is_file()
    lib.options["names"] = ""
    got = b.post(f"/api/batch/{batch}/add", {"name": "My pages"})
    assert got["added"] == 2 and got["messages"] == [], got
    one, two = got["state"]["chapters"]
    assert (one["label"], two["label"]) == ("ch1.cbz", "My pages") and one["state"] == two["state"] == "queued"
    assert one["uploaded"] and one["out"] == "ch1.en.cbz" and two["out"] == "My pages.en.cbz", (one, two)
    assert len(list((home / "uploads" / batch / "My pages").iterdir())) == 4
    assert (home / "uploads" / batch / "ch1.cbz").is_file()  # (the link in the folder's path changes nothing)
    forgotten = b.post("/api/batch")["batch"]  # an upload nobody finished: it goes after six hours without a file
    up("x.cbz", cbz, forgotten)
    lib.batches[forgotten]["t"] -= 7 * 3600
    cancelled = b.post("/api/batch")["batch"]
    up("x.cbz", cbz, cancelled)
    assert b.ask("DELETE", f"/api/batch/{cancelled}")[0] == 200 and not (home / "uploads" / cancelled).exists()
    assert not (home / "uploads" / forgotten).exists() and forgotten not in lib.batches
    again = b.post("/api/batch")["batch"]  # the same CBZ again: another upload, another chapter (its own output)
    up("ch1.cbz", cbz, again)
    assert b.post(f"/api/batch/{again}/add")["added"] == 1
    b.post(f"/api/chapter/{b.state()['chapters'][2]['id']}/remove")
    assert not (home / "uploads" / again).exists() and len(b.state()["chapters"]) == 2
    cover = b.ask("GET", f"/api/chapter/{one['id']}/cover", raw=True)
    assert cover[0] == 200 and cover[1][:2] == b"\xff\xd8", cover[0]

    # --- the settings go to every chapter not started yet, at once
    st = b.post("/api/options", {"mode": "quality", "flux_steps": 3, "about": " a  witch\nand\u0000her \ud83d cat "})["state"]
    assert st["options"]["mode"] == "quality" and st["options"]["about"] == "a witch and her cat", st["options"]
    assert all(c["chips"][:1] == ["Quality, 3 steps"] and "About the series" in c["chips"] for c in st["chapters"])
    st = b.post("/api/options", {"mode": "nonsense", "flux_steps": 9, "private": "yes", "offline": True, "think": True})["state"]
    assert st["options"]["mode"] == "quality" and st["options"]["flux_steps"] == 3 and st["options"]["private"] is True
    assert st["chapters"][0]["chips"][1] == "Hy-MT2 offline", st["chapters"][0]["chips"]  # (no thinking offline)
    st = b.post("/api/options", {"mode": "fast", "offline": False, "think": False, "about": ""})["state"]
    assert st["chapters"][0]["chips"] == ["Fast", "DeepSeek", "Private"], st["chapters"][0]["chips"]
    cmd = lib.chapters[0].command(jobs)
    assert "--private" in cmd and "--quality" not in cmd and f"--jobs-dir={jobs}" in cmd, cmd

    # --- names glossaries: made in the browser, used by the chapters, the examples read-only
    assert {"id": "app/pepper_carrot.zh", "name": "pepper_carrot.zh", "own": False} in b.state()["glossaries"]
    assert b.get("/api/glossary/app/pepper_carrot.zh")["names"]["小辣椒"] == "Pepper"
    for bad in ({"name": "x", "names": {"a": ""}}, {"name": "x", "names": ["a"]}, {"name": "", "names": {"a": "b"}},
                {"name": "../x", "names": {"a": 1}}, {"name": "..", "names": {"a": "b"}}, {"name": ". ..", "names": {"a": "b"}},
                {"name": "x", "names": {"\ud83d": "b"}}):
        assert b.ask("POST", "/api/glossary", bad)[0] == 409, bad
    got = b.post("/api/glossary", {"name": "../My series", "names": {" 小辣椒 ": "Pepper "}, "use": True})
    assert got["id"] == "own/My series" and got["state"]["options"]["names"] == "own/My series", got["id"]
    glossary = home / "glossaries" / "My series.json"
    assert json.loads(glossary.read_bytes()) == {"小辣椒": "Pepper"}
    assert "Names glossary" in got["state"]["chapters"][0]["chips"]
    assert f"--names={lib.own_names / 'My series.json'}" in lib.chapters[0].command(jobs)
    # a chapter added a name while the editor was open (translate.learn): saving what it showed is refused
    opened = b.get("/api/glossary/own/My%20series")
    glossary.write_text(json.dumps({"小辣椒": "Pepper", "萝卜头": "Carrot"}, ensure_ascii=False), encoding="utf-8")
    code, data, _ = b.ask("POST", "/api/glossary", {"name": "My series", "names": {"小辣椒": "Pepper!"}, "use": True,
                                                    "version": opened["version"]})
    assert code == 409 and "changed since you opened it" in data["error"], data
    assert "萝卜头" in json.loads(glossary.read_bytes())
    again = b.get("/api/glossary/own/My%20series")
    assert list(again["names"]) == ["小辣椒", "萝卜头"]  # (in the file's order: names a chapter added come last)
    got = b.post("/api/glossary", {"name": "My series", "names": {**again["names"], "小辣椒": "Pepper!"}, "use": True,
                                   "version": again["version"]})
    assert json.loads(glossary.read_bytes()) == {"小辣椒": "Pepper!", "萝卜头": "Carrot"}
    got = b.post("/api/glossary", {"name": "My series", "names": {"小辣椒": "Pepper"}, "use": True})  # (as before)
    lib.chapters[0].log.append("(as if it had run with this glossary)")
    code, data, _ = b.ask("DELETE", "/api/glossary/own/My%20series")
    assert code == 409 and "Used by ch1.cbz, which has run with it" in data["error"], data
    lib.chapters[0].log.clear()
    assert b.ask("DELETE", "/api/glossary/app/pepper_carrot.zh")[0] == 409  # (the examples stay)
    assert b.ask("GET", "/api/glossary/own/..%2F..%2Fweb")[0] == 404
    code, data, _ = b.ask("DELETE", "/api/glossary/own/My%20series")  # chapters not started yet let go of it
    assert code == 200 and data["state"]["options"]["names"] == "", data
    # Windows holds a persistent directory lock file across independent edits.
    remaining = {p.name for p in (home / "glossaries").iterdir()}
    assert remaining <= ({".s-translator-glossary.lock"} if os.name == "nt" else set()), remaining
    assert "Names glossary" not in data["state"]["chapters"][0]["chips"] and "--names" not in " ".join(lib.chapters[0].command(jobs))

    # --- the PC's folders: what --browse names, and nothing outside it
    top = b.get("/api/browse")
    assert top["path"] is None and len(top["roots"]) == 2, top
    root = b.get("/api/browse?root=0&path=")
    assert [d["name"] for d in root["dirs"]] == ["series", "solo"] and root["files"] == [] and root["pages"] == 0, root
    assert root["name"] == "pc" and Path(top["roots"][0]["name"]).parts[-2:] == ("test_tmp", "pc"), top["roots"]
    ser = b.get("/api/browse?root=0&path=series")
    assert ser["dirs"] == [{"name": "ch7", "pages": N}], ser["dirs"]  # (the link that leads out isn't shown)
    assert [(f["name"], f["translation"]) for f in ser["files"]] == [("ch0.en.cbz", True), ("ch8.cbz", False)]
    for path in ("..", "../..", "series/../../elsewhere", "out", "/etc", "series/ch8.cbz", "a\x00b"):
        assert b.ask("GET", "/api/browse?root=0&path=" + urllib.parse.quote(path))[0] == 404, path
    assert b.ask("GET", "/api/browse?root=2&path=")[0] == 404 and b.ask("GET", "/api/browse?root=-1&path=")[0] == 404
    # one of the folders itself as a chapter: its translation stays inside it (next to it would be outside)
    solo = b.post("/api/add", {"root": 1, "paths": [""]})["state"]["chapters"][-1]
    assert solo["label"] == "solo" and Path(solo["where"]).parts[-3:] == ("pc", "solo", "solo.en.cbz"), solo
    b.post(f"/api/chapter/{solo['id']}/remove")
    for paths in (["../elsewhere/secret.cbz"], ["out/secret.cbz"], [], "series"):
        code, data, _ = b.ask("POST", "/api/add", {"root": 0, "paths": paths})
        assert code in (404, 409) and len(b.state()["chapters"]) == 2, (paths, code, data)
    got = b.post("/api/add", {"root": 0, "paths": ["/etc/passwd"]})  # (a path is only ever one under the folder)
    assert got["added"] == 0 and [m.replace(os.sep, "/") for m in got["messages"]] == ["etc/passwd: not found"], got
    got = b.post("/api/add", {"root": 0, "paths": ["series/ch7", "series/ch8.cbz", "series/notes.txt", "series/ch0.en.cbz"]})
    assert got["added"] == 2 and len(got["messages"]) == 2, got["messages"]
    assert got["messages"][0] == "skipped ch0.en.cbz: it looks like a translation (*.en.cbz)", got["messages"]
    assert got["messages"][1].replace(os.sep, "/").startswith("series/notes.txt: not a CBZ/ZIP"), got["messages"]
    seven, eight = got["state"]["chapters"][2:]
    assert not seven["uploaded"] and Path(seven["where"]).parts[-3:] == ("pc", "series", "ch7.en.cbz"), seven
    assert b.post("/api/add", {"root": 0, "paths": ["series/ch7"]})["messages"] == ["ch7: already in the list"]

    # --- moving; no DeepSeek key
    order = [c["id"] for c in b.post(f"/api/chapter/{eight['id']}/up")["state"]["chapters"]]
    assert order == [one["id"], two["id"], eight["id"], seven["id"]], order
    b.post(f"/api/chapter/{eight['id']}/down")
    b.post(f"/api/chapter/{one['id']}/up")  # (already first)
    assert [c["id"] for c in b.state()["chapters"]] == [one["id"], two["id"], seven["id"], eight["id"]]
    web.deepseek_key = lambda: False
    lib.key = (0.0, False)
    st = b.post("/api/start")["state"]
    assert "DeepSeek has no key" in st["notice"] and not st["active"] and st["current"] is None and not st["key"], st
    assert b.post("/api/notice")["state"]["notice"] == ""
    web.deepseek_key = lambda: True
    lib.key = (0.0, False)
    # settings that can't be used (Kazakh is DeepSeek's only): the chapters waiting keep their last settings, and
    # Translate starts none of them with those (they would go online after offline was chosen)
    st = b.post("/api/options", {"target": "kk", "offline": True})["state"]
    assert "DeepSeek" in st["wrong"] and all(not c["chips"][1].startswith("Hy-MT2") for c in st["chapters"]), st["wrong"]
    st = b.post("/api/start")["state"]
    assert "Nothing was started" in st["notice"] and not st["active"] and st["current"] is None, st["notice"]
    b.post("/api/notice")
    st = b.post("/api/options", {"target": "en", "offline": False})["state"]
    assert not st["wrong"] and all("Into Kazakh" not in c["chips"] for c in st["chapters"]), st["wrong"]

    # --- pages before a job exists: the input's own
    pv = b.get(f"/api/chapter/{one['id']}/pages")
    assert [p["text"] for p in pv["pages"]] == ["original"] * N and pv["pages"][0]["name"] == "", pv["pages"][:2]
    assert pv["title"] == f"{N} pages" and not pv["can_edit"], pv["title"]
    thumb = b.ask("GET", f"/api/chapter/{one['id']}/thumb/1/original?v={pv['pages'][0]['v']['original']}", raw=True)
    assert thumb[0] == 200 and thumb[1][:2] == b"\xff\xd8" and "immutable" in thumb[2]["Cache-Control"], thumb[2]
    for path in ("thumb/1/translated", "thumb/0/original", "thumb/99/original", "view/1/erased"):
        assert b.ask("GET", f"/api/chapter/{one['id']}/{path}")[0] == 404, path
    assert b.ask("GET", f"/api/chapter/{one['id']}/view/1/original?w=%C2%B2", raw=True)[0] == 200

    # --- Translate, then Stop part-way through the first chapter
    with patch.dict(os.environ, FAKE_HOLD_BEFORE_READ=str(N)):
        st = b.post("/api/start")["state"]
        assert st["active"] and st["current"] == one["id"], st["current"]
        wait("ch1 reading", lambda: (b.chapter(one["id"])["counts"] or [0, 0])[1] >= 3)
    c1 = b.chapter(one["id"])
    assert c1["state"] == "running" and c1["live"] and c1["started"] and 0 < c1["frac"] < 1, c1
    assert c1["badge"][0] == "run" and c1["badge"][2].startswith("Translating · "), c1["badge"]
    assert c1["detail"].startswith("Reading and erasing · 0:"), c1["detail"]
    assert b.chapter(two["id"])["detail"] == "Waits for its turn"
    pv = wait("ch1's pages, live", lambda: (lambda v: v if any(p["kind"] == "working" for p in v["pages"]) and any(
        "erased" in p["v"] for p in v["pages"]) else None)(b.get(f"/api/chapter/{one['id']}/pages")))
    assert not pv["can_edit"] and pv["why"].startswith("Only a finished chapter"), pv["why"]
    done = next(p for p in pv["pages"] if "erased" in p["v"])
    for kind in ("thumb", "view", "full"):
        code, data, hd = b.ask("GET", f"/api/chapter/{one['id']}/{kind}/{done['n']}/erased?w=800", raw=True)
        assert code == 200 and len(data) > 1000, (kind, code)
        assert hd["Content-Type"] == ("image/png" if kind == "full" else "image/jpeg"), (kind, hd)
    code, data, _ = b.ask("POST", f"/api/chapter/{one['id']}/remove", {})
    assert code == 409 and "stop it first" in data["error"], data
    b.post(f"/api/chapter/{one['id']}/stop")
    c1 = wait("ch1 stopped", lambda: (lambda c: c if c["state"] == "stopped" else None)(b.chapter(one["id"])))
    st = b.state()
    assert not st["active"] and st["current"] is None and b.chapter(two["id"])["state"] == "queued", st["summary"]
    assert c1["detail"] == "Resume continues where it stopped." and not c1["live"] and c1["counts"][0] == N, c1
    read = len(list((lib.chapters[0].job / "progress").glob("*.read")))
    assert 0 < read < N, read
    pv = b.get(f"/api/chapter/{one['id']}/pages")  # (a stopped job's lanes are left behind: no page is "in work")
    assert not any(p["kind"] == "working" for p in pv["pages"]), [p["kind"] for p in pv["pages"]]
    code, data, _ = b.ask("POST", f"/api/chapter/{one['id']}/again", {})
    assert code == 409, data  # (Translate again is for a finished chapter)

    # --- Resume: cli.py resumes the job; then the others run by themselves
    b.post(f"/api/chapter/{one['id']}/resume")
    wait("all four done", lambda: all(c["state"] == "done" for c in b.state()["chapters"]), timeout=180)
    log = b.get(f"/api/chapter/{one['id']}/log")
    assert any("resuming where it stopped" in ln for ln in log["lines"]) and log["full"], log["lines"]
    assert any("pages in" in ln for ln in b.get(f"/api/chapter/{one['id']}/log?full=1")["lines"])
    for cid, name, n in ((one["id"], "ch1.en.cbz", N), (two["id"], "My pages.en.cbz", 4), (seven["id"], "ch7.en.cbz", N)):
        code, data, hd = b.ask("GET", f"/api/chapter/{cid}/download", raw=True)
        assert code == 200 and f"filename*=UTF-8''{urllib.parse.quote(name)}" in hd["Content-Disposition"], hd
        assert len(zipfile.ZipFile(io.BytesIO(data)).namelist()) == n, (name, n)
        assert b.chapter(cid)["detail"].startswith(f"{n} pages in"), b.chapter(cid)["detail"]
    assert (pc / "series" / "ch7.en.cbz").is_file() and (home / "uploads" / batch / "ch1.en.cbz").is_file()
    st = b.state()
    assert st["current"] is None and not st["active"] and st["summary"] == "4 done" and st["finished"] == 4, st["summary"]
    pv = b.get(f"/api/chapter/{one['id']}/pages")
    assert [p["kind"] for p in pv["pages"]] == ["translated"] * N and pv["title"] == f"{N} pages · all translated", pv["title"]
    assert not pv["can_edit"] and "job folder is gone" in pv["why"], pv["why"]  # (the stand-in letters nothing)

    # --- Translate again: the finished job is reused (cli.py: --retranslate)
    b.post(f"/api/chapter/{two['id']}/again")
    wait("My pages translated again", lambda: b.chapter(two["id"])["state"] == "done" and not lib.chapters[1].force)
    assert any("reusing the pages read and erased" in ln for ln in b.get(f"/api/chapter/{two['id']}/log")["lines"])

    # --- a page kept untranslated, a refused input, a crash
    def one_more(name, **env):
        os.environ.update(env)
        demo_cbz(pc / "series" / name)
        cid = b.post("/api/add", {"root": 0, "paths": [f"series/{name}"]})["state"]["chapters"][-1]["id"]
        b.post("/api/start")
        c = wait(f"{name} over", lambda: (lambda c: c if c["state"] not in ("queued", "running") else None)(b.chapter(cid)))
        for k in env:
            del os.environ[k]
        return cid, c
    cid, c = one_more("kept.cbz", FAKE_FAIL="3")
    assert c["state"] == "done" and c["badge"] == ["warn", "●", "Done · 1 page kept untranslated"], c["badge"]
    assert c["detail"].endswith("; 1 page kept untranslated: page 3 (erase: RuntimeError)"), c["detail"]
    assert b.get(f"/api/chapter/{cid}/pages")["pages"][2]["kind"] == "untranslated"
    cid, c = one_more("refused.cbz", FAKE_REFUSE="1")
    assert c["state"] == "refused", c
    assert c["detail"] == "Refused: the archive has 9999 files (limit 3000). Nothing was translated.", c["detail"]
    crashed, c = one_more("crash.cbz", FAKE_CRASH="9")
    assert c["state"] == "failed" and c["detail"].startswith("The pipeline stopped with an error (exit 9). Try again"), c
    b.post(f"/api/chapter/{crashed}/resume")
    wait("the crashed chapter, tried again", lambda: b.chapter(crashed)["state"] == "done")

    # --- a chapter that has run keeps its settings; Use the current settings gives it the new ones
    b.post("/api/options", {"mode": "quality", "flux_steps": 4})
    assert b.chapter(seven["id"])["chips"][0] == "Fast"
    c = next(c for c in b.post(f"/api/chapter/{seven['id']}/apply")["state"]["chapters"] if c["id"] == seven["id"])
    assert c["chips"][0] == "Quality" and c["state"] == "exists" and c["detail"] == "Its translation is already there", c
    b.post("/api/options", {"mode": "fast"})

    # --- removing: an upload's files go with it, a PC chapter's stay; Clear finished
    b.post(f"/api/chapter/{seven['id']}/remove")
    assert (pc / "series" / "ch7").is_dir() and (pc / "series" / "ch7.en.cbz").is_file()
    b.post(f"/api/chapter/{one['id']}/remove")
    assert not (home / "uploads" / batch / "ch1.cbz").exists() and not (home / "uploads" / batch / "ch1.en.cbz").exists()
    assert (home / "uploads" / batch / "My pages").is_dir()  # (the other chapter of that upload stays)
    b.post(f"/api/chapter/{two['id']}/remove")
    assert not (home / "uploads" / batch).exists()
    assert b.post("/api/clear")["state"]["chapters"] == [] and (pc / "series" / "ch8.en.cbz").is_file()

    # --- Edit text, on a copy of a finished job of samples/color/pages (the stand-in letters nothing)
    src = Path(argv[0]).resolve() if argv else find_job()
    if src is None or json.loads((src / "job.json").read_bytes()).get("revs") != pipeline.STEP_REVS:
        synthetic_edit(b, pc, jobs)
    else:
        shutil.copytree(DEMO, pc / "full")
        job = jobs / f"job-{cli.sha256_of([pc / 'full'])[:12]}-fast"
        assert json.loads((src / "job.json").read_bytes())["sha256"] == cli.sha256_of([pc / "full"]), src
        shutil.rmtree(job, ignore_errors=True)  # (the stand-in's job for ch7, the same pages)
        shutil.copytree(src, job)
        out = pc / "full.en.cbz"
        with zipfile.ZipFile(out, "w", zipfile.ZIP_STORED) as z:  # the job's own lettered pages, as its CBZ
            for p in json.loads((job / "job.json").read_bytes())["pages"]:
                f = next((job / "final").glob(p["stem"] + ".*"))
                z.write(f, str(Path(p["name"]).with_suffix(f.suffix)))
        full = b.post("/api/add", {"root": 0, "paths": ["full"]})["state"]["chapters"][-1]
        assert full["state"] == "exists", full
        pv = wait("the finished job found", lambda: (lambda v: v if v["can_edit"] else None)(
            b.get(f"/api/chapter/{full['id']}/pages")))
        assert all(p["edit"] and p["kind"] == "translated" for p in pv["pages"]), pv["pages"]
        got = b.get(f"/api/chapter/{full['id']}/balloons/1")
        assert got["fixes"] == 0 and len(got["balloons"]) > 1 and len(got["size"]) == 2, got["fixes"]
        blk = got["balloons"][0]["blocks"][0]
        assert blk["fix"] is None and blk["machine"] and blk["src"], blk
        x0, y0, x1, y1 = got["balloons"][0]["text_box"] or got["balloons"][0]["box"]
        assert 0 <= x0 < x1 <= got["size"][0] and 0 <= y0 < y1 <= got["size"][1], (got["balloons"][0], got["size"])
        before, cbz_before = (job / "final" / "p001.jpg").read_bytes(), out.read_bytes()
        others = [(job / "final" / f).read_bytes() for f in sorted(os.listdir(job / "final")) if not f.startswith("p001")]
        for bad in ({}, {"set": {blk["key"]: {"text": " ", "src": blk["src"]}}}, {"set": {blk["key"]: "text"}},
                    {"drop": [1]}):
            assert b.ask("POST", f"/api/chapter/{full['id']}/letter/1", bad)[0] == 400, bad
        assert b.ask("GET", f"/api/chapter/{full['id']}/balloons/99")[0] == 404
        jid = got["job"]  # (a change is for the job its balloons were shown from: another one is refused)
        assert b.ask("POST", f"/api/chapter/{full['id']}/letter/1",
                     {"set": {blk["key"]: {"text": "A fix of mine!", "src": blk["src"]}}, "job": jid + "-fr"})[0] == 409
        got = b.post(f"/api/chapter/{full['id']}/letter/1",
                     {"set": {blk["key"]: {"text": "A fix of mine!", "src": blk["src"]}}, "job": jid})
        assert got["fixes"] == 1 and got["balloons"][0]["blocks"][0]["fix"] == "A fix of mine!", got["fixes"]
        fixed = (job / "final" / "p001.jpg").read_bytes()
        assert fixed != before and out.read_bytes() != cbz_before
        with zipfile.ZipFile(out) as z:  # only that page changed in the CBZ
            assert z.read(z.namelist()[0]) == fixed and len(z.namelist()) == N, z.namelist()
        assert edits.load(job)["p001"][blk["key"]]["text"] == "A fix of mine!"
        assert b.chapter(full["id"])["detail"] == "Its translation is already there · 1 fix of yours"
        got = b.post(f"/api/chapter/{full['id']}/letter/1", {"drop": [blk["key"]], "job": jid})
        assert got["fixes"] == 0 and got["balloons"][0]["blocks"][0]["fix"] is None
        assert (job / "final" / "p001.jpg").read_bytes() != fixed and not (job / edits.FILE).exists()
        assert others == [(job / "final" / f).read_bytes() for f in sorted(os.listdir(job / "final")) if not f.startswith("p001")]
        b.post(f"/api/chapter/{full['id']}/remove")

    # --- the list between starts: a chapter that was running comes back stopped; closing while one runs
    demo_cbz(pc / "series" / "last.cbz")
    last = b.post("/api/add", {"root": 0, "paths": ["series/last.cbz"]})["state"]["chapters"][-1]["id"]
    b.post("/api/start")
    wait("the last chapter erasing", lambda: (b.chapter(last)["counts"] or [0, 0, 0])[2] >= 1)
    lib.quitting = True
    lib.shutdown()
    server.shutdown()
    server.server_close()
    saved = json.loads((home / "web.json").read_bytes())
    assert [c["state"] for c in saved["chapters"]] == ["stopped"] and saved["options"]["mode"] == "fast", saved
    saved["chapters"][0]["state"] = "running"  # (as when the app was killed)
    (home / "web.json").write_text(json.dumps(saved))
    (home / "uploads" / "leftover").mkdir()
    server, lib, access2 = start(home, jobs, [pc])
    b.port = server.server_address[1]
    c = b.chapter(last)  # (the cookie still holds: the browsers that gave the code are kept too)
    assert c["state"] == "stopped" and "when the web app closed" in c["detail"], c
    assert access2.code == access.code and not (home / "uploads" / "leftover").exists()
    assert not b.state()["active"] and b.state()["current"] is None  # nothing starts on its own
    b.post(f"/api/chapter/{last}/resume")
    wait("the last chapter done", lambda: b.chapter(last)["state"] == "done")
    assert any("resuming where it stopped" in ln for ln in b.get(f"/api/chapter/{last}/log")["lines"])
    assert b.post("/api/logout") and b.ask("GET", "/api/state")[0] == 401
    server.shutdown()
    server.server_close()
    assert web.Access(home / "access.json", new=True).code != access.code  # --new-code: every browser signs in again
    assert json.loads((home / "access.json").read_text())["sessions"] == {}

    # --- pages that are awkward pictures, and files that are no pictures at all
    from PIL import Image
    pics, odd = web.Pictures(room=200_000), TMP / "odd"
    odd.mkdir()
    Image.new("RGBA", (300, 400), (255, 0, 0, 0)).save(odd / "clear.png")
    Image.new("I;16", (300, 400), 40000).save(odd / "deep.png")
    Image.new("CMYK", (300, 400), (0, 0, 0, 0)).save(odd / "cmyk.jpg")
    Image.new("P", (300, 400), 3).save(odd / "palette.png")
    Image.new("RGB", (30, 40000), "white").save(odd / "strip.png")
    ex = Image.Exif()
    ex[0x0112] = 6
    Image.new("RGB", (400, 300), "white").save(odd / "turned.jpg", exif=ex)
    (odd / "broken.jpg").write_bytes(b"\xff\xd8 not a picture")
    with zipfile.ZipFile(odd / "in.cbz", "w") as z:
        z.write(odd / "clear.png", "a/clear.png")
    for name in ("clear.png", "deep.png", "cmyk.jpg", "palette.png", "strip.png", "turned.jpg"):
        data = pics.jpeg((str(odd / name), None, (1, 1)), web.THUMB, 78)
        assert data and data[:2] == b"\xff\xd8", name
        im = Image.open(io.BytesIO(data))
        assert im.width <= web.THUMB[0] and im.height <= web.THUMB[1], (name, im.size)
    assert min(Image.open(io.BytesIO(pics.jpeg((str(odd / "clear.png"), None, (1, 1)), web.THUMB))).getpixel((5, 5))) > 250
    assert pics.size((str(odd / "turned.jpg"), None, (1, 1))) == [300, 400]  # (as a viewer shows it: turned)
    assert pics.jpeg((str(odd / "in.cbz"), "a/clear.png", (1, 1)), web.COVER)[:2] == b"\xff\xd8"
    for src in ((str(odd / "broken.jpg"), None, (1, 1)), (str(odd / "none.jpg"), None, None),
                (str(odd / "in.cbz"), "missing.png", (1, 1)), (str(odd / "broken.jpg"), "x.png", (1, 1))):
        assert pics.jpeg(src, web.THUMB) is None and pics.size(src) is None, src
    assert pics.used <= pics.room or len(pics.kept) == 1, (pics.used, len(pics.kept))  # (the least used went)

    # --- the address as a QR code: a camera reads back what was written
    assert qr.matrix("x" * 107) is None and qr.terminal("x" * 107) == []
    try:
        import cv2
        import numpy as np
    except ImportError:
        cv2 = None
    for text in ("http://192.168.1.64:8765/#code=ABCD-EFGH", "a", "y" * 106):
        m = qr.matrix(text)
        assert len(m) == len(m[0]) and len(qr.terminal(text)) == (len(m) + 5) // 2, len(m)
        if cv2 is not None:
            img = np.pad(np.kron(1 - np.array(m, dtype=np.uint8), np.ones((8, 8), np.uint8)) * 255, 32, constant_values=255)
            assert cv2.QRCodeDetector().detectAndDecode(img)[0] == text, text
    shutil.rmtree(TMP)
    print("web_test: all checks passed" + ("" if cv2 is not None else " (the QR code was not read back: no OpenCV)"))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
