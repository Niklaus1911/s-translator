"""Review names: the names a chapter added to its names glossary (job.json's names_learned, as digests), shown with
the lines they came from, and corrected into the glossary (chapters.learned_names, chapters.fix_names); the web
app's endpoints behind it (web.Library) and the desktop app's window (gui_panels.NamesReview, offscreen); the lock
that keeps a chapter's learn and a save from undoing each other. No GPU, no network, a few seconds. Run from app/:
  .venv/bin/python -I tests/names_review_test.py
"""
import json
import os
import sys
import tempfile
import threading
import time
from pathlib import Path

APP = Path(__file__).resolve().parents[1]
os.environ["QT_QPA_PLATFORM"] = "offscreen"
os.environ["DBUS_SESSION_BUS_ADDRESS"] = "unix:path=/nonexistent"  # (no taskbar progress, no notifications)
sys.path.insert(0, str(APP))
import chapters  # noqa: E402
import pipeline  # noqa: E402
import translate  # noqa: E402

fails = []


def expect(name, ok):
    print(f"  {'ok  ' if ok else 'FAIL'} {name}")
    if not ok:
        fails.append(name)


def make_job(d, learned, script, glossary):
    """A finished job folder as the pipeline leaves it, for what Review names reads: job.json, with the names
    learned into `glossary` recorded by the pipeline's own pipeline.record_learned, and the script."""
    d.mkdir(parents=True)
    pages = [{"stem": s, "name": f"{s}.png", "ext": ".png", "file": f"{s}.png"} for s in script]
    (d / "job.json").write_text(json.dumps({"pages": pages}))
    if learned:
        pipeline.record_learned(d, glossary, {}, {k: "?" for k in learned})
    (d / "translation_final.json").write_text(json.dumps(script, ensure_ascii=False))
    return d


SCRIPT = {"p1": {"blocks": [{"src": "カイエン様、コモナへ！", "text": "Lady Kaien, to Komona!"}]},
          "p2": {"blocks": [{"src": "まったく", "text": "Honestly."}]},
          "p3": {"blocks": [{"src": "コモナの市長だ", "text": "I'm the mayor of Komona."},
                            {"src": "カイエソ", "alt": "カイエン", "text": "Kaien!"},
                            {"src": "カイエン！", "text": "Kaien!"}]}}


def shared(tmp):
    g = tmp / "series.json"
    g.write_text(json.dumps({"ペッパー": "Pepper", "カイエン": "Kaien", "コモナ": "Komona"}, ensure_ascii=False))
    os.chmod(g, 0o640)
    mode = g.stat().st_mode & 0o777  # (0o640; Windows keeps 0o666: it has only a read-only flag)
    job = make_job(tmp / "job", ["カイエン", "コモナ"], SCRIPT, g)
    got = chapters.learned_names(job, g)
    expect("the names the chapter added, as the glossary has them, the owner's own left out",
           [(n["name"], n["english"]) for n in got] == [("カイエン", "Kaien"), ("コモナ", "Komona")])
    kaien = got[0]
    expect("each with how many balloons have it (either reading) and the first two, in page order, as the reading "
           "that has it", kaien["uses"] == 3 and [ln["page"] for ln in kaien["lines"]] == [1, 3]
           and kaien["lines"][0] == {"page": 1, "src": "カイエン様、コモナへ！", "en": "Lady Kaien, to Komona!"}
           and kaien["lines"][1]["src"] == "カイエン")
    meta = json.loads((job / "job.json").read_text())
    hexes = [*meta["names_learned"], *meta["names_learned"][pipeline.digest(g.resolve())],
             *meta["names_glossary"], *meta["names_glossary"].values()]
    expect("job.json holds no page text: digests only (by the glossary's path, of the names added)",
           all(len(x) == 16 and set(x) <= set("0123456789abcdef") for x in hexes)
           and not any(k in json.dumps(meta, ensure_ascii=False) for k in ("カイエン", "コモナ", "Kaien")))
    other = tmp / "other.json"
    other.write_text(g.read_text())
    expect("the names learned into one glossary aren't another's to review (the chapter given another since)",
           chapters.learned_names(job, other) == [])
    pipeline.record_learned(job, other, {}, {"ペッパー": "Pepper"})
    expect("...and each glossary keeps its own",
           [n["name"] for n in chapters.learned_names(job, other)] == ["ペッパー"]
           and [n["name"] for n in chapters.learned_names(job, g)] == ["カイエン", "コモナ"])
    import gui_panels
    ch = chapters.Chapter("ch1", [tmp / "ch1.cbz"], "ch1", tmp, {"names": str(g)})
    (tmp / "ch1.en.cbz").write_bytes(b"x")
    ch.begin()
    ch.job = job  # (the front end finds it while the run goes)
    ch.heard("  translated 4/4")
    ch.ended(130, stopped=True)
    expect("a run stopped after learning names (the command says so only at the end): counted from the job",
           ch.state == chapters.STOPPED and ch.learned == 2)
    ch.begin()
    ch.job = job
    ch.heard("  done: ch1  (3 pages, 0.2 min)")
    ch.ended(0)
    expect("...and the resume that then adds none still offers Review names",
           ch.state == chapters.DONE and ch.learned == 2 and gui_panels.shown(ch, "names", True))
    ch.opts["names"] = ""
    expect("...but not once the chapter has no names glossary", not gui_panels.shown(ch, "names", True))
    into = pipeline.digest(g.resolve())
    for name, meta in (("names_learned null", {"pages": [], "names_learned": {into: None}}),
                       ("a nested object in the digests", {"pages": [], "names_learned": {into: [{"x": 1}, "ab"]}}),
                       ("names_learned a list", {"pages": [], "names_learned": [1, 2]}),
                       ("pages a number", {"pages": 3, "names_learned": {into: [pipeline.digest("カイエン")]}}),
                       ("a page whose stem is a list", {"pages": [{"stem": ["p1"]}],
                                                       "names_learned": {into: [pipeline.digest("カイエン")]}})):
        d = tmp / f"bad-{len(name)}-{name[:5]}"
        d.mkdir()
        (d / "job.json").write_text(json.dumps(meta))
        (d / "translation_final.json").write_text(json.dumps(SCRIPT, ensure_ascii=False))
        bad = chapters.Chapter("b", [tmp / "b.cbz"], "b", tmp, {"names": str(g)})
        bad.job = d
        try:
            got = (chapters.learned_names(d, g), chapters.learned_count(d, g), bad.recount_learned(),
                   pipeline.record_learned(d, g, {}, {"シチミ": "Shichimi"}))
            ok = isinstance(got[0], list) and isinstance(got[1], int)
        except Exception as e:  # noqa: BLE001
            ok, got = False, e
        expect(f"a damaged job.json ({name}): read without an error, written over cleanly", ok
               and pipeline.learned_of(json.loads((d / "job.json").read_text()), g) >= {pipeline.digest("シチミ")})
    g2 = tmp / "pending.json"
    g2.write_text(g.read_text())
    j2 = make_job(tmp / "job_pending", [], SCRIPT, g2)
    before_glossary = json.loads((j2 / "job.json").read_text()).get("names_glossary")
    pipeline.record_learned(j2, g2, {}, translate.would_learn(g2, {"シチミ": "Shichimi", "カイエン": "X"}),
                            glossary_too=False)
    translate.learn(g2, {"シチミ": "Shichimi"})  # (a stop here, before the pipeline's second record)
    expect("the names are recorded before they are written to the glossary: stopped in between, they are still "
           "to review, and the job's glossary record waits for them",
           [n["name"] for n in chapters.learned_names(j2, g2)] == ["シチミ"]
           and json.loads((j2 / "job.json").read_text()).get("names_glossary") == before_glossary)
    expect("a job that's gone: None", chapters.learned_names(tmp / "nojob", g) is None)
    expect("a job that added none, or a glossary without them: []",
           chapters.learned_names(make_job(tmp / "job0", [], SCRIPT, g), g) == []
           and chapters.learned_names(job, tmp / "missing.json") == [])
    expect("a damaged script: the names without lines",
           chapters.learned_names(make_job(tmp / "jobd", ["コモナ"], {"p1": {"blocks": None}}, g), g)
           == [{"name": "コモナ", "english": "Komona", "uses": 0, "lines": []}])

    moved = chapters.fix_names(g, {"カイエン": ["Kaien", "  Cayenne "], "コモナ": ["Komona", ""]})
    have = json.loads(g.read_text())
    expect("a correction and a name taken out are saved, the rest as it was",
           moved == [] and have == {"ペッパー": "Pepper", "カイエン": "Cayenne"})
    expect("the file keeps its mode, no temporary file is left",
           g.stat().st_mode & 0o777 == mode and not (tmp / "series.json.tmp").exists())
    before = g.read_bytes()
    expect("a name changed since it was shown: refused, nothing written",
           chapters.fix_names(g, {"カイエン": ["Kaien", "Cayen"], "ペッパー": ["Pepper", "Peppa"]}) == ["カイエン"]
           and g.read_bytes() == before)
    expect("a name taken out since it was shown: refused too",
           chapters.fix_names(g, {"コモナ": ["Komona", "Comona"]}) == ["コモナ"] and g.read_bytes() == before)
    for bad in ({"a": "b"}, {"a": ["b"]}, ["a"]):
        try:
            chapters.fix_names(g, bad)
            raised = False
        except ValueError:
            raised = True
        expect(f"changes that aren't a list of corrections ({bad!r}): ValueError", raised and g.read_bytes() == before)
    shipped = APP / "glossaries" / "pepper_carrot.zh.json"
    sb = shipped.read_bytes()
    try:
        chapters.fix_names(shipped, {"小辣椒": ["Pepper", "Peppa"]})
        raised = False
    except ValueError:
        raised = True
    expect("a glossary that ships with the app is never written", raised and shipped.read_bytes() == sb)

    # the lock: a chapter's learn waits for a save under way (and the other way round), so neither undoes the other
    done = []
    with translate.glossary_lock(g):
        t = threading.Thread(target=lambda: done.append(translate.learn(g, {"シチミ": "Shichimi"})))
        t.start()
        time.sleep(0.3)
        waited = not done
        have = json.loads(g.read_text())
        have["ペッパー"] = "Pepper!"  # (a save in the middle of it)
        translate.write_glossary(g, have)
    t.join(5)
    expect("learn waits while the glossary's lock is held, then adds to what was saved",
           waited and done == [{"シチミ": "Shichimi"}]
           and json.loads(g.read_text()) == {"ペッパー": "Pepper!", "カイエン": "Cayenne", "シチミ": "Shichimi"})
    return g, job


def web(tmp):
    """Over HTTP, as the page asks: the web app in this process, signed in with its code."""
    import hashlib
    import http.client
    import threading as th
    import web
    web.deepseek_key = lambda: True  # (the row's state doesn't look at the repo's .env)
    web.provider = lambda: {"host": "api.example"}
    server, lib, access = web.serve(tmp / "web", tmp / "jobs", "127.0.0.1", 0, [])
    th.Thread(target=server.serve_forever, daemon=True).start()
    cookie = []

    def ask(method, path, body=None, own=True):
        c = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=30)
        hd = {"Cookie": cookie[0]} if cookie else {}
        if own and method != "GET":
            hd["X-S-Translator"] = "1"
        data = None
        if body is not None:
            data, hd["Content-Type"] = json.dumps(body).encode(), "application/json"
        c.request(method, path, body=data, headers=hd)
        r = c.getresponse()
        got = r.read()
        if r.getheader("Set-Cookie"):
            cookie[:] = [r.getheader("Set-Cookie").split(";")[0]]
        c.close()
        return r.status, json.loads(got) if got else None
    try:
        assert ask("POST", "/api/login", {"code": access.shown})[0] == 200
        lib.next = lambda: None  # (Translate again: the command isn't started)
        g = lib.own_names / "series.json"
        g.write_text(json.dumps({"カイエン": "Kaien", "コモナ": "Komona"}, ensure_ascii=False))
        other = lib.own_names / "other.json"
        other.write_text(g.read_text())
        (tmp / "ch1.en.cbz").write_bytes(b"x")
        ch = web.WebChapter("ch1", [tmp / "ch1.cbz"], "ch1", tmp, {"names": str(g)}, state=chapters.DONE, learned=2)
        ch.job = make_job(tmp / "webjob", ["カイエン", "コモナ"], SCRIPT, g)
        shipped = web.WebChapter("ch2", [tmp / "ch2.cbz"], "ch2", tmp,
                                 {"names": str(APP / "glossaries" / "pepper_carrot.zh.json")}, state=chapters.DONE)
        with lib.lock:
            lib.chapters += [ch, shipped]
        url = f"/api/chapter/{ch.id}/names"
        row = next(r for r in ask("GET", "/api/state")[1]["chapters"] if r["id"] == ch.id)
        expect("web: the row says the chapter has names to review", row["learned"] == 2)
        code, v = ask("GET", url)
        expect("web: Review names lists them with their lines",
               code == 200 and v["glossary"] == "series" and v["own"]
               and [n["name"] for n in v["names"]] == ["カイエン", "コモナ"] and v["names"][0]["lines"])
        f, job_token = v["file"], v["job"]
        stale_job = ch.job
        ch.job = tmp / "other-job"
        rejected, _ = ask("POST", url, {"changes": {"カイエン": ["Kaien", "Wrong"]}, "file": f, "job": job_token})
        ch.job = stale_job
        expect("web: a stale job token cannot save or requeue names",
               rejected == 409 and json.loads(g.read_text())["カイエン"] == "Kaien")
        expect("web: a change needs the app's own header",
               ask("POST", url, {"changes": {"カイエン": ["Kaien", "X"]}, "file": f, "job": job_token}, own=False)[0] == 403
               and json.loads(g.read_text())["カイエン"] == "Kaien")
        code, _ = ask("POST", url, {"changes": {"カイエン": ["Kaien", "Cayenne\u0007"]}, "file": f, "job": job_token})
        expect("web: a correction is saved, as plain text", code == 200 and json.loads(g.read_text())["カイエン"] == "Cayenne")
        code, data = ask("POST", url, {"changes": {"カイエン": ["Kaien", "Kayen"]}, "file": f, "job": job_token})
        expect("web: a name changed since the review was opened: refused (409)",
               code == 409 and "changed" in data["error"] and json.loads(g.read_text())["カイエン"] == "Cayenne")
        for bad in ("x", {"a": "b"}, {"a": ["b", 3]}, None):
            expect(f"web: {bad!r} is no list of corrections (400)",
                   ask("POST", url, {"changes": bad, "file": f, "job": job_token})[0] == 400)
        ch.opts["names"] = str(other)  # (the chapter given another glossary since the review was opened)
        before = (g.read_bytes(), other.read_bytes())
        code, data = ask("POST", url, {"changes": {"コモナ": ["Komona", "Comona"]}, "file": f, "job": job_token})
        expect("web: the chapter has another glossary since: refused (409), neither file written",
               code == 409 and (g.read_bytes(), other.read_bytes()) == before)
        ch.opts["names"] = str(g)
        code, _ = ask("POST", url, {"changes": {"コモナ": ["Komona", "Comona"]}, "again": True, "file": f, "job": job_token})
        expect("web: Save and translate again queues the chapter to translate again",
               code == 200 and ch.state == chapters.QUEUED and ch.force
               and json.loads(g.read_text())["コモナ"] == "Comona")
        sb = (APP / "glossaries" / "pepper_carrot.zh.json").read_bytes()
        code, _ = ask("POST", f"/api/chapter/{shipped.id}/names", {"changes": {"小辣椒": ["Pepper", "Peppa"]},
                      "file": web.file_version_of_path(Path(shipped.opts["names"]))})
        expect("web: a shipped glossary is not changed",
               code != 200 and (APP / "glossaries" / "pepper_carrot.zh.json").read_bytes() == sb)
        expect("web: only a finished chapter's names are reviewed", ask("GET", url)[0] != 200)
        real, seen = Path.read_bytes, []

        def then_learned(self):  # (a chapter learns a name right after the editor read the file)
            data = real(self)
            if self == g and not seen:
                seen.append(data)
                g.write_text(json.dumps({**json.loads(data), "シチミ": "Shichimi"}, ensure_ascii=False))
            return data
        Path.read_bytes = then_learned
        try:
            code, gl = ask("GET", "/api/glossary/own/series")
        finally:
            Path.read_bytes = real
        expect("web: the glossary editor's version is of the names it was given, though the file changed right after",
               code == 200 and seen and gl["version"] == hashlib.sha256(seen[0]).hexdigest()[:16]
               and "シチミ" not in gl["names"] and gl["version"] != hashlib.sha256(g.read_bytes()).hexdigest()[:16])
        code, data = ask("POST", "/api/glossary", {"name": "series", "names": gl["names"], "use": False,
                                                   "version": gl["version"]})
        expect("...so its save is refused, and the name learned meanwhile stays",
               code == 409 and "シチミ" in json.loads(g.read_text()))
        ch2 = web.WebChapter("ch3", [tmp / "ch3.cbz"], "ch3", tmp, {"names": str(g)}, state=chapters.DONE)
        ch2.job = make_job(tmp / "webjob3", ["カイエン"], SCRIPT, g)
        ch2.recount_learned()
        lib.give_opts(ch2, {**ch2.opts, "names": str(other)})
        n_other = ch2.learned
        lib.give_opts(ch2, {**ch2.opts, "names": str(g)})
        expect("web: given another glossary, the row counts the names learned into that one (none), and back",
               n_other == 0 and ch2.learned == 1)
    finally:
        lib.quitting = True
        lib.shutdown()
        server.shutdown()


def desktop(tmp):
    from gui_qt import QtWidgets
    import gui_panels
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([sys.argv[0]])
    g = tmp / "desk.json"
    g.write_text(json.dumps({"カイエン": "Kaien", "コモナ": "Komona"}, ensure_ascii=False))
    job = make_job(tmp / "deskjob", ["カイエン", "コモナ"], SCRIPT, g)
    ch = chapters.Chapter("ch1", [tmp / "ch1.cbz"], "ch1", tmp, {"names": str(g)}, state=chapters.DONE, learned=2)
    acted = []

    class Main(QtWidgets.QWidget):
        chapters = [ch]

        def job_of(self, c):
            return job

        def on_action(self, c, key):
            acted.append(key)
    main = Main()
    expect("desktop: the row offers Review names for a chapter that added names, not for one that added none",
           gui_panels.shown(ch, "names", True) and not gui_panels.shown(
               chapters.Chapter("c", [tmp / "c.cbz"], "c", tmp, {}, state=chapters.DONE), "names", True))
    w = gui_panels.NamesReview(main)
    w.open(ch, job)
    app.processEvents()
    expect("desktop: one field per name, filled with the glossary's English",
           {k: ed.text() for k, (_, ed) in w.fields.items()} == {"カイエン": "Kaien", "コモナ": "Komona"})
    texts = [lab.text() for lab in w.area.widget().findChildren(QtWidgets.QLabel)]
    expect("desktop: each with the lines it came from", any(t.startswith("Page 1: カイエン様、コモナへ！") for t in texts))
    w.fields["カイエン"][1].setText("Cayenne")
    w.save()
    expect("desktop: Save writes the correction and says this chapter keeps its English",
           json.loads(g.read_text())["カイエン"] == "Cayenne" and "until it is translated again" in w.status.text())
    g.write_text(json.dumps({"カイエン": "Cayenne", "コモナ": "Comona"}, ensure_ascii=False))  # (changed meanwhile)
    w.fields["コモナ"][1].setText("Komona City")
    w.save()
    expect("desktop: a name changed since it was shown is not saved, and is shown again as it is now",
           "Not saved" in w.status.text() and w.fields["コモナ"][1].text() == "Comona"
           and json.loads(g.read_text())["コモナ"] == "Comona")
    other = tmp / "desk_other.json"
    other.write_text(json.dumps({"コモナ": "Comona"}, ensure_ascii=False))
    w.open(ch, job)
    ch.opts["names"] = str(other)  # (the chapter given another glossary while the window is open)
    w.fields["コモナ"][1].setText("")
    w.save(again=True)
    expect("desktop: saved into the glossary it showed; the chapter, finished but on another glossary now, isn't "
           "translated again", "コモナ" not in json.loads(g.read_text())
           and json.loads(other.read_text()) == {"コモナ": "Comona"} and acted == []
           and "another names glossary" in w.status.text())
    ch.opts["names"], ch.state = str(g), chapters.DONE
    w.open(ch, job)
    ch.opts["target"] = "fr"
    w.save(again=True)
    expect("desktop: a stale English review never requeues a French translation",
           acted == [] and "different language or job" in w.status.text())
    ch.opts["target"], ch.state = "en", chapters.RUNNING
    w.open(ch, job)
    w.save(again=True)
    expect("desktop: while the chapter runs, not queued again", acted == [] and "being translated" in w.status.text())
    ch.state = chapters.DONE
    Main.chapters = []  # (removed from the list while its review stays open)
    w.open(ch, job)
    w.save(again=True)
    expect("desktop: a chapter no longer in the list is not translated again (another chapter would start)",
           acted == [] and "no longer in the list" in w.status.text())
    Main.chapters = [ch]
    w.open(ch, job)
    w.fields["カイエン"][1].setText("Cayenne!")
    w.save(again=True)
    expect("desktop: Save and translate again translates the finished chapter again",
           json.loads(g.read_text())["カイエン"] == "Cayenne!" and acted == ["again"])
    w.open(ch, None)
    expect("desktop: a job that's gone is said, with nothing to save",
           "job is gone" in w.intro.text() and not w.fields and not w.save_b.isVisibleTo(w))
    w.close()


def main():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        shared(tmp)
        web(tmp)
        desktop(tmp)
    print("names review test:", "FAILED: " + "; ".join(fails) if fails else "all passed")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
