"""Names from chapter to chapter (translate.learn): the names a chapter used that its names glossary doesn't hold yet
are added to it, so the next chapter with that glossary spells them the same; what the glossary holds is never
changed, and the glossaries that ship with the app are left alone. No GPU, no network: DeepSeek and the grouping
are stand-ins. Run from app/:
  .venv/bin/python -I tests/series_names_test.py
"""
import contextlib
import io
import json
import os
import sys
import tempfile
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import group  # noqa: E402
import pipeline  # noqa: E402
import translate  # noqa: E402

fails = []


def expect(name, ok):
    print(f"  {'ok  ' if ok else 'FAIL'} {name}")
    if not ok:
        fails.append(name)


def files(folder):  # (Windows' glossary lock is a file of its own that stays, by design: runtime_os.folder_lock)
    return [f.name for f in folder.iterdir() if f.name != ".s-translator-glossary.lock"]


def main():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        g = tmp / "series.json"
        g.write_text(json.dumps({"カイエン": "Cayenne"}, ensure_ascii=False))
        os.chmod(g, 0o600)
        mode = g.stat().st_mode & 0o777  # (0o600; Windows keeps 0o666: it has only a read-only flag)
        n = len(translate.learn(g, {"カイエン": "Kaien", "コモナ": "Komona", "ペッパー": "Pepper"}))
        have = json.loads(g.read_text())
        expect("the names it lacks are added, and counted",
               n == 2 and have == {"カイエン": "Cayenne", "コモナ": "Komona", "ペッパー": "Pepper"})
        expect("what the glossary holds is never changed (the owner's Cayenne stays)", have["カイエン"] == "Cayenne")
        expect("the file keeps its mode, and no temporary file is left",
               g.stat().st_mode & 0o777 == mode and files(tmp) == ["series.json"])
        before = g.read_bytes()
        expect("nothing new: nothing is written", translate.learn(g, {"コモナ": "Comona"}) == {}
               and g.read_bytes() == before)
        for bad in ("[1, 2]", "not json", '{"chapters": [], "version": 2}'):
            (tmp / "bad.json").write_text(bad)
            expect(f"a file that isn't a glossary ({bad}) is left alone",
                   translate.learn(tmp / "bad.json", {"コモナ": "Komona"}) == {}
                   and (tmp / "bad.json").read_text() == bad)
        expect("a name with an honorific is not learned (its English carries a guess: Lord or Lady)",
               translate.learn(g, {"ワサビ様": "Lord Wasabi", "ワサビ": "Wasabi"}) == {"ワサビ": "Wasabi"}
               and "ワサビ様" not in json.loads(g.read_text()) and json.loads(g.read_text())["ワサビ"] == "Wasabi")
        ro = tmp / "ro"
        ro.mkdir()
        (ro / "g.json").write_text("{}")
        # (Windows ignores a folder's read-only flag: there the glossary itself is read-only, which replacing honours)
        locked = ro / "g.json" if os.name == "nt" else ro
        os.chmod(locked, 0o400 if os.name == "nt" else 0o500)
        try:
            translate.learn(ro / "g.json", {"コモナ": "Komona"})
            raised = False
        except OSError:
            raised = True
        os.chmod(locked, 0o600 if os.name == "nt" else 0o700)
        expect("a glossary that can't be written: OSError, and the file as it was, no temporary file",
               raised and (ro / "g.json").read_text() == "{}" and files(ro) == ["g.json"])
        expect("a glossary that isn't there is not made", translate.learn(tmp / "none.json", {"a": "b"}) == {}
               and not (tmp / "none.json").exists())
        shipped = ROOT / "glossaries" / "pepper_carrot.zh.json"
        before = shipped.read_bytes()
        expect("a glossary that ships with the app is left alone",
               translate.learn(shipped, {"新名字": "Newname"}) == {} and shipped.read_bytes() == before)

        # two chapters through translate.py with one glossary: the second spells the name as the first did
        pages = {"c1p1": ["カイエン様、コモナへ！"], "c2p1": ["コモナの市長だ"]}
        for stem, lines in pages.items():
            d = tmp / "crops" / stem
            d.mkdir(parents=True)
            (d / "boxes.json").write_text(json.dumps([{"file": "0.png", "box": [10, 10, 200, 70]}]))
            (d / "ocr_routed.json").write_text(json.dumps({"0.png": {"lang": "ja", "text": lines[0]}},
                                                          ensure_ascii=False))
        translate.CROPS, translate.ERASE = tmp / "crops", tmp / "erase"
        group.group_blocks = lambda stem: [{"files": ["0.png"]}]
        asked = []

        def chat(messages, *a, **k):
            u = json.loads(messages[1]["content"])
            asked.append(u)
            city = u["name_list"].get("コモナ", "Comona" if len(asked) > 1 else "Komona")  # another spelling unless told
            src = u["balloons"]["1"]["text"]
            if "カイエン" in src:
                return {"1": f"Master Cayenne, to {city}!", "names": {"カイエン": "Cayenne", "コモナ": city}}
            return {"1": f"I'm the mayor of {city}.", "names": {"コモナ": city}}
        translate.ds_chat = chat
        g.write_text(json.dumps({"カイエン": "Cayenne"}, ensure_ascii=False))
        translate.main(["--out", str(tmp / "c1.json"), "--backend", "deepseek", "--glossary", str(g), "c1p1"])
        expect("chapter 1 adds the name it used to the glossary",
               json.loads(g.read_text()) == {"カイエン": "Cayenne", "コモナ": "Komona"})
        translate.main(["--out", str(tmp / "c2.json"), "--backend", "deepseek", "--glossary", str(g), "c2p1"])
        expect("chapter 2 is given that spelling, and keeps it",
               asked[-1]["name_list"].get("コモナ") == "Komona"
               and json.loads((tmp / "c2.json").read_text())["c2p1"]["blocks"][0]["text"] == "I'm the mayor of Komona.")
        expect("the names are added at the end of the glossary (where the web app's editor shows them last)",
               list(json.loads(g.read_text())) == ["カイエン", "コモナ"])
        # a page whose translation failed in part (a balloon left out twice): the pipeline fails it, so its names
        # are not learned, by translate.py on its own either
        pages2 = {"c3p1": ["ペッパー！", "トリーアだ"]}
        d = tmp / "crops" / "c3p1"
        d.mkdir(parents=True)
        (d / "boxes.json").write_text(json.dumps([{"file": f"{i}.png", "box": [10, 100 * i, 200, 100 * i + 60]}
                                                  for i in range(2)]))
        (d / "ocr_routed.json").write_text(json.dumps({f"{i}.png": {"lang": "ja", "text": t}
                                                       for i, t in enumerate(pages2["c3p1"])}, ensure_ascii=False))
        group.group_blocks = lambda stem: [{"files": [f"{i}.png"]} for i in range(len(pages2.get(stem, ["x"])))]
        translate.ds_chat = lambda messages, *a, **k: {"1": "Pepper!", "names": {"ペッパー": "Pepper"}}
        before = g.read_text()
        translate.main(["--out", str(tmp / "c3.json"), "--backend", "deepseek", "--glossary", str(g), "c3p1"])
        expect("a page that failed in part teaches the glossary nothing", g.read_text() == before)
    resume_checks()
    app_checks()
    print("series names test:", "FAILED: " + "; ".join(fails) if fails else "all passed")
    return 1 if fails else 0


def app_checks():
    """The desktop and web apps: the command's count of names added reaches the chapter's note (chapters.py)."""
    import chapters
    import cli
    with tempfile.TemporaryDirectory() as tmp:
        ch = chapters.Chapter("ch1.cbz", [Path(tmp) / "ch1.cbz"], "ch1", tmp, {"names": str(Path(tmp) / "g.json")})
        ch.out.write_bytes(b"translated")
        ch.begin()
        for line in ("  done: chapter 1  (4 pages, 1.2 min)", "    " + cli.names_line(2)):
            ch.heard(line)
        ch.ended(0)
        expect("the chapter's note says how many names were added, and where to check them; the row offers "
               "Review names", ch.state == chapters.DONE and ch.learned == 2
               and "2 new names added to the names glossary (Review names shows them)" in ch.note)
        ch.begin()
        ch.heard("  done: chapter 1  (4 pages, 1.2 min)")
        ch.ended(0)
        expect("...and nothing when none were (the names added before still to review)",
               "names" not in ch.note and ch.learned == 2)
    expect("one name: said so", cli.names_line(1) == "1 new name added to the names glossary")


class Reached(Exception):
    """The pipeline got past deciding whether to translate again (it would now load the models)."""


def resume_checks():
    """A job records the glossary it was translated with (job.json's names_glossary). On resume, a glossary that only
    gained names since (another chapter of the series learned into it, or a hand) is no other setting; a name
    changed or removed is, as before. No GPU job: the pipeline is stopped before anything loads."""
    def stop(*a, **k):
        raise Reached
    forgot = []
    real = (pipeline.Status, pipeline.forget_translation)
    pipeline.Status, pipeline.forget_translation = stop, lambda job, prog: forgot.append(job) or 0
    try:
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            pages = tmp / "ch"
            pages.mkdir()
            Image.new("RGB", (64, 64), "white").save(pages / "001.png")
            g = tmp / "g.json"

            def resume(name, recorded, now, record=True, translated="", alt="", translator="deepseek", script=None):
                j = tmp / name
                (j / "progress").mkdir(parents=True)
                (j / ".pipeline-job").touch()
                g.write_text(json.dumps(recorded, ensure_ascii=False))
                opts = {"art": "lama", "flux_steps": None, "translator": translator, "think": False, "about": "",
                        "format": "same", "private": False, "names": pipeline.sha256_of([str(g)]), "script": None}
                meta = {"sha256": pipeline.sha256_of([str(pages)]), "options": opts, "revs": pipeline.STEP_REVS,
                        "pages": [{"stem": "001", "name": "001.png", "ext": ".png", "file": "001.png"}]}
                if record:
                    meta["names_glossary"] = pipeline.name_digests(recorded)
                (j / "translation.json").write_text(json.dumps(script or
                    {"001": {"blocks": [{"src": translated or "ペッパー！", "text": "Pepper!",
                                         **({"alt": alt} if alt else {})}]}}, ensure_ascii=False))
                (j / "job.json").write_text(json.dumps(meta, ensure_ascii=False))
                g.write_text(json.dumps(now, ensure_ascii=False))
                forgot.clear()
                try:
                    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                        pipeline.main([str(pages), "--job", str(j), "--resume", "--names", str(g),
                                       "--translator", translator])
                except Reached:
                    pass
                return bool(forgot), json.loads((j / "job.json").read_text()).get("names_glossary")
            again, _ = resume("same", {"コモナ": "Komona"}, {"コモナ": "Komona"})
            expect("resumed with the same glossary: not translated again", not again)
            again, _ = resume("added", {"コモナ": "Komona"}, {"コモナ": "Komona", "カイエン": "Cayenne"})
            expect("the glossary gained a name (another chapter learned into it): not translated again", not again)
            again, kept = resume("changed", {"コモナ": "Komona"}, {"コモナ": "Comona"})
            expect("a name changed in it: translated again, and the job records the glossary now (as digests: no page "
                   "text in job.json)", again and kept == pipeline.name_digests({"コモナ": "Comona"})
                   and "コモナ" not in json.dumps(kept, ensure_ascii=False))
            again, _ = resume("added_held", {"コモナ": "Komona"}, {"コモナ": "Komona", "カイエン": "Kaien"},
                              translated="カイエン様、ありがとう")
            expect("a name added that the pages already translated hold: translated again (they spelled it their way)",
                   again)
            again, _ = resume("added_in_alt", {"コモナ": "Komona"}, {"コモナ": "Komona", "카이엔": "Cayenne"},
                              translated="카이언 님", alt="카이엔 님")
            expect("...also when only the second OCR reading holds it (the request sends both readings)", again)
            again, _ = resume("alt_hymt", {"コモナ": "Komona"}, {"コモナ": "Komona", "카이엔": "Cayenne"},
                              translated="카이언 님", alt="카이엔 님", translator="hymt")
            expect("...but not for Hy-MT2, whose requests never had the second reading", not again)
            again, _ = resume("damaged", {"コモナ": "Komona"}, {"コモナ": "Komona", "カイエン": "Kaien"},
                              script={"001": {"blocks": None}})
            expect("a damaged translation.json: translated again, no crash", again)
            again, _ = resume("removed", {"コモナ": "Komona", "カイエン": "Cayenne"}, {"コモナ": "Komona"})
            expect("a name removed from it: translated again", again)
            again, _ = resume("old", {"コモナ": "Komona"}, {"コモナ": "Komona", "カイエン": "Cayenne"}, record=False)
            expect("a job from before that records no glossary: any change translates again, as before", again)
    finally:
        pipeline.Status, pipeline.forget_translation = real


if __name__ == "__main__":
    sys.exit(main())
