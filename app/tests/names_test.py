"""Names within a chapter (translate.py, DeepSeek). A page's reply lists the names it used; later pages that hold
one of them get it as the spelling to use, so a name keeps the English it got first (a city was "Kemo" on page 1
and "Kokomona" from page 3). The shortening step keeps them too (a spell's name once became "Gravitatio...
something!"). No GPU, no network: DeepSeek and the grouping are stand-ins. Run from app/:
  .venv/bin/python -I tests/names_test.py
"""
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import group  # noqa: E402
import translate  # noqa: E402

fails = []


def expect(name, ok):
    print(f"  {'ok  ' if ok else 'FAIL'} {name}")
    if not ok:
        fails.append(name)


def main():
    # the parts
    said = {"1": "Why can I see the city of Kemo?", "2": "Carrot! Wait..."}
    text = "可我为什么能从窗口看到科魔那城市呢 萝卜头！等一下"
    got = translate.used_names({"科魔那": "Kemo", "萝卜头": " Carrot ", "松鼠尾": "Squirrel's End", "魔药": "Potion",
                                "Kemo": "Kemo", "等一下": 7, "可我为什么能从窗口看到科魔那城市呢 萝卜头！等一下": "Why"}, text, said)
    expect("a reply's names are kept only where the name is in the page's text and its English in a balloon",
           got == {"科魔那": "Kemo", "萝卜头": "Carrot"})
    expect("the English counts as a word of its own, not inside another",
           translate.used_names({"凛": "Rin", "萝卜头": "carrot"}, "凛 萝卜头", {"1": "During the night, Carrot's gone."})
           == {"萝卜头": "carrot"})
    expect("a reply without the list, or with something else there, gives no names",
           translate.used_names(None, text, said) == {} and translate.used_names(["科魔那"], text, said) == {})
    names = {"科魔那": "Kemo", "小辣椒": "Pepper", "藏红花": "Saffron"}
    expect("a page gets the earlier names that are in its text, and the owner's list whole",
           translate.name_list(names, {"香菜叶": "Coriander"}, "来自科魔那本土的魔女藏红花")
           == {"科魔那": "Kemo", "藏红花": "Saffron", "香菜叶": "Coriander"})
    expect("the owner's English wins over an earlier page's",
           translate.name_list(names, {"科魔那": "Komona"}, "科魔那市长") == {"科魔那": "Komona"})
    expect("no names so far: the owner's list as before",
           translate.name_list(None, {"a": "b"}, "x") == {"a": "b"} and translate.name_list({}, {}, "x") == {})
    seen = {"科魔那": "Kemo"}
    translate.remember(seen, {"names": {"科魔那": "Kokomona", "藏红花": "Saffron"}})
    translate.remember(seen, {"blocks": []})
    expect("the chapter's list: a name keeps the English it got first", seen == {"科魔那": "Kemo", "藏红花": "Saffron"})

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        # three pages through translate.py: the city on pages 1 and 3, not on page 2
        pages = {"p1": ["可我为什么能看到科魔那城市呢？"], "p2": ["让我看看你带的是哪瓶魔药"],
                 "p3": ["身为科魔那市长，我宣布大赛开始！", "欢迎藏红花！"]}
        for stem, lines in pages.items():
            d = tmp / "crops" / stem
            d.mkdir(parents=True)
            files = [f"{i}.png" for i in range(len(lines))]
            (d / "boxes.json").write_text(json.dumps([{"file": f, "box": [10, 100 * i, 200, 100 * i + 60]}
                                                      for i, f in enumerate(files)]))
            (d / "ocr_routed.json").write_text(json.dumps({f: {"lang": "zh", "text": t} for f, t in zip(files, lines)},
                                                          ensure_ascii=False))
        translate.CROPS, translate.ERASE = tmp / "crops", tmp / "erase"
        group.group_blocks = lambda stem: [{"files": [f"{i}.png"]} for i in range(len(pages[stem]))]
        replies = {"可我为什么能看到科魔那城市呢？": "Why can I see the city of Kemo?",
                   "让我看看你带的是哪瓶魔药": "Let me see which potion you brought.",
                   "身为科魔那市长，我宣布大赛开始！": "As mayor of {city}, I declare the contest open!",
                   "欢迎藏红花！": "Welcome, Saffron!"}
        asked = []

        def chat(messages, *a, **k):
            u = json.loads(messages[1]["content"])
            asked.append(u)
            city = u["name_list"].get("科魔那", "Kokomona")  # the model follows the list; without it, another spelling
            out = {k: replies[b["text"]].format(city=city) for k, b in u["balloons"].items()}
            src = " ".join(b["text"] for b in u["balloons"].values())
            out["names"] = {n: e for n, e in (("科魔那", "Kokomona" if "市长" in src else "Kemo"), ("藏红花", "Saffron"),
                                              ("月落之国", "Moonfall")) if n in src}
            return out
        translate.ds_chat = chat
        out = tmp / "t.json"
        translate.main(["--out", str(out), "--backend", "deepseek", *pages])
        script = json.loads(out.read_text())
        expect("page 1 is asked with no names and its entry records the one it used",
               asked[0]["name_list"] == {} and script["p1"].get("names") == {"科魔那": "Kemo"})
        expect("page 2 doesn't hold the name: it isn't sent, and the entry has no list",
               asked[1]["name_list"] == {} and "names" not in script["p2"])
        expect("page 3 holds it: it is sent, and the English follows page 1",
               asked[2]["name_list"] == {"科魔那": "Kemo"}
               and script["p3"]["blocks"][0]["text"] == "As mayor of Kemo, I declare the contest open!")
        expect("a spelling the reply claims but the page doesn't show is not recorded",
               script["p3"].get("names") == {"藏红花": "Saffron"})
        asked.clear()
        (tmp / "g.json").write_text(json.dumps({"科魔那": "Komona"}, ensure_ascii=False))
        translate.main(["--out", str(out), "--backend", "deepseek", "--glossary", str(tmp / "g.json"), "p3"])
        expect("the owner's name list goes whole, as before", asked[0]["name_list"] == {"科魔那": "Komona"})

        # a reply with source characters left in its English: that balloon is asked again, with the same names
        asked.clear()

        def half(messages, *a, **k):
            asked.append(json.loads(messages[1]["content"]))
            if len(asked) == 1:
                return {"1": "As mayor of Kemo市, I declare it open!", "2": "Welcome, Saffron!"}
            return {"1": "As mayor of Kemo, I declare it open!"}
        translate.ds_chat = half
        e = translate.translate_page("p3", {}, "", [], {"科魔那": "Kemo"})
        expect("a balloon translated again on its own gets the names too, and a reply without a list is fine",
               len(asked) == 2 and asked[1]["name_list"] == {"科魔那": "Kemo"} and "names" not in e
               and e["blocks"][0]["text"] == "As mayor of Kemo, I declare it open!")

        # the shortening step
        entry = {"translator": "deepseek-flash", "names": {"그라위타티오나스 스히엘두스": "Gravitatio Onus Scutum",
                                                            "アビドス高校": "Abydos High"},
                 "blocks": [{"files": ["0.png"], "src": "x", "text": "Gravitatio Onus Scutum!"},
                            {"files": ["1.png"], "src": "y", "text": "We're starting the meeting to save Abydos High!"}]}
        d = tmp / "crops" / "s"
        d.mkdir()
        (d / "boxes.json").write_text(json.dumps([{"file": "0.png", "box": [0, 0, 100, 50]},
                                                  {"file": "1.png", "box": [0, 100, 100, 150]}]))
        lay = [{"box": [0, 0, 100, 50], "tight": True, "size": 20, "page_size": 40},
               {"box": [0, 100, 100, 150], "tight": True, "size": 20, "page_size": 40}]
        asked.clear()
        answers = ["Starting the meeting!", "Meeting to save Abydos High!"]

        def shorter(messages, *a, **k):
            asked.append(json.loads(messages[1]["content"]))
            return {"text": answers[len(asked) - 1]}
        translate.ds_chat = shorter
        n = translate.shorten_page("s", entry, lay)
        expect("a block that is nothing but a name is not asked to get shorter",
               len(asked) == 1 and entry["blocks"][0]["text"] == "Gravitatio Onus Scutum!")
        expect("the request names what must stay", asked[0].get("names") == ["Abydos High"])
        expect("a shorter line that lost the name is not taken",
               n == 0 and entry["blocks"][1]["text"] == "We're starting the meeting to save Abydos High!")
        n = translate.shorten_page("s", entry, lay)
        expect("one that kept it is", n == 1 and entry["blocks"][1]["text"] == "Meeting to save Abydos High!"
               and entry["blocks"][1]["longer"] == "We're starting the meeting to save Abydos High!")
        plain = {"translator": "deepseek-flash",
                 "blocks": [{"files": ["1.png"], "src": "y", "text": "We're starting the meeting right now!"}]}
        asked.clear()
        answers[:] = ["Meeting starts now!"]
        n = translate.shorten_page("s", plain, lay)
        expect("a page without names is shortened as before",
               n == 1 and "names" not in asked[0] and plain["blocks"][0]["text"] == "Meeting starts now!")
    print("all passed" if not fails else f"{len(fails)} FAILED: {fails}")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
