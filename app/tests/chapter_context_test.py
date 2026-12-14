"""A page's context within the chapter (translate.py, DeepSeek): the earlier pages' source text and the English they
were given (translate.earlier), not only the previous page's English. Hy-MT2 still gets the previous page's English.
No GPU, no network: DeepSeek, Hy-MT2 and the grouping are stand-ins. Run from app/:
  .venv/bin/python -I tests/chapter_context_test.py
"""
import io
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import group  # noqa: E402
import translate  # noqa: E402

real_chat = translate.chat

fails = []


def expect(name, ok):
    print(f"  {'ok  ' if ok else 'FAIL'} {name}")
    if not ok:
        fails.append(name)


def page(n, lines):
    return {"blocks": [{"src": f"s{n}.{i}", "text": f"e{n}.{i}"} for i in range(lines)]}


def main():
    # the parts
    expect("the first page has no context", translate.earlier([]) == [])
    ctx = translate.earlier([page(1, 2), page(2, 1)])
    expect("earlier pages oldest first, each balloon's source and English",
           ctx == [[{"text": "s1.0", "en": "e1.0"}, {"text": "s1.1", "en": "e1.1"}], [{"text": "s2.0", "en": "e2.0"}]])
    many = [page(n, 2) for n in range(12)]
    ctx = translate.earlier(many)
    expect(f"at most {translate.EARLIER_PAGES} pages, the last ones",
           len(ctx) == translate.EARLIER_PAGES and ctx[0][0]["text"] == f"s{12 - translate.EARLIER_PAGES}.0"
           and ctx[-1][-1]["text"] == "s11.1")
    big = [page(n, 50) for n in range(4)]
    ctx = translate.earlier(big)
    expect(f"at most {translate.EARLIER_LINES} balloons: the oldest page that doesn't fit gives its last ones",
           sum(map(len, ctx)) == translate.EARLIER_LINES and len(ctx) == 3 and ctx[0][0]["text"] == "s1.30"
           and ctx[-1][-1]["text"] == "s3.49")
    odd = [page(1, 1), {"blocks": []}, {"blocks": [{"src": "x"}, {"src": "", "text": "y"}, {"src": "s", "text": "e"}]}]
    expect("a page without text is an empty page; a balloon without source or English is left out",
           translate.earlier(odd) == [[{"text": "s1.0", "en": "e1.0"}], [], [{"text": "s", "en": "e"}]])
    short = {"blocks": [{"src": "s", "text": "Short.", "longer": "The line it got first."}]}
    expect("a line the shortening step shortened gives the English the page got first (a resume after it)",
           translate.earlier([short]) == [[{"text": "s", "en": "The line it got first."}]])
    expect("Hy-MT2's background is the English of the last page, at most 12 lines",
           translate.last_english(translate.earlier([page(1, 2), page(2, 15)])) == [f"e2.{i}" for i in range(3, 15)]
           and translate.last_english([]) == [])
    expect("...and none after a page without text, as before (it used to get that page's empty English)",
           translate.last_english(translate.earlier([page(1, 2), {"blocks": []}])) == [])

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        pages = {"p1": ["追ってくるわ！"], "p2": ["あきらめないのね", "しつこい！"],
                 "p3": ["もうすぐ魔力切れになりそうだ", "そうなったら攻撃よ"]}
        for stem, lines in pages.items():
            d = tmp / "crops" / stem
            d.mkdir(parents=True)
            files = [f"{i}.png" for i in range(len(lines))]
            (d / "boxes.json").write_text(json.dumps([{"file": f, "box": [10, 100 * i, 200, 100 * i + 60]}
                                                      for i, f in enumerate(files)]))
            (d / "ocr_routed.json").write_text(json.dumps({f: {"lang": "ja", "text": t} for f, t in zip(files, lines)},
                                                          ensure_ascii=False))
        translate.CROPS, translate.ERASE = tmp / "crops", tmp / "erase"
        group.group_blocks = lambda stem: [{"files": [f"{i}.png"]} for i in range(len(pages[stem]))]
        english = {"追ってくるわ！": "They're after us!", "あきらめないのね": "They won't give up.", "しつこい！": "So stubborn!",
                   "もうすぐ魔力切れになりそうだ": "She'll run out of magic soon.", "そうなったら攻撃よ": "Then we attack."}
        asked = []

        def chat(messages, *a, **k):
            u = json.loads(messages[1]["content"])
            asked.append(u)
            p2 = "あきらめない" in u["balloons"]["1"]["text"]
            if fail_p2 == "all" and p2:
                raise RuntimeError("DeepSeek request failed 4 times: test")
            return {k: english[b["text"]] for k, b in u["balloons"].items()
                    if not (fail_p2 == "part" and p2 and k == "2")}
        translate.ds_chat = chat
        out = tmp / "t.json"
        fail_p2 = False
        translate.main(["--out", str(out), "--backend", "deepseek", *pages])
        expect("page 1 is asked with no earlier pages", asked[0]["earlier_pages"] == [])
        expect("page 3 gets pages 1 and 2, source and English, oldest first",
               asked[2]["earlier_pages"] == [[{"text": "追ってくるわ！", "en": "They're after us!"}],
                                             [{"text": "あきらめないのね", "en": "They won't give up."},
                                              {"text": "しつこい！", "en": "So stubborn!"}]])
        expect("the earlier pages come before the page's own balloons in the request",
               list(asked[2]) == ["series", "earlier_pages", "name_list", "balloons"])
        script = json.loads(out.read_text())
        expect("the context is the script itself: earlier() of the entries gives what page 3 was sent",
               translate.earlier([script["p1"], script["p2"]]) == asked[2]["earlier_pages"])
        for fail_p2, what in (("all", "a page whose translation failed"),
                              ("part", "a page with one balloon left untranslated (the pipeline fails it)")):
            asked.clear()
            translate.main(["--out", str(out), "--backend", "deepseek", *pages])
            script = json.loads(out.read_text())
            expect(f"{what} is no context for the next one: page 3 gets page 1 only",
                   any(b.get("skip", "").startswith("translation failed") for b in script["p2"]["skipped"])
                   and asked[-1]["earlier_pages"] == [[{"text": "追ってくるわ！", "en": "They're after us!"}]])
        fail_p2 = False

        # Hy-MT2 (offline): the last 3 pages' source and English in its background (HY), greedy
        prompts = []
        translate.chat = lambda prompt, *a, **k: prompts.append(prompt) or json.dumps(
            {"1": "It'll run out of magic soon.", "2": "Then we attack."})
        translate.BACKEND["name"] = "hymt"
        ctx = translate.earlier([page(1, 3), {"blocks": [{"src": "あきらめないのね", "text": "She won't give up."}]}])
        e = translate.translate_page("p3", {}, "", ctx)
        expect("Hy-MT2 gets the earlier pages' source and English, oldest first",
               "Earlier in this chapter (original → English):\ns1.0 → e1.0\ns1.1 → e1.1\ns1.2 → e1.2\n"
               "あきらめないのね → She won't give up.\n" in prompts[0] and e["blocks"][1]["text"] == "Then we attack.")
        prompts.clear()
        translate.translate_page("p3", {}, "", translate.earlier([page(n, 30) for n in range(1, 6)]))
        bg = prompts[0].split("[Background Information]\n")[1].split("\n\n")[0]
        expect("...the last 3 pages, at most 40 balloons (the oldest lines go first)",
               bg.count("\n") == 40 and "s4.20 → e4.20" in bg and "s4.19" not in bg and "s3." not in bg
               and "s5.29 → e5.29" in bg)
        prompts.clear()
        translate.translate_page("p3", {}, "", translate.earlier([page(n, 5) for n in range(1, 5)]))
        bg = prompts[0].split("[Background Information]\n")[1].split("\n\n")[0]
        expect("...from short pages, exactly the last 3 (the 3-page limit, not the 40 balloons)",
               bg.count("\n") == 15 and "s2.0 → e2.0" in bg and "s1." not in bg)
        long = [{"blocks": [{"src": "長" * 300 + str(i), "text": f"Line {i}."} for i in range(10)]}]
        prompts.clear()
        translate.translate_page("p3", {}, "", translate.earlier(long))
        bg = prompts[0].split("[Background Information]\n")[1].split("\n\n")[0]
        expect(f"...and at most {translate.HY['chars']} characters of them, the newest kept (a request must fit the "
               "server's context)", len(bg) <= translate.HY["chars"] + 60 and "Line 9." in bg and "Line 0." not in bg)
        refused = []

        def refuse(prompt, *a, **k):
            refused.append(prompt)
            if len(refused) == 1:
                raise RuntimeError("translation request rejected (HTTP 400): the request exceeds the context size")
            return "One block."
        translate.chat = refuse
        e = translate.translate_page("p3", {}, "", ctx)
        expect("a page request the server refuses: its blocks go one at a time without the chapter's history",
               len(refused) == 3 and all("Earlier in this chapter" not in q for q in refused[1:])
               and e["blocks"][0]["text"] == "One block.")
        translate.chat = lambda prompt, *a, **k: prompts.append(prompt) or json.dumps(
            {"1": "It'll run out of magic soon.", "2": "Then we attack."})
        translate.HY["earlier"] = 0
        prompts.clear()
        translate.translate_page("p3", {}, "", ctx)
        expect("...and with HY earlier 0 the previous page's English, as before",
               "Previous page:\nShe won't give up.\n" in prompts[0] and "s1.0" not in prompts[0])
        translate.HY["earlier"] = 3
        sent = []

        class Answer(io.BytesIO):
            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False
        real = translate.urllib.request.urlopen
        translate.urllib.request.urlopen = lambda req, timeout=None: sent.append(json.loads(req.data)) or Answer(
            json.dumps({"choices": [{"message": {"content": "Hi"}}]}).encode())
        translate.chat = real_chat
        try:
            translate.chat("x")
            translate.HY["greedy"] = False
            translate.chat("x")
        finally:
            translate.HY["greedy"], translate.urllib.request.urlopen = True, real
        expect("Hy-MT2 answers greedily (temperature 0, top_k 1); off, the model card's sampling",
               (sent[0]["temperature"], sent[0]["top_k"]) == (0.0, 1) and (sent[1]["temperature"], sent[1]["top_k"])
               == (0.7, 20))
        translate.BACKEND["name"] = "deepseek"
    print("chapter context test:", "FAILED: " + "; ".join(fails) if fails else "all passed")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
