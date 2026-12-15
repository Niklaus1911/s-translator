"""Malformed DeepSeek JSON types must retry or keep the old text. No network, GPU or .env reads."""
import io
import json
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import translate  # noqa: E402

failures = []


def check(name, test):
    try:
        test()
    except Exception as e:
        failures.append(name)
        print(f"FAIL: {name}: {type(e).__name__}: {e}")
    else:
        print(f"ok: {name}")


def response(content):
    return io.BytesIO(json.dumps({"choices": [{"message": {"content": json.dumps(content)}}]}).encode())


with patch.object(translate, "load_env", lambda: None), patch.object(translate, "env_lines", lambda strict=False: []), \
        patch.dict(translate.os.environ, {"DEEPSEEK_API_KEY": "synthetic-unused-value"}), \
        patch.object(translate.time, "sleep", lambda _: None):
    def retry_types():
        for bad in (None, [], 7, "not an object", True):
            with patch.object(translate.urllib.request, "urlopen", side_effect=[response(bad), response({"1": "Hello"})]) as request:
                out, names = translate.ds_translate("p", [{"src": "こんにちは"}], {"1": 0}, {}, "", [])
                assert out == {"1": "Hello"} and names == {} and request.call_count == 2
    check("page translation retries non-object JSON replies and recovers", retry_types)

    def exhausted():
        with patch.object(translate.urllib.request, "urlopen", side_effect=lambda *a, **k: response([])):
            try:
                translate.ds_chat([], tries=2)
            except RuntimeError:
                return
            raise AssertionError("non-object JSON escaped the request boundary")
    check("exhausted malformed replies raise the normal request error", exhausted)

    def envelope():
        with patch.object(translate.urllib.request, "urlopen", side_effect=[io.BytesIO(b"null"), response({})]) as request:
            assert translate.ds_chat([]) == {} and request.call_count == 2
    check("malformed response envelopes retry instead of crashing", envelope)

    def raw(text):  # a reply whose content is this text as the model wrote it
        return io.BytesIO(json.dumps({"choices": [{"message": {"content": text}}]}).encode())

    def closed_early():
        # the slips JSON mode let through in the chapter-context bench (FINDINGS, "Context from earlier pages")
        for text in ('{"1": "Hi, Carrot.", "2": "Splash"}, "names": {"キャロット": "Carrot"}}',
                     '{"1": "Hi, Carrot.", "2": "Splash"], "names": {"キャロット": "Carrot"}}',
                     '{"1": "Hi, Carrot.", "2": "Splash"}  names: {"キャロット": "Carrot"}',
                     '{"1": "Hi, Carrot.", "2": "Splash"}\n{"names": {"キャロット": "Carrot"}}'):
            with patch.object(translate.urllib.request, "urlopen", side_effect=[raw(text)]) as request:
                out, names = translate.ds_translate("p", [{"src": "キャロット、やあ"}, {"src": "パシャッ"}],
                                                    {"1": 0, "2": 1}, {}, "", [])
                assert out == {"1": "Hi, Carrot.", "2": "Splash"} and request.call_count == 1, (text, out)
                assert names == {"キャロット": "Carrot"}, (text, names)
    check("a reply whose balloons close before \"names\" is read as it is, names too, without asking again",
          closed_early)

    def closed_too_early():
        # read, but it lacks balloon 2: ds_translate asks again (a second ds_chat, not a retry inside the first)
        calls, real = [], translate.ds_chat

        def counted(*a, **k):
            calls.append(1)
            return real(*a, **k)
        with patch.object(translate, "ds_chat", counted), patch.object(
                translate.urllib.request, "urlopen",
                side_effect=[raw('{"1": "Hi."}, "names": {}}'), response({"1": "Hi.", "2": "Splash", "names": {}})]):
            out, _ = translate.ds_translate("p", [{"src": "やあ"}, {"src": "パシャッ"}], {"1": 0, "2": 1}, {}, "", [])
            assert out == {"1": "Hi.", "2": "Splash"} and len(calls) == 2, (out, calls)
    check("a reply read after the slip but missing a balloon is asked again by the page", closed_too_early)

    def not_that_slip():
        for text in ('{"1": "Tap!"", "names": {}}',  # a doubled quote
                     '{"1": "Hi, Carrot."}, "names": {"キャロット": "Carrot"',  # the names cut off
                     '{"1": "Wrong"}{"1": "Right", "names": {}}',  # a second answer
                     '{"1": "Wrong"}, "names": {} and more',  # something after the names
                     '{"1": "Wrong", "names": {}}, "names": {}}'):  # names twice
            with patch.object(translate.urllib.request, "urlopen",
                              side_effect=[raw(text), response({"1": "Right"})]) as request:
                assert translate.ds_chat([]) == {"1": "Right"} and request.call_count == 2, text
    check("any other reply that doesn't parse is retried, not read in part", not_that_slip)

    def malformed_unicode():
        with patch.object(translate.urllib.request, "urlopen", side_effect=[
                raw(r'{"1":"Hi\ud800"}'), raw(r'{"1":"Hi \ud83d\ude00!"}')]) as request:
            out, names = translate.ds_translate("p", [{"src": "こんにちは"}], {"1": 0}, {}, "", [])
            assert out == {"1": "Hi 😀!"} and names == {} and request.call_count == 2, out
    check("DeepSeek ignores lone surrogates in balloon replies, not valid pairs", malformed_unicode)

    def endpoint():
        seen = []

        def capture(req, timeout=None):
            seen.append((req.full_url, req.get_header("User-agent")))
            return response({"1": "Hi"})
        for url, want in ((None, "https://api.deepseek.com/chat/completions"),
                          ("https://host.example/v1/", "https://host.example/v1/chat/completions"),
                          (" https://host.example/v1/chat/completions", "https://host.example/v1/chat/completions")):
            translate.IN_USE.clear()
            with patch.dict(translate.os.environ, {"DEEPSEEK_URL": url or ""}), \
                    patch.object(translate.urllib.request, "urlopen", side_effect=capture):
                translate.ds_chat([])
            assert seen[-1] == (want, "s-translator"), seen[-1]
        for bad in ("http://host.example/v1", "http://127.0.0.1:8080/v1", "ftp://host.example", "https://",
                    "api.deepseek.com", "https://user:pw@host.example/v1", "https://host.example/v1?x=1",
                    "https://[::1/v1", "https://host.example/v1\nX=1"):
            translate.IN_USE.clear()
            with patch.dict(translate.os.environ, {"DEEPSEEK_URL": bad}), \
                    patch.object(translate.urllib.request, "urlopen") as never:
                try:
                    translate.ds_chat([])
                    raise AssertionError(f"{bad} was used")
                except RuntimeError:
                    pass
                assert never.call_count == 0, bad
        translate.IN_USE.clear()
    check("the API address: DEEPSEEK_URL or DeepSeek's own, https only (the key goes with it), with a User-Agent",
          endpoint)

with tempfile.TemporaryDirectory(dir=ROOT / "out") as directory:
    crops = Path(directory)
    (crops / "p").mkdir()
    (crops / "p/boxes.json").write_text(json.dumps([{"file": "a.png", "box": [0, 0, 100, 100]}]))
    old = "This is a long line that needs shortening."
    layout = [{"tight": True, "box": [0, 0, 100, 100], "size": 8, "page_size": 16}]

    def shorten(value):
        entry = {"translator": "deepseek-flash", "blocks": [{"files": ["a.png"], "src": "source", "text": old}]}
        with patch.object(translate, "CROPS", crops), patch.object(translate, "ds_chat", lambda *a, **k: {"text": value}):
            count = translate.shorten_page("p", entry, layout)
        return count, entry["blocks"][0]["text"]

    def invalid_shorter():
        for bad in (None, 7, False, [], {}, "", "   "):
            assert shorten(bad) == (0, old)
    check("non-string and empty shortened text leaves the original intact", invalid_shorter)

    def valid_shorter():
        assert shorten("  A short line.  ") == (1, "A short line.")
    check("valid shorter English is still accepted", valid_shorter)

if failures:
    raise AssertionError(f"{len(failures)} checks failed")
print("all passed")
