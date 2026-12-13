"""erase.big_sound: sound effects drawn big and not repeated are kept; dialogue, titles and long text are not.
erase.repeated_sound: a sound drawn as repetition is kept; a line that starts with its speaker's name is speech.
Run from app/: .venv/bin/python -I tests/big_sound_test.py   (CPU only, instant)"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from erase import big_sound, repeated_sound  # noqa: E402

DIALOGUE = 44.0  # px, the page's median dialogue character size
CASES = [
    # text, character size, expected
    ("ゴドンッ", 290.7, True),          # the case that was half erased and lettered "THUD" (290 px vs 44 px)
    ("ドーン!!", 200, True),            # kana with a long-vowel mark and punctuation
    ("위원위원!", 229, True),           # a big Korean sound effect (푸슈우우웅, misread by OCR) over art
    ("砰", 260, True),                  # a big Chinese sound-effect character
    ("にょわぁっ!?", 44.1, False),     # dialogue-sized kana
    ("ゴドンッ", 120, False),           # sound-effect script but under 3x the dialogue size
    ("第3話", 300, False),             # a kanji title: not a sound effect
    ("比赛开始", 300, False),           # Chinese words outside the sound-effect list
    ("ゴゴゴゴゴゴゴゴゴ", 300, False),  # 9 letters: too long for this rule (repeated_sound handles it)
    ("THUD", 300, False),              # latin letters
    ("", 300, False),
]
fails = [c for c in CASES if big_sound(c[0], c[1], DIALOGUE, 1707) != c[2]]
# no dialogue on the page: 6% of the page height decides (1707 px page: 102 px)
fails += [c for c in [("ドン", 150, True), ("ドン", 80, False)] if big_sound(c[0], c[1], None, 1707) != c[2]]
REPEATED = [
    # text, expected
    ("ドドドド", True),                # a sound drawn as repetition
    ("啪啦啪啦啪啦", True),             # a unit of two characters, three times
    ("啊啊啊啊……", True),              # a cry on its own, over art: kept, as before
    ("明：啊啊啊啊……", False),          # the same cry as a speaker's line in a subtitle strip: speech
    ("Ken: aaaaah", False),         # an ASCII colon counts too
    ("明：你好吗？", False),          # a speaker's line that repeats nothing
    ("啊啊啊啊啊啊啊啊啊：啊啊啊", True),  # nine characters before the colon: not a speaker's name
    ("1000000", False),                # digits are not a sound
]
fails += [c for c in REPEATED if repeated_sound(c[0]) != c[1]]
for c in fails:
    print("FAIL", c)
print("all passed" if not fails else f"{len(fails)} FAILED")
sys.exit(1 if fails else 0)
