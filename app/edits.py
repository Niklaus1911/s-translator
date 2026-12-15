"""The owner's own fixes to a chapter's translation (made in the desktop app's page viewer), kept in
<job>/edits.json so that lettering again, resuming and translating again (other translation settings) keep them.

    {stem: {key: {"text": "the owner's English", "src": "the source text it was written for"}}}

key: the script block's crop files joined by "+" (they stay the same while the page isn't read again). A fix applies
to the block with the same key and the same source text; when a new reading changes the source, the fix is stale:
kept in the file, not applied. The script itself (translation.json, translation_final.json) stays the machine's
translation, so a fix can be taken back. Standard library only: used by pipeline.py, reletter.py and gui.py."""
import json
import os
from pathlib import Path

import runtime_os

FILE = "edits.json"


def key(block):
    return "+".join(block["files"])


def load(job):
    """{stem: {key: fix}} of a job folder ({} when it has none)."""
    try:
        data = json.loads((Path(job) / FILE).read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def save(job, data):
    """Written whole or not at all; the file goes when there are no fixes left."""
    f = Path(job) / FILE
    data = {s: e for s, e in data.items() if e}
    if not data:
        f.unlink(missing_ok=True)
        return
    tmp = f.with_name(FILE + ".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write(json.dumps(data, ensure_ascii=False, indent=1))
        fh.flush()
        os.fsync(fh.fileno())
    runtime_os.replace(tmp, f)


def machine_script(job):
    """The job's translation (translation_final.json once shortened, else translation.json), or {}."""
    for f in ("translation_final.json", "translation.json"):
        try:
            return json.loads((Path(job) / f).read_text(encoding="utf-8-sig"))
        except (OSError, ValueError):
            continue
    return {}


def count(job):
    """How many of a job's fixes apply (a stale one, whose source text changed, doesn't count)."""
    fixes = load(job)
    if not fixes:
        return 0
    script = machine_script(job)
    return sum(len(fixed_keys(script.get(s), f)) for s, f in fixes.items())


def applies(block, fix):
    return fix is not None and fix.get("src") == block.get("src")


def apply(entry, page_fixes):
    """A page's script entry with the fixes that still match: a copy, marked "edited"; the entry itself (unchanged,
    the same object) when no fix applies, so a job without fixes letters exactly as before."""
    if not page_fixes or not entry or not any(applies(b, page_fixes.get(key(b))) for b in entry.get("blocks", [])):
        return entry
    out = dict(entry)
    out["blocks"] = [{**b, "text": page_fixes[key(b)]["text"], "edited": True}
                     if applies(b, page_fixes.get(key(b))) else b for b in entry["blocks"]]
    return out


def fixed_keys(entry, page_fixes):
    """The keys of the blocks a fix applies to (shortening leaves them alone: the owner chose those words)."""
    return {key(b) for b in (entry or {}).get("blocks", []) if applies(b, (page_fixes or {}).get(key(b)))}
