"""Finishing a batch must not delete files that are still being uploaded. No GPU."""
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import web  # noqa: E402


with tempfile.TemporaryDirectory(dir=ROOT / "out") as directory:
    lib = web.Library.__new__(web.Library)
    lib.uploads = Path(directory) / "uploads"
    lib.uploads.mkdir()
    lib.batches, lib.chapters = {}, []
    lib.chapter_opts = lambda: ({}, None)

    def added(inputs, upload, shown_from):
        for path in inputs:
            p = Path(path)
            lib.chapters.append(web.WebChapter(p.name, [p], p.stem, p.parent, {}, upload=upload))
        return len(inputs), []

    lib.add_inputs = added
    outside = Path(directory) / "unrelated.txt"
    outside.write_bytes(b"keep me")
    for name in ("chapter.cbz", "page.png"):
        bid = lib.new_batch()
        path = lib.upload_path(bid, name, 10)
        part = path.with_name(path.name + ".part")
        part.write_bytes(b"still uploading")
        try:
            lib.add_batch(bid, "Chapter")
        except web.Refused as e:
            assert e.code == 409
        else:
            raise AssertionError(f"finishing {name} succeeded while its upload was still in progress")
        assert bid in lib.batches and part.read_bytes() == b"still uploading"
        part.replace(path)
        assert lib.add_batch(bid, "Chapter") == (1, [])
        assert bid not in lib.batches
        ch = lib.chapters[-1]
        assert Path(ch.paths[0]).exists()
        print(f"ok: pending {name} is refused without data loss; finishing succeeds after upload")
    bid = lib.new_batch()
    assert lib.add_batch(bid, "Empty") == (0, []) and bid not in lib.batches
    print("ok: empty batches still finish and clean up")
    bid = lib.new_batch()
    path = lib.upload_path(bid, "cancel.png", 10)
    lib.drop_batch(bid)
    assert not path.parent.parent.exists() and bid not in lib.batches
    assert outside.read_bytes() == b"keep me"
    try:
        lib.add_batch(bid, "Gone")
    except web.Refused as e:
        assert e.code == 404
    else:
        raise AssertionError("cancelled batch could be finished")
    print("ok: cancellation removes pending files, not unrelated files; cancelled batches stay gone")
print("all passed")
