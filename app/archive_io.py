"""Page names in a CBZ are archive keys, not paths on this computer."""
import ntpath
import posixpath
import shutil
import zipfile
from collections import defaultdict
from pathlib import PurePosixPath


def write_page(archive, path, name):
    """Stream like ZipFile.write, without from_file treating 'A:page.png' as a drive."""
    info = zipfile.ZipInfo.from_file(path, "page")
    info.filename = info.orig_filename = name
    info.compress_type = archive.compression
    with open(path, "rb") as src, archive.open(info, "w") as dst:
        shutil.copyfileobj(src, dst)


def output_ext(ext, fmt):
    return {"png": ".png", "jpg": ".jpg"}.get(fmt, ext if ext in (".jpg", ".jpeg", ".png") else ".png")


def output_name(name, ext):
    return str(PurePosixPath(name).with_suffix(ext))


def _aliases(name, fmt):
    """Original for a kept page, converted for a translated one. Older ZipFile.write also
    normalized as an OS path: a Windows archive can still have those names on Linux."""
    source_ext = PurePosixPath(name).suffix.lower()
    for key in (name, output_name(name, output_ext(source_ext, fmt))):
        yield key
        yield ntpath.normpath(ntpath.splitdrive(key)[1]).replace("\\", "/").lstrip("/")
        yield posixpath.normpath(key).lstrip("/")


def _match(names, members, fmt):
    choices = []
    owners = defaultdict(list)
    for i, name in enumerate(names):
        options = {key for key in _aliases(name, fmt) if key in members}
        if not options:
            return None
        choices.append(options)
        for key in options:
            owners[key].append(i)
    # Don't greedily take an exact spelling: another page may require it as its
    # only legacy alias. Remove forced pairs until done or only ambiguity remains.
    todo = [i for i, options in enumerate(choices) if len(options) == 1]
    assigned = [None] * len(names)
    while todo:
        i = todo.pop()
        if not choices[i]:
            return None
        key, = choices[i]
        assigned[i] = key
        for j in owners[key]:
            if j != i:
                choices[j].discard(key)
                if not choices[j]:
                    return None
                if len(choices[j]) == 1:
                    todo.append(j)
    return assigned


def page_members(names, members, fmt="same"):
    """For each input page, its one unambiguous output image name, else None.
    Without a job the viewer doesn't know the format, so consider all three."""
    unknown = [None] * len(names)
    available = set(members)
    if len(names) != len(members) or len(available) != len(members):
        return unknown
    forms = ("same", "png", "jpg") if fmt is None else (fmt,)
    matches = [m for f in forms if (m := _match(names, available, f)) is not None]
    if not matches:
        return unknown
    return [row[0] if len(set(row)) == 1 else None for row in zip(*matches)]
