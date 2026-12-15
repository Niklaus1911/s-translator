"""The desktop app's chapters and pages, without widgets: the chapters, their settings and their pages as the job
folder has them come from chapters.py (shared with the web app, no Qt); here are the pages as images (QImage)."""
import zipfile
from pathlib import Path

from chapters import (BADGE, DEFAULT_OPTS, DONE, EXISTS, FAILED, KEEP_LOG, PHASE_TEXT, QUEUED, REFUSED,  # noqa: F401
                      ROOT, RUNNING, STAGE_TEXT, STAGES, STATE_TEXT, STEPS, STOPPED, STOPPING, WORKING, ZIP_ERRORS,
                      Chapter, Page, carry, chips, deepseek_key, fix_names, glossary_problem, input_pages, out_problem,
                      job_busy, job_pages, learned_names, one_pass, provider, set_provider, stamp, tilde, time_left)
from gui_qt import Qt, QtCore, QtGui

THUMB_W, THUMB_H = 120, 170  # the Pages panel's thumbnails


def load_image(src, box=None):
    """A page version as a QImage (scaled to fit box, a QSize, when given; any thread); a null image when it can't
    be read (yet)."""
    path, member, _ = src
    if member is None:
        r = QtGui.QImageReader(path)
        r.setAutoTransform(True)
        if box is not None and r.size().isValid():
            r.setScaledSize(r.size().scaled(box, Qt.AspectRatioMode.KeepAspectRatio))
        return r.read()
    try:
        with zipfile.ZipFile(path) as z:
            img = QtGui.QImage.fromData(z.read(member))
    except ZIP_ERRORS:  # (also an encrypted entry, an unsupported compression, a damaged stream)
        return QtGui.QImage()
    if box is not None and not img.isNull():
        img = img.scaled(box, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
    return img


def thumbnail(src):
    """A page version scaled into a THUMB_W x THUMB_H canvas, centred (every thumbnail the same size, so the labels
    under them line up); a null image when it can't be read (yet). Any thread."""
    img = load_image(src, QtCore.QSize(THUMB_W, THUMB_H))
    if img.isNull():
        return img
    out = QtGui.QImage(THUMB_W, THUMB_H, QtGui.QImage.Format.Format_ARGB32_Premultiplied)
    out.fill(Qt.GlobalColor.transparent)
    p = QtGui.QPainter(out)
    p.drawImage((THUMB_W - img.width()) // 2, (THUMB_H - img.height()) // 2, img)
    p.end()
    return out


def first_page(paths):
    """A chapter's first page as the pipeline orders them, small (a chapter row's cover; any thread); a null image
    when there is none or it can't be read."""
    pages = input_pages(paths, Path("/nonexistent.en.cbz"))
    return load_image(pages[0].versions["original"], QtCore.QSize(92, 128)) if pages else QtGui.QImage()


def side_by_side(imgs):
    """One image, or two next to each other at the same height with a gap (the original and another version)."""
    if len(imgs) == 1:
        return imgs[0]
    h = max(i.height() for i in imgs)
    imgs = [i if i.height() == h else i.scaledToHeight(h, Qt.TransformationMode.SmoothTransformation) for i in imgs]
    gap = max(8, h // 100)
    out = QtGui.QImage(sum(i.width() for i in imgs) + gap, h, QtGui.QImage.Format.Format_ARGB32_Premultiplied)
    out.fill(Qt.GlobalColor.transparent)
    p = QtGui.QPainter(out)
    p.drawImage(0, 0, imgs[0])
    p.drawImage(imgs[0].width() + gap, 0, imgs[1])
    p.end()
    return out
