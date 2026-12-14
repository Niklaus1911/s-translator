#!/usr/bin/env bash
# setup.sh: set s-translator up on this machine, the same way on any Linux distro. Run it again after moving to
# another distro, or after a change to app/pyproject.toml: it only does what is missing, then checks everything.
#
# It installs into the checkout and the home folder only, never into the system:
#   - uv: a pinned release in app/.tools (downloaded once, checksum verified);
#   - Python 3.12 from uv (~/.local/share/uv/python), never the distro's;
#   - app/.venv exactly as app/uv.lock has it: PyTorch for ROCm 7.2 (whose ROCm libraries the GPU servers use
#     too, see app/rocm_env.py) and PyQt6 with its own Qt (the desktop app);
#   - the models in app/models, exactly as app/models.json lists them (app/fetch_models.py: pinned revisions,
#     every file checked by its SHA-256; a cut-off download resumes);
#   - the OCR package manga-ocr-cpt from app/models (and -charspot-small, -nar-small when the benchmarks' models are there);
#   - the GPU servers, llama-server and sd-server (HIP builds made by app/build_servers.sh, downloaded from the
#     project's GitHub release, checksum verified) in app/.tools/servers. A tarball of that build already in
#     app/out/servers (where build_servers.sh leaves it) is installed instead of downloading it.
#
# What it needs from the distro: Linux on x86-64 with the amdgpu kernel driver (/dev/kfd); glibc 2.35 or newer;
# curl or wget, tar, xz and sha256sum; git (for one model's code). Not set up here: the DeepSeek key (.env).
#
#   ./setup.sh                        set up or repair, then check; the models for both modes and offline (~20 GB)
#   ./setup.sh --models=base,quality  only these model groups (app/fetch_models.py --list; none: no models)
#   ./setup.sh --check                only check
# UV_PROJECT_ENVIRONMENT=DIR sets up another venv than app/.venv (to test this script); SERVERS_TARBALL=FILE installs
# the GPU servers from that file instead of the release, SERVERS_URL=URL from another place (both must still match
# SERVERS_SHA256).
set -euo pipefail

here=$(dirname "$(readlink -f "$0")")
APP=$here/app
VENV=${UV_PROJECT_ENVIRONMENT:-$APP/.venv}
UV_VERSION=0.13.7
UV_SHA256=287491da03f2a785c70fa75b13e1f849918c2f2b5415fe84876b8214eeb792f9  # uv-x86_64-unknown-linux-musl.tar.gz
# folder in app/ : the package it installs (the first is needed, the other two only by the OCR benchmark)
OCR_PACKAGES=(models/_src_manga-ocr-CPT:manga-ocr-cpt models/muscgab__manga-ocr-charspot-small:manga-ocr-charspot-small
              models/muscgab__manga-ocr-nar-small:manga-ocr-nar-small)
# the GPU servers: app/build_servers.sh's tarball (its VERSION), published as the GitHub release servers-N
SERVERS_VERSION=1
SERVERS_SHA256=f2c9e8072c73c144f7ccd28648e895221108613fd5494aa907e5391b014543c6
SERVERS_URL=${SERVERS_URL:-https://github.com/Niklaus1911/s-translator/releases/download/servers-$SERVERS_VERSION/s-translator-servers-$SERVERS_VERSION.tar.xz}
SERVERS_TARBALL=${SERVERS_TARBALL:-$APP/out/servers/s-translator-servers-$SERVERS_VERSION.tar.xz}
SERVERS=$APP/.tools/servers
LLAMA=$SERVERS/llama-server/llama-server
SD=$SERVERS/sd-server/sd-server
export UV_PYTHON_PREFERENCE=only-managed  # uv's own Python builds, never the distro's
export GPU_MAX_HW_QUEUES=2                # as pipeline.py: the GPU check must not take the card's queues

check_only=0
models=base,quality,offline,fonts
for arg in "$@"; do
  case "$arg" in
    --check) check_only=1 ;;
    --models=*) models=${arg#--models=} ;;
    *) echo "usage: $0 [--check] [--models=GROUP,...|none]" >&2; exit 2 ;;
  esac
done

problems=0
ok() { printf '  ok       %s\n' "$*"; }
bad() { printf '  MISSING  %s\n' "$*"; problems=$((problems + 1)); }

fetch() {  # URL FILE
  if command -v curl >/dev/null; then curl -fsSL -o "$2" "$1"; else wget -qO "$2" "$1"; fi
}
fetch_big() {  # URL FILE, with a progress bar
  if command -v curl >/dev/null; then curl -fL --progress-bar -o "$2" "$1"; else wget -q --show-progress -O "$2" "$1"; fi
}
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

# uv: app/.tools/uv (pinned), downloaded when missing; UV=/path/to/uv uses another
UV=${UV:-}
if [ -z "$UV" ] && [ -x "$APP/.tools/uv" ]; then UV=$APP/.tools/uv; fi
if [ -z "$UV" ] && [ $check_only = 0 ]; then
  echo "downloading uv $UV_VERSION into app/.tools"
  fetch "https://github.com/astral-sh/uv/releases/download/$UV_VERSION/uv-x86_64-unknown-linux-musl.tar.gz" "$tmp/uv.tgz"
  echo "$UV_SHA256  $tmp/uv.tgz" | sha256sum -c --quiet -
  tar -xzf "$tmp/uv.tgz" -C "$tmp"
  mkdir -p "$APP/.tools"
  mv "$tmp/uv-x86_64-unknown-linux-musl/uv" "$APP/.tools/uv"
  UV=$APP/.tools/uv
fi

if [ $check_only = 0 ]; then
  echo "Python 3.12 (uv)"
  "$UV" python install 3.12
  echo "app/.venv from app/uv.lock (the first time this downloads PyTorch, several GB)"
  # --inexact keeps the OCR packages installed below from app/models
  (cd "$APP" && "$UV" sync --frozen --inexact --python 3.12)
  if [ "$models" != none ]; then
    "$VENV/bin/python" -I "$APP/fetch_models.py" ${models//,/ }
  fi
  echo "OCR packages from app/models"
  for p in "${OCR_PACKAGES[@]}"; do
    d=${p%%:*}
    if [ -d "$APP/$d" ]; then
      (cd "$APP" && "$UV" pip install --python "$VENV" --no-deps --quiet -e "$d")
    fi
  done
  if [ "$(cat "$SERVERS/SHA256" 2>/dev/null)" = "$SERVERS_SHA256" ]; then
    :  # this build is installed
  else
    echo "GPU servers, build $SERVERS_VERSION, into app/.tools/servers"
    if [ -f "$SERVERS_TARBALL" ]; then
      cp "$SERVERS_TARBALL" "$tmp/servers.tar.xz"
    else
      fetch_big "$SERVERS_URL" "$tmp/servers.tar.xz"
    fi
    echo "$SERVERS_SHA256  $tmp/servers.tar.xz" | sha256sum -c --quiet -
    tar -xJf "$tmp/servers.tar.xz" -C "$tmp"
    rm -rf "$SERVERS"
    mv "$tmp/s-translator-servers-$SERVERS_VERSION" "$SERVERS"
    echo "$SERVERS_SHA256" > "$SERVERS/SHA256"  # last: an install cut short is redone
  fi
fi

echo "checks:"
if [ -n "$UV" ]; then ok "uv: $("$UV" --version)"; else bad "uv (run ./setup.sh without --check)"; fi
if [ -r /dev/kfd ] && [ -w /dev/kfd ]; then
  ok "/dev/kfd: the amdgpu kernel driver"
else
  bad "/dev/kfd: no amdgpu kernel driver, or no access to it (the render group)"
fi
PY=$VENV/bin/python
if [ -x "$PY" ] && v=$("$PY" -I -c 'import sys; print(sys.version.split()[0])' 2>/dev/null); then
  ok "venv: Python $v ($VENV)"
  if g=$("$PY" -I -c 'import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.cuda.get_device_name(0))' 2>/dev/null); then
    ok "PyTorch on the GPU: $g"
  else
    bad "PyTorch doesn't see the GPU"
  fi
  if "$PY" -I -c 'import PyQt6.QtWidgets' 2>/dev/null; then ok "PyQt6 (the desktop app)"; else bad "PyQt6 in the venv"; fi
  # (Pillow's wheel loads FriBiDi from the system: without it, only the scripts that need no shaping can be lettered)
  if "$PY" -I -c 'from PIL import features; assert features.check("raqm")' 2>/dev/null; then
    ok "FriBiDi (lettering Arabic, Hebrew, the Indian scripts and Tibetan)"
  else
    echo "  note     no FriBiDi (libfribidi.so.0, the fribidi package): Arabic, Persian, Urdu, Uyghur, Hebrew, the Indian scripts and Tibetan can't be lettered; English and the others can"
  fi
  for p in "${OCR_PACKAGES[@]}"; do
    d=${p%%:*} n=${p#*:}
    if [ -d "$APP/$d" ] && "$PY" -I -c "import importlib.metadata as m; m.version('$n')" 2>/dev/null; then
      ok "OCR package $n"
    elif [ "$n" = manga-ocr-cpt ] || [ -d "$APP/$d" ]; then
      bad "OCR package $n (from app/$d)"
    fi
  done
  "$PY" -I "$APP/fetch_models.py" --check || problems=$((problems + 1))
  for bin in "$LLAMA" "$SD"; do
    name=$(basename "$bin")
    if [ ! -x "$bin" ]; then
      bad "$name (${bin#"$here/"}: run ./setup.sh; it installs the GPU servers' release)"
      continue
    fi
    missing=$(eval "$("$PY" -I "$APP/rocm_env.py" "$bin")"; ldd "$bin" 2>&1 | grep -E 'not found' || true)
    if [ -z "$missing" ]; then
      ok "$name: build $(cat "$SERVERS/VERSION" 2>/dev/null), all its libraries (ROCm from PyTorch)"
    else
      bad "$name can't load: $(echo "$missing" | awk '{print $1, $2, $3, $4, $5}' | paste -sd';')"
    fi
  done
else
  bad "venv: no working Python in $VENV (run ./setup.sh without --check)"
fi
if [ -s "$here/.env" ]; then ok "DeepSeek key file (.env)"; else bad ".env with DEEPSEEK_API_KEY (else only the offline Hy-MT2 translates)"; fi
if [ -f "${XDG_DATA_HOME:-$HOME/.local/share}/applications/s-translator.desktop" ]; then
  ok "menu entry"
else
  echo "  note     no menu entry yet: ./s-translator-gui --install-menu"
fi

if [ $problems = 0 ]; then echo "all set"; else echo "$problems problem(s)"; exit 1; fi
