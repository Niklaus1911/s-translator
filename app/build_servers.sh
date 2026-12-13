#!/usr/bin/env bash
# build_servers.sh: build the two GPU servers s-translator runs, llama-server (llama.cpp: PaddleOCR-VL, Hy-MT2) and
# sd-server (stable-diffusion.cpp: FLUX.2-klein), with HIP, and pack them as the tarball that setup.sh installs.
#
# The build runs in AMD's ROCm 7.2.4 build container (Ubuntu 22.04), so nothing comes from this machine's distro and
# the binaries run on any distro with glibc 2.35 or newer. They run on PyTorch's ROCm 7.2 from the venv
# (rocm_env.py); ROCm 7.2.4 is what the first HIP builds used (app/FINDINGS.md, "All on ROCm"). Portable: CPU code
# for x86-64-v3 (AVX2), not -march=native; no OpenSSL; RUNPATH $ORIGIN.
#
#   app/build_servers.sh                        sources, build, pack: app/out/servers/s-translator-servers-N.tar.xz
#   app/build_servers.sh --clean                the same from an empty build folder (do this for a new VERSION)
#   app/build_servers.sh --pack-only            pack what is built again (e.g. after a change to the packing)
#   GPU_TARGETS=gfx1030 app/build_servers.sh    only some GPUs (much quicker; a test, or your own card)
#   ENGINE=docker app/build_servers.sh          docker instead of podman
#
# Needs podman (or docker), git, xz and ~30 GB of disk (the image is ~7 GB to download). Every GPU target adds
# build time: all of them take about an hour on 8 cores. Then put VERSION and the tarball's SHA-256 in setup.sh
# (SERVERS_VERSION, SERVERS_SHA256), publish the tarball as the GitHub release servers-VERSION (setup.sh's
# SERVERS_URL) and run ./setup.sh to install it (it takes the tarball from app/out/servers when it is there).
set -euo pipefail

VERSION=1  # setup.sh's SERVERS_VERSION; raise it with any change below
LLAMA_REPO=https://github.com/ggml-org/llama.cpp
LLAMA_REV=d81235049384534c167caea52b85a694f6103d14  # b11429
SD_REPO=https://github.com/leejet/stable-diffusion.cpp
SD_REV=f5df5f8b84f139f1e80496902da90798a0d92896     # master-1052
SD_SUBMODULES=(ggml thirdparty/libwebp thirdparty/libwebm)  # not the web UI, not cutlass (CUDA)
IMAGE=docker.io/rocm/dev-ubuntu-22.04@sha256:e3909c89d9434e2816568f727e89bf6a00d6d9d746defc6b9957dbeb16d1ac31  # 7.2.4-complete
# the consumer GPUs PyTorch's ROCm 7.2 has rocBLAS kernels for: RDNA2 (RX 6800/6900), RDNA3, RDNA3.5 APUs, RDNA4
GPU_TARGETS=${GPU_TARGETS:-gfx1030;gfx1100;gfx1101;gfx1102;gfx1150;gfx1151;gfx1200;gfx1201}
JOBS=${JOBS:-$(nproc)}

here=$(dirname "$(readlink -f "$0")")
OUT=$here/out/servers
clean=0 pack_only=0
for arg in "$@"; do
  case "$arg" in
    --clean) clean=1 ;;
    --pack-only) pack_only=1 ;;
    *) echo "usage: $0 [--clean|--pack-only]" >&2; exit 2 ;;
  esac
done
mkdir -p "$OUT/src"
if [ $pack_only = 0 ]; then
ENGINE=${ENGINE:-$(command -v podman >/dev/null && echo podman || echo docker)}
command -v "$ENGINE" >/dev/null || { echo "build_servers.sh needs podman or docker" >&2; exit 1; }
if [ $clean = 1 ]; then rm -rf "$OUT/build"; fi

checkout() {  # REPO REV DIR: a shallow checkout of one commit
  local repo=$1 rev=$2 dir=$3
  if [ "$(git -C "$dir" rev-parse HEAD 2>/dev/null)" = "$rev" ]; then return; fi
  rm -rf "$dir"
  git init -q "$dir"
  git -C "$dir" remote add origin "$repo"
  git -C "$dir" fetch -q --depth 1 origin "$rev"
  git -C "$dir" -c advice.detachedHead=false checkout -q FETCH_HEAD
}
echo "sources: llama.cpp ${LLAMA_REV:0:7}, stable-diffusion.cpp ${SD_REV:0:7}"
checkout "$LLAMA_REPO" "$LLAMA_REV" "$OUT/src/llama.cpp"
checkout "$SD_REPO" "$SD_REV" "$OUT/src/stable-diffusion.cpp"
git -C "$OUT/src/stable-diffusion.cpp" submodule update -q --init --depth 1 -- "${SD_SUBMODULES[@]}"

# the build, inside the container (/work is $OUT); CMake and Ninja from PyPI, pinned by hash (the image has neither)
cat > "$OUT/build-tools.txt" <<'EOF'
cmake==3.31.6 --hash=sha256:2297e9591307d9c61e557efe737bcf4d7c13a30f1f860732f684a204fee24dca --hash=sha256:1c8b05df0602365da91ee6a3336fe57525b137706c4ab5675498f662ae1dbcec
ninja==1.11.1.4 --hash=sha256:096487995473320de7f65d622c3f1d16c3ad174797602218ca8c967f51ec38a0
EOF
cat > "$OUT/build-inside.sh" <<'EOF'
set -euo pipefail
cd /work
if [ ! -x .pytools/bin/cmake ] || [ ! -x .pytools/bin/ninja ]; then
  rm -rf .pytools
  pip3 install -q --disable-pip-version-check --no-cache-dir --only-binary :all: --require-hashes --target .pytools \
    -r build-tools.txt
fi
export PATH=/work/.pytools/bin:$PATH PYTHONPATH=/work/.pytools
export HIPCXX=/opt/rocm/lib/llvm/bin/clang HIP_PATH=/opt/rocm
common=(-G Ninja -DCMAKE_BUILD_TYPE=Release -DGPU_TARGETS="$GPU_TARGETS" -DCMAKE_HIP_FLAGS=--rocm-path=/opt/rocm
        -DGGML_NATIVE=OFF -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON -DCMAKE_INSTALL_RPATH='$ORIGIN')
echo "llama-server ($GPU_TARGETS)"
cmake -S src/llama.cpp -B build/llama "${common[@]}" -DGGML_HIP=ON -DLLAMA_OPENSSL=OFF -DLLAMA_USE_PREBUILT_UI=OFF \
  -DLLAMA_BUILD_TESTS=OFF > build-llama.log
cmake --build build/llama --target llama-server -j "$JOBS" >> build-llama.log
echo "sd-server ($GPU_TARGETS)"
cmake -S src/stable-diffusion.cpp -B build/sd "${common[@]}" -DSD_HIPBLAS=ON -DSD_SERVER_BUILD_FRONTEND=OFF > build-sd.log
cmake --build build/sd --target sd-server -j "$JOBS" >> build-sd.log
/opt/rocm/lib/llvm/bin/clang --version | head -1 > build/compiler.txt
cmake --version | head -1 >> build/compiler.txt
if [ -n "${OWNER:-}" ]; then chown -R "$OWNER" build build-*.log .pytools; fi
EOF
owner=()
if [ "$(basename "$ENGINE")" = docker ]; then owner=(-e OWNER="$(id -u):$(id -g)"); fi  # podman runs rootless as you
echo "building in $IMAGE (logs: app/out/servers/build-*.log)"
t0=$(date +%s)
"$ENGINE" run --rm --security-opt label=disable -v "$OUT:/work" -e GPU_TARGETS="$GPU_TARGETS" -e JOBS="$JOBS" \
  "${owner[@]}" "$IMAGE" bash /work/build-inside.sh
echo "built in $(( ($(date +%s) - t0) / 60 )) min"
fi

# pack: llama-server with its libraries, sd-server, the licences and what was built how
name=s-translator-servers-$VERSION
stage=$OUT/stage/$name
rm -rf "$OUT/stage"
mkdir -p "$stage/llama-server" "$stage/sd-server"
cp -a "$OUT/build/llama/bin/llama-server" "$OUT"/build/llama/bin/lib*.so* "$stage/llama-server/"
cp -a "$OUT/build/sd/bin/sd-server" "$stage/sd-server/"
licences() {  # SOURCE DEST PATH...: the licence files under these paths of a source tree, at their paths in DEST/licenses
  local src=$1 dest=$2/licenses
  shift 2
  (cd "$src" && find "$@" -type f \( -iname 'LICENSE*' -o -iname 'COPYING*' -o -iname 'PATENTS*' \)) | sort |
    while read -r f; do mkdir -p "$dest/$(dirname "$f")"; cp "$src/$f" "$dest/$f"; done
}
# what is compiled in: llama.cpp with ggml and its vendored code; stable-diffusion.cpp with its ggml and third-party code
licences "$OUT/src/llama.cpp" "$stage/llama-server" LICENSE licenses vendor
licences "$OUT/src/stable-diffusion.cpp" "$stage/sd-server" LICENSE ggml/LICENSE thirdparty
# header-only MIT code in stable-diffusion.cpp/thirdparty whose licence text lives in the header: the same projects'
# licence files from llama.cpp (stb, miniz and zip are public domain / Unlicense)
cp "$OUT/src/llama.cpp/licenses/LICENSE-jsonhpp" "$stage/sd-server/licenses/thirdparty/json.hpp.LICENSE"
cp "$OUT/src/llama.cpp/vendor/cpp-httplib/LICENSE" "$stage/sd-server/licenses/thirdparty/httplib.h.LICENSE"
cat > "$stage/BUILD-INFO" <<EOF
s-translator GPU servers, release $VERSION (built by app/build_servers.sh)
llama.cpp             $LLAMA_REPO @ $LLAMA_REV
stable-diffusion.cpp  $SD_REPO @ $SD_REV
image                 $IMAGE
GPU targets           $GPU_TARGETS
$(cat "$OUT/build/compiler.txt")
EOF
echo "$VERSION" > "$stage/VERSION"
mtime=$(git -C "$OUT/src/stable-diffusion.cpp" log -1 --format=%ct)
tar -C "$OUT/stage" --sort=name --owner=0 --group=0 --numeric-owner --mtime="@$mtime" -cf - "$name" \
  | xz -T4 -6 > "$OUT/$name.tar.xz"
(cd "$OUT" && sha256sum "$name.tar.xz" > "$name.tar.xz.sha256")
echo "packed: app/out/servers/$name.tar.xz ($(du -h "$OUT/$name.tar.xz" | cut -f1))"
echo "SERVERS_SHA256=$(cut -d' ' -f1 "$OUT/$name.tar.xz.sha256")  # for setup.sh"
