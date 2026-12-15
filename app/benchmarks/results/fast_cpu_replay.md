# Replay Fast's CPU stages without inference

From `app/`, use a trusted capture of the four bundled Pepper&Carrot pages and two
trusted app checkouts (the driver imports their Python code). For this change the
comparison isolates four CPU optimizations: shared decoded masks, exterior flood
fill, bounded RGB comparisons and conditional lossless PNG compression. Do not
substitute a checkout with changed lettering behavior for one arm; the driver
expects identical rendering.

```sh
# Smoke: A and B, one worker, fresh then resume (four rows).
.venv/bin/python -I benchmarks/fast_cpu_replay.py --capture out/replay-job \
  --before ../../replay-A/app --after ../../replay-B/app --smoke

# Full run: ABBA ×3 with one and two lettering workers, fresh and resume (48 rows).
.venv/bin/python -I benchmarks/fast_cpu_replay.py --capture out/replay-job \
  --before ../../replay-A/app --after ../../replay-B/app > out/local-replay.csv
```

The capture is read-only. It can be prepared on CPU or with the usual GPU app
setup. It needs the bundled original JPEGs `pc_e06p01`, `pc_e06p02`, `pc_e06p04` and
`pc_e37p02`, with exactly those names in `pages/`. Each stem also needs
`detect/<stem>.{json,masks.npz,glyphs.png}`, `crops/<stem>/{boxes.json,ocr_routed.json,NN.png}`
and `erase/<stem>.{ours.png,regions.json}`. The bundled script's crop IDs must match.
All other capture files, including its settings, script and edits, are ignored.

If starting from the bundled pages, you can obtain the capture with the normal
GPU app and pinned base models. This setup runs detection, OCR, and erasure in a
separate job outside the benchmark. The supplied script bypasses translation:

```sh
PADDLE_OFF=1 .venv/bin/python -I pipeline.py \
  ../samples/zh/pages/pc_e06p01.jpg ../samples/zh/pages/pc_e06p02.jpg \
  ../samples/zh/pages/pc_e06p04.jpg ../samples/color/pages/pc_e37p02.jpg \
  --mode fast --script sample_script.json --job out/replay-job -o out/replay-sample.en.cbz
```

The driver reuses the same detections, crops, OCR, decoded erasures, and English
script in both arms. Unpack, checkpoints, lettering, and final CBZ writing are
real. It checks ordered archive contents (excluding ZIP timestamps), outputs,
settings-derived script/layout bytes, and decoded erased pixels. If anything
differs or resume reopens the model lane, it fails; discard partial CSV on error.

No model inference, provider key, or GPU is required for the replay itself. The
worker imports PyTorch before the fresh timer, with the devices hidden. Memory
in the CSV is the largest child worker's peak RSS, not total chapter memory.
Do not add those timings to isolated stage timings or extrapolate to live GPU
inference and translation.

## Paired results on the four bundled pages

[Raw times](fast_cpu_replay.csv). Each time is the median elapsed time for all four
pages across six runs. In each of three ABBA blocks, each arm ran one and two workers
in alternating order, starting fresh and then resuming the same job. This is a complete
48-row replay. A separate attempt interrupted by a disconnect was discarded in full.

| Workers | Job | Before | After | Elapsed change |
| ---: | :--- | ---: | ---: | ---: |
| 1 | fresh | 19.356 s | 15.469 s | −20.1% |
| 1 | resume | 14.598 s | 14.488 s | −0.7% |
| 2 | fresh | 17.440 s | 10.327 s | −40.8% |
| 2 | resume | 9.435 s | 9.012 s | −4.5% |

Every fresh B run was faster than every fresh A run at the same worker count.
**Resume ranges overlapped:** the small differences do not establish a reliable speedup.
Fresh runs include writing the erasure cache. Resume reads it and repeats lettering
and packing. These are not full chapter times.

- A decoded the masks twice per lettering pass, filled holes with SciPy, compared RGB
  arrays after widening the pixels and saved the cache PNGs with Pillow defaults.
  B shared the decoded masks, flood-filled the exterior, bounded RGB comparisons and
  sampled each cache image to select lossless compression. Everything else was fixed.
  Both arms used the same captured erasures. Neither ran the later card-outline
  change or any inpainting while timed.
- Reference Git trees for the exact application files used (tests are not replayed):
  - A: `2ec968e3b184b7501585eaa0d71d001a17849cc9`
  - B: `4e1917de061b060cd91b666df5e318db294e7c2f`
- In every trial, JPEG bytes and order, ComicInfo.xml, archive comment, script and
  layouts for 23 blocks matched. All four erased RGB arrays matched exactly.
  The internal PNGs grew from 32,117,855 to 32,262,629 bytes (+0.45%); the sample
  heuristic is not a size guarantee.
- Linux x86-64, Python 3.12.16, NumPy 2.5.4, OpenCV 5.0.0.93, Pillow 13.0.0,
  SciPy 1.18.1 and PyTorch 2.13.0+cpu. Detection, Hayai fallback OCR and LaMa were
  captured once on CPU. Re-capturing or changing dependencies can change hashes.
- Snapshot SHA-256: `8461c96fd3a1fa5504bcb098ee3e5c19d833b388dcb5b6194721690a147035ac`
- Output SHA-256: `88a101339e3e3d81f7ec9e02d9823b24189eb8a9da41dce83049c51e91a581f8`

## Separate synthetic test: overlap checks over art

[Raw times](fast_overlap.csv). This isolates a **different** change in `erase.ours`.
A compared full-page masks; B checked only the incoming window and tracked union
sizes. Both arms included the later card-outline change and kept full-page
masks and chose the first region overlapping at least 80% of the smaller mask.
These medians include stand-in calls and crop copies but **no inference**. They
do not measure chapter speed or add to the four-page results above. The only
source difference was the overlap change (`git hash-object erase.py` from `app/`):

- A: `a8fdf7f5a9c2dc1f782120461e496089a1f303ad`
- B: `5ae3e459dcc9416d77eebf9abefccbc809033c14`

To replay the timed synthetic rows, use two **trusted** app directories from
the same revision. In A, reverse just the overlap change. Do not use the
four-page replay pair above. From `app/`:

```sh
.venv/bin/python -I benchmarks/fast_overlap.py --before ../../overlap-A/app \
  --after ../../overlap-B/app > out/local-overlap.csv
```

The script checks the first output digest of each shape against every other
trial of that shape. Ignore partial CSVs if it exits with an error. The extra
edge and fallback checks below are separate from these timings.

| Page | Distinct + duplicate boxes | Before | After |
| :--- | ---: | ---: | ---: |
| 1600×2400 | 1 + 0 | 43.3 ms | 32.1 ms |
| 1600×2400 | 4 + 0 | 179.3 ms | 98.3 ms |
| 1600×2400 | 12 + 3 | 1001.5 ms | 364.0 ms |
| 2481×3503 | 16 + 4 | 2614.9 ms | 453.3 ms |

Each shape ran ABBA ×3 on one CPU thread. We placed black 24×30 synthetic glyphs on
seeded RGB noise (`default_rng(4201)`, values 65–194), then added enclosing boxes
for the first 0, 0, 3 or 4 glyphs. The stand-in returned each crop XOR 157. Ordered
calls, input shapes, strides, RGB and masks, final pixels, mask and logs matched.
An additional 24 paired dense cases covered corners, close neighbours, reversed
order, forced redraws and error fallback (768 calls per arm); the reference queue
comparison matched on 11,000 successive insertions including 3,105 merges.
