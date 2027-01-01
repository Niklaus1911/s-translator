"""Opt-in native Windows DirectML. A listed provider is not evidence that any model used it.

Settings contain only the selected DXGI adapter. A missing file means CPU. Setup saves a selection
only after a real model has run with confirmed placement and passed a numerical check on public art.
"""
import ctypes as c
import json
import os
from pathlib import Path
import tempfile
import threading
import time
import uuid

import cuda_runtime
import runtime_os

CONFIG = Path(__file__).resolve().parent / ".tools/dml.json"
PROVIDER = "DmlExecutionProvider"
FAILED = 6  # distinct from an input error, partial output or interruption
_REPORT = {}
RECOVERY = (r"DirectML unavailable. Run .\setup.cmd --models=base --backend=directml to recheck the GPU "
            r"or .\setup.cmd --models=none --backend=cpu to switch to CPU. Then resume.")


class DirectMLError(RuntimeError):
    """Stop the job without publishing a partial translation or silently switching a stage to CPU."""


def adapters():
    """Enumerate in DXGI order, not WMI order. DML device_id uses DXGI indices, including gaps."""
    if os.name != "nt":
        raise DirectMLError("DirectML requires Windows.")
    from ctypes import wintypes as w

    class Desc(c.Structure):  # DXGI_ADAPTER_DESC1
        _fields_ = [("name", w.WCHAR * 128), ("vendor", w.UINT), ("device", w.UINT),
                    ("subsystem", w.UINT), ("revision", w.UINT), ("dedicated", c.c_size_t),
                    ("system", c.c_size_t), ("shared", c.c_size_t), ("luid", w.DWORD * 2), ("flags", w.UINT)]

    def call(obj, slot, *args):
        table = c.cast(obj, c.POINTER(c.POINTER(c.c_void_p))).contents
        method = c.WINFUNCTYPE(c.c_long, c.c_void_p, *(type(a) for a in args))(table[slot])
        return method(obj, *args)

    def check(hr):
        if hr < 0:
            raise DirectMLError(f"DXGI adapter enumeration failed: 0x{hr & 0xffffffff:08x}")

    # IDXGIFactory1 :: EnumAdapters1, IDXGIAdapter1 :: GetDesc1. Both pointers are reference counted.
    iid = uuid.UUID("770aae78-f26f-4dba-a829-253c83d1b387").bytes_le
    create = c.WinDLL("dxgi.dll", winmode=0x800).CreateDXGIFactory1  # LOAD_LIBRARY_SEARCH_SYSTEM32
    create.argtypes, create.restype = [c.c_void_p, c.POINTER(c.c_void_p)], c.c_long
    factory = c.c_void_p()
    check(create(c.create_string_buffer(iid), c.byref(factory)))
    result = []
    try:
        index = 0
        while True:
            adapter = c.c_void_p()
            hr = call(factory, 12, w.UINT(index), c.pointer(adapter))
            if hr & 0xffffffff == 0x887a0002:  # DXGI_ERROR_NOT_FOUND
                return result
            check(hr)
            try:
                desc = Desc()
                check(call(adapter, 10, c.pointer(desc)))
                # Treat the Microsoft Basic Render Driver as software even without a flag.
                if not desc.flags & 3 and (desc.vendor, desc.device) != (0x1414, 0x008c):
                    result.append(dict(index=index, name=desc.name, vendor=desc.vendor, device=desc.device,
                                       subsystem=desc.subsystem, memory_mib=desc.dedicated >> 20))
            finally:
                call(adapter, 2)  # IUnknown::Release
            index += 1
    finally:
        call(factory, 2)


def _select(cards, index=None):
    if index is None:
        # Prefer dedicated AMD over integrated graphics even when another adapter owns the display.
        if cards:
            return max(cards, key=lambda a: (a["vendor"] == 0x1002, a["memory_mib"]))
    else:
        for card in cards:
            if card["index"] == index:
                return card
    choices = ", ".join(f"{a['index']}: {a['name']}" for a in cards)
    raise DirectMLError(f"Requested GPU not found. Local DXGI hardware adapters: {choices or 'none'}")


def preflight(index):
    """Fail before downloading GB of model weights. Setup rechecks the adapter during real inference."""
    card = _select(adapters(), index)
    print(f"  detected DXGI {card['index']}: {card['name']} (execution not yet verified)")


def _saved():
    try:
        value = json.loads(CONFIG.read_bytes())
        if not isinstance(value, dict) or type(value.get("index")) is not int:
            raise ValueError
        return value
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as e:
        raise DirectMLError("Unreadable DirectML selection. Choose --backend=cpu or directml again.") from e


def requested():
    return os.name == "nt" and _saved() is not None


def recovery():
    """What to do about a pipeline that ended with FAILED: the selected backend's own advice."""
    return cuda_runtime.RECOVERY if cuda_runtime.requested() else RECOVERY


def mode_labels():
    """Don't display Linux GPU timings on a Windows desktop or on a browser connected to one."""
    if cuda_runtime.requested():
        return "NVIDIA GPU", "Slower on NVIDIA GPU"
    try:
        if requested():
            return "DirectML glyphs", "CPU art + DML glyphs"
    except DirectMLError:
        return "Check DirectML", "Check DirectML"
    return "Faster on CPU", "Much slower on CPU"


def _current(saved):
    if saved is None:
        raise DirectMLError("No DirectML adapter selected.")
    card = _select(adapters(), saved["index"])
    # DXGI indices may change after a reboot, switching display inputs or a driver update.
    if any(saved.get(k) != card[k] for k in ("vendor", "device", "subsystem", "name")):
        raise DirectMLError("DXGI adapter order changed. Select the GPU again.")
    return card


def _placement(events, required_ops):
    """Reject silent CPU fallback. A fused DML partition may replace hundreds of Conv nodes."""
    gpu, cpu = [], []
    for event in events:
        args = event.get("args", {})
        if event.get("cat") != "Node" or not args.get("provider"):
            continue
        op = args.get("op_name") or event.get("name", "")
        (gpu if args["provider"] == PROVIDER else cpu).append(op)
    if not gpu:
        raise DirectMLError("The ONNX profile contains no DirectML kernels.")
    off_device = [op for op in cpu if any(required in op for required in required_ops)]
    if off_device:
        raise DirectMLError(f"CPU fallback: {len(off_device)} required operations ran outside DirectML.")
    fused = sum(op.startswith("DmlFusedNode_") for op in gpu)
    if not fused and not all(any(required in op for op in gpu) for required in required_ops):
        raise DirectMLError("DirectML did not execute the required model operations.")
    return dict(provider=PROVIDER, dml_nodes=len(gpu), cpu_nodes=len(cpu), fused_nodes=fused,
                conv_nodes=sum("Conv" in op for op in gpu), cpu_conv_nodes=sum("Conv" in op for op in cpu))


def _start(path, card, shape, profile_dir):
    import onnxruntime as ort

    ort.disable_telemetry_events()
    if PROVIDER not in ort.get_available_providers():
        raise DirectMLError("This ONNX Runtime installation has no DirectML provider.")
    options = ort.SessionOptions()
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.enable_mem_pattern = False
    options.enable_profiling = True
    options.profile_file_prefix = str(profile_dir / "placement")
    if len(shape) == 4:
        # Specialize only the dynamic spatial dimensions. No image stretching or fixed-size padding.
        for key, size in zip(("height", "width"), shape[-2:]):
            options.add_free_dimension_override_by_name(key, size)
    providers = [(PROVIDER, {"device_id": str(card["index"])}), "CPUExecutionProvider"]
    session = ort.InferenceSession(str(path), options, providers=providers)
    session.disable_fallback()
    if session.get_providers()[:1] != [PROVIDER]:
        raise DirectMLError("DirectML session creation fell back to the CPU.")
    return session


def open_model(name, path, *, required_ops, card=None):
    """A single-shape cache bounds GPU memory. DirectML forbids concurrent runs on one session."""
    try:
        card = _current(_saved()) if card is None else card
    except OSError as e:
        raise DirectMLError("Could not read the selected DXGI adapter.") from e
    shape, session = None, None
    lock = threading.Lock()
    report = dict(adapter=card["name"], device_id=card["index"], calls=0, inference_s=0.0)

    def run(current, inputs):
        args = {meta.name: value for meta, value in zip(current.get_inputs(), inputs, strict=True)}
        start = time.perf_counter()
        output, = current.run(None, args)
        report["inference_s"] += time.perf_counter() - start
        return output

    def predict(*inputs):
        nonlocal shape, session
        with lock:
            try:
                actual = inputs[0].shape
                if session is None or shape != actual:
                    session = None  # free the previous shape before allocating its replacement
                    with tempfile.TemporaryDirectory(prefix="s-translator-dml-") as tmp:
                        folder = Path(tmp)
                        session = _start(path, card, actual, folder)
                        try:
                            result = run(session, inputs)
                        finally:
                            profile = Path(session.end_profiling())
                        if profile.resolve().parent != folder.resolve():
                            raise DirectMLError("DirectML placement profile not found.")
                        report.update(_placement(json.loads(profile.read_bytes()), required_ops))
                    shape = actual
                else:
                    result = run(session, inputs)
                if name == "glyph":
                    import numpy as np
                    if (result.shape != (1, 1, *actual[-2:]) or result.dtype != np.float32
                            or not np.isfinite(result).all() or result.min() < 0 or result.max() > 1):
                        raise DirectMLError("DirectML returned invalid glyph probabilities.")
                report["calls"] += 1
                _REPORT[name] = report.copy()
                return result
            except Exception as e:
                session = None
                if isinstance(e, DirectMLError):
                    raise
                raise DirectMLError(f"DirectML {name} inference failed: {e}") from e
    return predict


def clear_report():
    _REPORT.clear()


def report():
    return _REPORT.copy()


def setup_backend(backend, *, check, base, adapter):
    """Validate before changing the saved choice. An explicit CPU reset also repairs broken settings."""
    saved = _saved() if check or backend is None else None
    if check and backend and (backend == "directml") != bool(saved):
        raise DirectMLError("Selected backend differs from the requested check.")
    if backend == "cpu" or (backend is None and saved is None):
        if not check and backend == "cpu":
            CONFIG.unlink(missing_ok=True)
        print("  ok       Windows backend: CPU")
        return
    card = _current(saved) if saved else _select(adapters(), adapter)
    if adapter is not None and adapter != card["index"]:
        raise DirectMLError("Saved adapter does not match --adapter.")
    if not base:
        print("  note     DirectML selected but not tested; include base to verify the GPU.")
        return
    print(f"  testing  DirectML on DXGI {card['index']}: {card['name']} ({card['memory_mib']} MiB dedicated)")
    import export_glyph
    path = export_glyph.ensure_model(check=check)
    predict = open_model("glyph", path, required_ops={"Conv"}, card=card)
    export_glyph.validate(predict)
    proof = report()["glyph"]
    print(f"  ok       {proof['provider']}: {proof['calls']} glyph checks passed against PyTorch CPU; "
          f"{proof['inference_s']:.3f}s inference. Last shape: {proof['dml_nodes']} DirectML nodes "
          f"({proof['conv_nodes']} explicit Conv, {proof['fused_nodes']} fused partitions), "
          f"{proof['cpu_nodes']} CPU nodes ({proof['cpu_conv_nodes']} Conv).")
    if not check:
        CONFIG.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=CONFIG.parent) as tmp:
            staged = Path(tmp) / CONFIG.name
            staged.write_text(json.dumps(card), encoding="utf-8")
            runtime_os.replace(staged, CONFIG)
