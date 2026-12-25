import argparse
import ctypes
import importlib
import json
import os
import platform
import shutil
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _check(label, ok, detail, failures):
    state = "PASS" if ok else "FAIL"
    print(f"[{state}] {label}: {detail}")
    if not ok:
        failures.append(f"{label}: {detail}")


def _system_memory_bytes():
    if hasattr(os, "sysconf"):
        try:
            return int(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES"))
        except (ValueError, OSError, AttributeError):
            pass
    if os.name == "nt":
        class MemoryStatus(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
        status = MemoryStatus()
        status.dwLength = ctypes.sizeof(status)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return int(status.ullTotalPhys)
    return None


def _verify_dataset(name, entry, failures):
    rel_dir = entry["directory"]
    expected_dirname = Path(rel_dir).name
    data_dir = REPO_ROOT / rel_dir
    try:
        actual_names = {p.name for p in (REPO_ROOT / "data").iterdir() if p.is_dir()}
    except OSError as exc:
        _check(f"{name} directory", False, str(exc), failures)
        return
    _check(f"{name} directory casing", expected_dirname in actual_names and data_dir.is_dir(),
           f"expected data/{expected_dirname}, found exact-case match={expected_dirname in actual_names}", failures)
    if not data_dir.is_dir():
        return

    split_keys = {}
    observed_ranges = {}
    observed_stat_values = None
    for filename, metadata in entry["required_files"].items():
        path = data_dir / filename
        if not path.is_file():
            _check(f"{name}/{filename}", False, "missing required file", failures)
            continue
        import hashlib
        digest = hashlib.sha256()
        count = 0
        times = []
        keys = []
        with path.open("rb") as f:
            for block in iter(lambda: f.read(1024 * 1024), b""):
                digest.update(block)
        if filename in ("train.txt", "valid.txt", "test.txt"):
            with path.open("r", encoding="utf-8") as f:
                for line_no, line in enumerate(f, 1):
                    parts = line.split()
                    if not parts:
                        continue
                    count += 1
                    if len(parts) < 4:
                        _check(f"{name}/{filename} format", False, f"malformed line {line_no}", failures)
                        continue
                    try:
                        subject, _relation, obj, timestamp = map(int, parts[:4])
                    except ValueError:
                        _check(f"{name}/{filename} format", False, f"non-integer field at line {line_no}", failures)
                        continue
                    times.append(timestamp)
                    keys.append((subject, obj, timestamp))
            if times:
                observed_ranges[filename[:-4]] = (min(times), max(times))
                split_keys[filename[:-4]] = set(keys)
        else:
            lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
            count = len(lines)
            if filename == "stat.txt":
                try:
                    observed_stat_values = [int(value) for value in " ".join(lines).split()]
                except ValueError:
                    observed_stat_values = None
        _check(f"{name}/{filename} SHA-256", digest.hexdigest() == metadata["sha256"],
               f"expected {metadata['sha256']}, actual {digest.hexdigest()}", failures)
        _check(f"{name}/{filename} line count", count == metadata["line_count"],
               f"expected {metadata['line_count']}, actual {count}", failures)

    _check(f"{name} stat values", observed_stat_values == entry.get("stat_values"),
           f"expected {entry.get('stat_values')}, actual {observed_stat_values}", failures)
    for split, expected in entry.get("split_metadata", {}).items():
        got = observed_ranges.get(split)
        ok = got == (expected["timestamp_min"], expected["timestamp_max"])
        _check(f"{name}/{split} timestamp bounds", ok,
               f"expected [{expected['timestamp_min']}, {expected['timestamp_max']}], actual {got}", failures)
    overlap_total = 0
    for a, b in (("train", "valid"), ("train", "test"), ("valid", "test")):
        if a in split_keys and b in split_keys:
            overlap_total += len(split_keys[a] & split_keys[b])
    expected_overlap = entry.get("cross_split_s_o_t_overlap_pairs", 0)
    _check(f"{name} cross-split (s,o,t)", overlap_total == 0 and expected_overlap == 0,
           f"manifest={expected_overlap}, observed={overlap_total}", failures)


def _cuda_smoke(failures):
    import torch
    if not torch.cuda.is_available():
        _check("CUDA smoke", False, "CUDA is unavailable", failures)
        return
    try:
        from crme.model import RME
        device = torch.device("cuda")
        csr = {
            "hh_offsets": np.zeros(9, dtype=np.int64),
            "hh_rels": np.empty(0, dtype=np.int32),
            "hh_weights": np.empty(0, dtype=np.float32),
            "tt_offsets": np.zeros(9, dtype=np.int64),
            "tt_rels": np.empty(0, dtype=np.int32),
            "tt_weights": np.empty(0, dtype=np.float32),
        }
        model = RME(4, 4, 2, csr, dim=16, history_len=2, max_paths=2, dropout=0.0).to(device)
        pad_rel = 4
        scores = model(
            torch.tensor([0], device=device), torch.tensor([1], device=device), torch.tensor([1], device=device),
            torch.full((1, 2, 2), pad_rel, dtype=torch.long, device=device),
            torch.zeros((1, 2, 2), dtype=torch.long, device=device),
            torch.zeros((1, 2), dtype=torch.long, device=device),
            path_reached=torch.zeros((1, 2), dtype=torch.long, device=device),
        )
        scores.sum().backward()
        torch.cuda.synchronize()
        _check("CUDA smoke", bool(torch.isfinite(scores).all().item()),
               f"RME forward/backward passed on {torch.cuda.get_device_name(0)}", failures)
    except Exception as exc:
        _check("CUDA smoke", False, f"{type(exc).__name__}: {exc}", failures)


def main():
    parser = argparse.ArgumentParser(description="Read-only data and Linux/CUDA cloud readiness check")
    parser.add_argument("--cuda_smoke", action="store_true", help="Run a tiny model forward/backward on CUDA")
    parser.add_argument("--strict", action="store_true", help="Exit non-zero when any required check fails")
    parser.add_argument("--manifest", default=str(REPO_ROOT / "data_manifest.json"))
    args = parser.parse_args()
    os.chdir(REPO_ROOT)
    failures = []

    py_ok = sys.version_info >= (3, 10)
    _check("Python", py_ok, platform.python_version(), failures)
    try:
        import torch
        _check("PyTorch", True, torch.__version__, failures)
        cuda_ok = torch.cuda.is_available()
        gpu = torch.cuda.get_device_name(0) if cuda_ok else "none"
        vram = int(torch.cuda.get_device_properties(0).total_memory) if cuda_ok else 0
        _check("CUDA", cuda_ok, f"available={cuda_ok}, runtime={torch.version.cuda}, GPU={gpu}, VRAM={vram / (1024**3):.2f} GiB", failures)
        print(f"[INFO] cuDNN={torch.backends.cudnn.version()}")
    except Exception as exc:
        _check("PyTorch import", False, f"{type(exc).__name__}: {exc}", failures)
    try:
        import numpy
        _check("NumPy", True, numpy.__version__, failures)
    except Exception as exc:
        _check("NumPy", False, str(exc), failures)
    try:
        import matplotlib
        _check("Matplotlib", True, matplotlib.__version__, failures)
    except Exception as exc:
        _check("Matplotlib", False, str(exc), failures)
    try:
        pymupdf = importlib.import_module("pymupdf")
        _check("PyMuPDF", True, getattr(pymupdf, "__version__", "installed"), failures)
    except Exception:
        try:
            pymupdf = importlib.import_module("fitz")
            _check("PyMuPDF", True, getattr(pymupdf, "VersionBind", "installed"), failures)
        except Exception:
            print("[OPTIONAL] PyMuPDF: absent, only standalone PDF diagram rendering is unavailable")

    manifest_path = Path(args.manifest)
    if not manifest_path.is_absolute():
        manifest_path = REPO_ROOT / manifest_path
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        _check("Manifest", manifest.get("schema_version") == 1, str(manifest_path), failures)
        required = {"ICEWS14", "ICEWS18", "GDELT_REGCN", "YAGO", "WIKI"}
        _check("Manifest datasets", required <= set(manifest.get("datasets", {})),
               f"expected {sorted(required)}, found {sorted(manifest.get('datasets', {}))}", failures)
        for name in sorted(required & set(manifest.get("datasets", {}))):
            _verify_dataset(name, manifest["datasets"][name], failures)
    except Exception as exc:
        _check("Manifest load", False, f"{type(exc).__name__}: {exc}", failures)

    usage = shutil.disk_usage(REPO_ROOT)
    mem = _system_memory_bytes()
    _check("Disk space", usage.free > 0, f"free={usage.free / (1024**3):.2f} GiB", failures)
    _check("System RAM", mem is not None and mem > 0,
           f"total={mem / (1024**3):.2f} GiB" if mem else "unavailable", failures)
    if args.cuda_smoke:
        _cuda_smoke(failures)
    print(f"Read-only preflight complete. failures={len(failures)}")
    if args.strict and failures:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
