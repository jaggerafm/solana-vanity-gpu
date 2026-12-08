"""Search engines for the Solana vanity address generator.

GpuSearcher  - CUDA engine. Talks to the NVIDIA driver directly (nvcuda.dll) through ctypes, so the
               only runtime requirement is an NVIDIA GPU driver. The kernel (vanity_kernel.cu) is
               compiled to PTX with NVRTC once and cached; a prebuilt PTX is bundled with the exe.
cpu_search   - fallback that generates keys with solders on CPU threads.

Every key the GPU reports is re-derived with solders and re-checked before it is handed out.
"""
import ctypes
import glob
import hashlib
import os
import re
import secrets
import sys
import threading
import time

import numpy as np
from solders.keypair import Keypair

ALPHABET = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz"
MAX_PATTERN = 44

WBITS = 14          # fixed-base window width (table = 19 * 16384 points, ~36 MB of VRAM)
BATCH = 32          # keys per batched field inversion
MAX_RESULTS = 1024  # matches kept per kernel launch
BLOCK = 64          # threads per block (small blocks pack this register-heavy kernel best)

# params[] layout - keep in sync with vanity_kernel.cu
P_BASE, P_PLEN, P_SLEN, P_MAXRES, P_PMASK, P_SMASK, P_WORDS = 0, 8, 9, 10, 16, 64, 112


def app_dir():
    """Per-user folder for caches and the log file."""
    base = os.environ.get("LOCALAPPDATA") or os.path.expanduser("~")
    path = os.path.join(base, "SolanaVanity")
    os.makedirs(path, exist_ok=True)
    return path


def resource_dir():
    """Folder holding bundled files (PyInstaller unpack dir, or the source folder)."""
    return getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__)))


# --------------------------------------------------------------------------- pattern

class Pattern:
    """A prefix/suffix request, as sets of allowed base58 digits per position."""

    def __init__(self, prefix="", suffix="", case_sensitive=True):
        self.prefix, self.suffix, self.case_sensitive = prefix, suffix, case_sensitive
        if not prefix and not suffix:
            raise ValueError("Enter a prefix or a suffix")
        if len(prefix) > MAX_PATTERN or len(suffix) > MAX_PATTERN:
            raise ValueError(f"Prefix and suffix can be at most {MAX_PATTERN} characters")
        self.prefix_sets = [self._allowed(c) for c in prefix]
        self.suffix_sets = [self._allowed(c) for c in reversed(suffix)]  # index 0 = last character
        cls = lambda s: "[" + "".join(ALPHABET[d] for d in sorted(s)) + "]"
        self._prefix_re = re.compile("".join(cls(s) for s in self.prefix_sets))
        self._suffix_re = re.compile("".join(cls(s) for s in reversed(self.suffix_sets)) + r"\Z")

    def _allowed(self, ch):
        variants = {ch} if self.case_sensitive else {ch.lower(), ch.upper()}
        digits = {ALPHABET.index(v) for v in variants if v in ALPHABET}
        if not digits:
            raise ValueError(f"'{ch}' is not a base58 character (0, O, I and l are never used)")
        return digits

    def matches(self, address):
        return bool(self._prefix_re.match(address)) and bool(self._suffix_re.search(address))

    # -- exact match probability for a uniformly random 32-byte key

    def _count_below(self, bound, zeros):
        """How many integers M in [0, bound) match, when the address is '1'*zeros + base58(M)."""
        plen, slen = len(self.prefix_sets), len(self.suffix_sets)
        everything = frozenset(range(58))
        total = 0
        for ndig in range(0, 46):
            if ndig and 58 ** (ndig - 1) >= bound:
                break
            length = zeros + ndig
            if length < plen or length < slen:
                continue
            sets, possible = [], True
            for pos in range(length):
                allowed = everything
                if pos < plen:
                    allowed = allowed & self.prefix_sets[pos]
                if length - 1 - pos < slen:
                    allowed = allowed & self.suffix_sets[length - 1 - pos]
                if pos < zeros:
                    if 0 not in allowed:
                        possible = False
                        break
                else:
                    sets.append(allowed - {0} if pos == zeros else allowed)
            if not possible:
                continue
            if ndig == 0:
                total += 1
                continue
            tail = [1] * (ndig + 1)                 # tail[i] = combinations of positions i..end
            for i in range(ndig - 1, -1, -1):
                tail[i] = tail[i + 1] * len(sets[i])
            if 58 ** ndig <= bound:
                total += tail[0]
                continue
            digits, rest = [], bound                # bound has exactly ndig digits here
            for _ in range(ndig):
                rest, d = divmod(rest, 58)
                digits.append(d)
            digits.reverse()
            for i in range(ndig):
                total += sum(1 for a in sets[i] if a < digits[i]) * tail[i + 1]
                if digits[i] not in sets[i]:
                    break
        return total

    def probability(self):
        """Chance that one random key matches (exact, including the 43/44 character length effect)."""
        total = 0
        for zeros in range(0, 33):                  # leading zero bytes show up as leading '1's
            hi = 256 ** (32 - zeros)
            lo = 256 ** (31 - zeros) if zeros < 32 else 0
            total += self._count_below(hi, zeros) - (self._count_below(lo, zeros) if lo else 0)
        return total / 2 ** 256

    def masks(self):
        to_mask = lambda s: sum(1 << d for d in s)
        return [to_mask(s) for s in self.prefix_sets], [to_mask(s) for s in self.suffix_sets]


# --------------------------------------------------------------------------- precomputed table

_P = 2 ** 255 - 19
_D = -121665 * pow(121666, -1, _P) % _P
_LIMB_OFFS = (0, 26, 51, 77, 102, 128, 153, 179, 204, 230)
_LIMB_BITS = (26, 25) * 5


def _base_point():
    y = 4 * pow(5, -1, _P) % _P
    xx = (y * y - 1) * pow(_D * y * y + 1, -1, _P) % _P
    x = pow(xx, (_P + 3) // 8, _P)
    if (x * x - xx) % _P:
        x = x * pow(2, (_P - 1) // 4, _P) % _P
    if x & 1:
        x = _P - x
    return x, y


def _pt_add(p, q):
    x1, y1, z1, t1 = p
    x2, y2, z2, t2 = q
    a = (y1 - x1) * (y2 - x2) % _P
    b = (y1 + x1) * (y2 + x2) % _P
    c = t1 * 2 * _D * t2 % _P
    d = z1 * 2 * z2 % _P
    e, f, g, h = b - a, d - c, d + c, b + a
    return e * f % _P, g * h % _P, f * g % _P, e * h % _P


def _to_limbs(values):
    """Python ints (mod p) -> (n, 10) int32 array of balanced radix-2^25.5 limbs."""
    raw = b"".join(v.to_bytes(32, "little") for v in values)
    words = np.frombuffer(raw, dtype="<u8").reshape(-1, 4)
    limbs = np.empty((len(values), 10), dtype=np.int64)
    for i, (off, bits) in enumerate(zip(_LIMB_OFFS, _LIMB_BITS)):
        w, s = divmod(off, 64)
        v = words[:, w] >> np.uint64(s)
        if s + bits > 64:
            v = v | (words[:, w + 1] << np.uint64(64 - s))
        limbs[:, i] = (v & np.uint64((1 << bits) - 1)).astype(np.int64)
    for i, bits in enumerate(_LIMB_BITS):           # centre each limb around zero
        carry = (limbs[:, i] + (1 << (bits - 1))) >> bits
        limbs[:, i] -= carry << bits
        if i < 9:
            limbs[:, i + 1] += carry
        else:
            limbs[:, 0] += 19 * carry
    return limbs.astype(np.int32)


def build_table(wbits):
    """table[w][e] = e * 2^(wbits*w) * B.  Window 0 as (x, y, xy), the rest as (y+x, y-x, 2dxy)."""
    nwin, wsize = (255 + wbits - 1) // wbits, 1 << wbits
    bx, by = _base_point()
    step = (bx, by, 1, bx * by % _P)
    points = []
    for _ in range(nwin):
        acc = (0, 1, 1, 0)
        points.append(acc)
        for _ in range(wsize - 1):
            acc = _pt_add(acc, step)
            points.append(acc)
        step = _pt_add(acc, step)
    prefix, run = [], 1                             # batch inversion of all Z
    for p in points:
        prefix.append(run)
        run = run * p[2] % _P
    inv = pow(run, -1, _P)
    values = [0] * (3 * len(points))
    for i in range(len(points) - 1, -1, -1):
        x, y, z, _ = points[i]
        zinv = inv * prefix[i] % _P
        inv = inv * z % _P
        x, y = x * zinv % _P, y * zinv % _P
        if i < wsize:
            values[3 * i:3 * i + 3] = (x, y, x * y % _P)
        else:
            values[3 * i:3 * i + 3] = ((y + x) % _P, (y - x) % _P, 2 * _D * x * y % _P)
    return _to_limbs(values).reshape(-1)


def load_table(wbits):
    path = os.path.join(app_dir(), f"table_w{wbits}_v1.npy")
    want = ((255 + wbits - 1) // wbits) * (1 << wbits) * 30
    try:
        table = np.load(path)
        if table.dtype == np.int32 and table.size == want:
            return table
    except (OSError, ValueError):
        pass
    table = build_table(wbits)
    try:
        np.save(path, table)
    except OSError:
        pass
    return table


# --------------------------------------------------------------------------- CUDA plumbing

class CudaError(RuntimeError):
    pass


_cuda = None
_cuda_lock = threading.Lock()


def _driver():
    """Load the CUDA driver API and declare the handful of functions we use."""
    global _cuda
    with _cuda_lock:
        if _cuda is not None:
            return _cuda
        try:
            lib = ctypes.WinDLL("nvcuda.dll") if os.name == "nt" else ctypes.CDLL("libcuda.so.1")
        except OSError as exc:
            raise CudaError("NVIDIA CUDA driver not found") from exc
        vp, u, i, sz, dp = ctypes.c_void_p, ctypes.c_uint, ctypes.c_int, ctypes.c_size_t, ctypes.c_ulonglong
        P = ctypes.POINTER
        protos = {
            "cuInit": [u],
            "cuDeviceGetCount": [P(i)],
            "cuDeviceGet": [P(i), i],
            "cuDeviceGetName": [ctypes.c_char_p, i, i],
            "cuDeviceGetAttribute": [P(i), i, i],
            "cuCtxCreate_v2": [P(vp), u, i],
            "cuCtxDestroy_v2": [vp],
            "cuCtxPushCurrent_v2": [vp],
            "cuCtxPopCurrent_v2": [P(vp)],
            "cuCtxSynchronize": [],
            "cuModuleLoadData": [P(vp), ctypes.c_char_p],
            "cuModuleGetFunction": [P(vp), vp, ctypes.c_char_p],
            "cuMemAlloc_v2": [P(dp), sz],
            "cuMemFree_v2": [dp],
            "cuMemcpyHtoD_v2": [dp, vp, sz],
            "cuMemcpyDtoH_v2": [vp, dp, sz],
            "cuLaunchKernel": [vp, u, u, u, u, u, u, u, vp, P(vp), P(vp)],
        }
        for name, argtypes in protos.items():
            fn = getattr(lib, name)
            fn.argtypes, fn.restype = argtypes, ctypes.c_int
        _cuda = lib
        return lib


def _check(code, what):
    if code:
        hints = {2: "out of GPU memory", 100: "no CUDA-capable GPU", 218: "kernel image rejected by driver",
                 700: "illegal memory access in kernel", 719: "kernel launch failed", 999: "unknown driver error"}
        raise CudaError(f"{what} failed (CUDA error {code}{': ' + hints[code] if code in hints else ''})")


def detect_gpu():
    """Name of the first CUDA GPU, or None when CUDA is unavailable."""
    try:
        cu = _driver()
        _check(cu.cuInit(0), "cuInit")
        count = ctypes.c_int()
        _check(cu.cuDeviceGetCount(ctypes.byref(count)), "cuDeviceGetCount")
        if count.value < 1:
            return None
        dev = ctypes.c_int()
        _check(cu.cuDeviceGet(ctypes.byref(dev), 0), "cuDeviceGet")
        name = ctypes.create_string_buffer(128)
        _check(cu.cuDeviceGetName(name, 128, dev), "cuDeviceGetName")
        return name.value.decode(errors="replace")
    except (CudaError, OSError, AttributeError):
        return None


def _find_nvrtc():
    found = []
    for base in sys.path:
        found += glob.glob(os.path.join(base, "nvidia", "cuda_nvrtc", "bin", "nvrtc64_*.dll"))
    cuda_path = os.environ.get("CUDA_PATH")
    if cuda_path:
        found += glob.glob(os.path.join(cuda_path, "bin", "nvrtc64_*.dll"))
        found += glob.glob(os.path.join(cuda_path, "bin", "x64", "nvrtc64_*.dll"))
    found = [f for f in found if ".alt." not in os.path.basename(f)]
    return found[0] if found else None


def kernel_source():
    with open(os.path.join(resource_dir(), "vanity_kernel.cu"), "rb") as fh:
        return fh.read()


def _kernel_options(wbits, batch):
    return [b"--gpu-architecture=compute_61", b"-DWBITS=%d" % wbits, b"-DBATCH=%d" % batch]


def kernel_ptx_name(wbits=WBITS, batch=BATCH):
    digest = hashlib.sha256(kernel_source() + b"\0".join(_kernel_options(wbits, batch))).hexdigest()[:16]
    return f"vanity_kernel_{digest}.ptx"


def compile_ptx(wbits=WBITS, batch=BATCH):
    """Compile the kernel with NVRTC and return the PTX image."""
    dll = _find_nvrtc()
    if not dll:
        raise CudaError("GPU kernel is not prebuilt and NVRTC is missing "
                        "(pip install nvidia-cuda-nvrtc-cu12)")
    # NVRTC loads its "builtins" companion DLL by bare name, so make that resolvable first
    os.environ["PATH"] = os.path.dirname(dll) + os.pathsep + os.environ.get("PATH", "")
    for companion in glob.glob(os.path.join(os.path.dirname(dll), "nvrtc-builtins64_*.dll")):
        ctypes.CDLL(companion)
    rtc = ctypes.CDLL(dll)
    P, vp, cp = ctypes.POINTER, ctypes.c_void_p, ctypes.c_char_p
    rtc.nvrtcCreateProgram.argtypes = [P(vp), cp, cp, ctypes.c_int, P(cp), P(cp)]
    rtc.nvrtcCompileProgram.argtypes = [vp, ctypes.c_int, P(cp)]
    rtc.nvrtcGetProgramLogSize.argtypes = [vp, P(ctypes.c_size_t)]
    rtc.nvrtcGetProgramLog.argtypes = [vp, cp]
    rtc.nvrtcGetPTXSize.argtypes = [vp, P(ctypes.c_size_t)]
    rtc.nvrtcGetPTX.argtypes = [vp, cp]
    rtc.nvrtcDestroyProgram.argtypes = [P(vp)]
    prog = vp()
    if rtc.nvrtcCreateProgram(ctypes.byref(prog), kernel_source(), b"vanity_kernel.cu", 0, None, None):
        raise CudaError("nvrtcCreateProgram failed")
    try:
        opts = _kernel_options(wbits, batch)
        rc = rtc.nvrtcCompileProgram(prog, len(opts), (cp * len(opts))(*opts))
        if rc:
            size = ctypes.c_size_t()
            rtc.nvrtcGetProgramLogSize(prog, ctypes.byref(size))
            log = ctypes.create_string_buffer(size.value + 1)
            rtc.nvrtcGetProgramLog(prog, log)
            raise CudaError(f"kernel compilation failed ({rc}):\n{log.value.decode(errors='replace')}")
        size = ctypes.c_size_t()
        rtc.nvrtcGetPTXSize(prog, ctypes.byref(size))
        ptx = ctypes.create_string_buffer(size.value)
        rtc.nvrtcGetPTX(prog, ptx)
        return ptx.raw
    finally:
        rtc.nvrtcDestroyProgram(ctypes.byref(prog))


def load_ptx(wbits=WBITS, batch=BATCH):
    """Prebuilt PTX if one matches this exact source, otherwise compile and cache."""
    name = kernel_ptx_name(wbits, batch)
    for folder in (resource_dir(), app_dir()):
        try:
            with open(os.path.join(folder, name), "rb") as fh:
                return fh.read()
        except OSError:
            pass
    ptx = compile_ptx(wbits, batch)
    try:
        with open(os.path.join(app_dir(), name), "wb") as fh:
            fh.write(ptx)
    except OSError:
        pass
    return ptx


# --------------------------------------------------------------------------- GPU engine

class GpuSearcher:
    """Owns a CUDA context with the kernel and table loaded. Usable from any one thread at a time."""

    def __init__(self, status=lambda msg: None, wbits=WBITS, batch=BATCH):
        self.wbits, self.batch = wbits, batch
        self._cu = cu = _driver()
        _check(cu.cuInit(0), "cuInit")
        dev = ctypes.c_int()
        _check(cu.cuDeviceGet(ctypes.byref(dev), 0), "cuDeviceGet")
        name = ctypes.create_string_buffer(128)
        _check(cu.cuDeviceGetName(name, 128, dev), "cuDeviceGetName")
        self.name = name.value.decode(errors="replace")
        sms = ctypes.c_int()
        _check(cu.cuDeviceGetAttribute(ctypes.byref(sms), 16, dev), "cuDeviceGetAttribute")
        self.sm_count = max(1, sms.value)

        status("Preparing lookup tables…")
        table = load_table(wbits)
        status("Compiling GPU kernel…")
        ptx = load_ptx(wbits, batch)

        self._ctx = ctypes.c_void_p()
        _check(cu.cuCtxCreate_v2(ctypes.byref(self._ctx), 4, dev), "cuCtxCreate")  # 4 = blocking sync
        try:
            status("Loading GPU kernel…")
            module = ctypes.c_void_p()
            _check(cu.cuModuleLoadData(ctypes.byref(module), ptx), "cuModuleLoadData")
            self._search = ctypes.c_void_p()
            _check(cu.cuModuleGetFunction(ctypes.byref(self._search), module, b"vanity_search"), "cuModuleGetFunction")
            self._selftest = ctypes.c_void_p()
            _check(cu.cuModuleGetFunction(ctypes.byref(self._selftest), module, b"vanity_selftest"), "cuModuleGetFunction")
            self._table = self._alloc(table.nbytes)
            _check(cu.cuMemcpyHtoD_v2(self._table, table.ctypes.data, table.nbytes), "table upload")
            self._params_host = np.zeros(P_WORDS, dtype=np.uint64)
            self._params = self._alloc(self._params_host.nbytes)
            self._results_host = np.zeros(2 + 2 * MAX_RESULTS, dtype=np.uint32)
            self._results = self._alloc(self._results_host.nbytes)
        except Exception:
            cu.cuCtxDestroy_v2(self._ctx)
            self._ctx = None
            raise
        self._pop()
        self._blocks = self.sm_count * 8

    # -- context helpers

    def _alloc(self, nbytes):
        ptr = ctypes.c_ulonglong()
        _check(self._cu.cuMemAlloc_v2(ctypes.byref(ptr), nbytes), "cuMemAlloc")
        return ptr

    def _push(self):
        _check(self._cu.cuCtxPushCurrent_v2(self._ctx), "cuCtxPushCurrent")

    def _pop(self):
        _check(self._cu.cuCtxPopCurrent_v2(ctypes.byref(ctypes.c_void_p())), "cuCtxPopCurrent")

    def close(self):
        if self._ctx:
            self._cu.cuCtxDestroy_v2(self._ctx)
            self._ctx = None

    def _set_params(self, pattern, base):
        p = self._params_host
        p[:] = 0
        p[P_BASE:P_BASE + 8] = np.frombuffer(base, dtype=">u4")
        pmask, smask = pattern.masks()
        p[P_PLEN], p[P_SLEN], p[P_MAXRES] = len(pmask), len(smask), MAX_RESULTS
        p[P_PMASK:P_PMASK + len(pmask)] = pmask
        p[P_SMASK:P_SMASK + len(smask)] = smask
        _check(self._cu.cuMemcpyHtoD_v2(self._params, p.ctypes.data, p.nbytes), "params upload")

    def _launch(self, func, blocks, *args):
        cu = self._cu
        holders = list(args)
        argv = (ctypes.c_void_p * len(holders))(*[ctypes.addressof(a) for a in holders])
        _check(cu.cuLaunchKernel(func, blocks, 1, 1, BLOCK, 1, 1, 0, None, argv, None), "cuLaunchKernel")
        _check(cu.cuCtxSynchronize(), "kernel execution")

    @staticmethod
    def seed_for(base, counter):
        return hashlib.sha256(base + counter.to_bytes(8, "big")).digest()

    # -- search

    def search(self, pattern, stop, on_match, on_progress, target_ms=60.0, max_keys=None):
        """Run until `stop` is set or on_match returns False.

        on_match(keypair) is called for every verified match, on_progress(keys, seconds) after every
        kernel launch. target_ms is the length of one launch: shorter keeps the desktop smoother,
        longer is marginally faster. max_keys optionally bounds the total work (for benchmarks).
        """
        cu = self._cu
        per_block = BLOCK * self.batch
        done = 0
        self._push()
        try:
            while not stop.is_set():
                base = secrets.token_bytes(32)      # fresh key material for every launch
                self._set_params(pattern, base)
                res = self._results_host
                res[:2] = 0
                _check(cu.cuMemcpyHtoD_v2(self._results, res.ctypes.data, 8), "results reset")
                blocks = self._blocks
                started = time.perf_counter()
                self._launch(self._search, blocks, self._table, self._params, self._results, ctypes.c_uint(1))
                elapsed = time.perf_counter() - started
                _check(cu.cuMemcpyDtoH_v2(res.ctypes.data, self._results, 8), "results read")
                found = min(int(res[0]), MAX_RESULTS)
                if found:
                    _check(cu.cuMemcpyDtoH_v2(res.ctypes.data, self._results, 8 + 8 * found), "results read")
                keys = blocks * per_block
                done += keys
                on_progress(keys, elapsed)
                for i in range(found):
                    counter = int(res[2 + 2 * i]) | (int(res[3 + 2 * i]) << 32)
                    keypair = Keypair.from_seed(self.seed_for(base, counter))
                    if not pattern.matches(str(keypair.pubkey())):
                        raise CudaError("GPU returned a key that failed CPU verification")
                    if on_match(keypair) is False:
                        return
                if max_keys is not None and done >= max_keys:
                    return
                # steer the launch length towards the target
                scale = min(4.0, max(0.25, (target_ms / 1000.0) / max(elapsed, 1e-4)))
                self._blocks = int(min(1 << 20, max(self.sm_count, round(blocks * scale))))
        finally:
            self._pop()

    def selftest(self, count=4096, pattern=None):
        """Compare GPU public keys (and match flags) against solders. Returns the number checked."""
        pattern = pattern or Pattern(prefix="1", case_sensitive=True)
        base = secrets.token_bytes(32)
        out_host = np.zeros(9 * count, dtype=np.uint32)
        self._push()
        try:
            self._set_params(pattern, base)
            out = self._alloc(out_host.nbytes)
            try:
                blocks = (count + BLOCK - 1) // BLOCK
                self._launch(self._selftest, blocks, self._table, self._params, out, ctypes.c_uint(count))
                _check(self._cu.cuMemcpyDtoH_v2(out_host.ctypes.data, out, out_host.nbytes), "selftest read")
            finally:
                self._cu.cuMemFree_v2(out)
        finally:
            self._pop()
        rows = out_host.reshape(count, 9)
        for i in range(count):
            keypair = Keypair.from_seed(self.seed_for(base, i))
            expect = bytes(keypair.pubkey())
            if rows[i, :8].astype("<u4").tobytes() != expect:
                raise CudaError(f"selftest: public key mismatch at {i}")
            if bool(rows[i, 8]) != pattern.matches(str(keypair.pubkey())):
                raise CudaError(f"selftest: match flag mismatch at {i} ({keypair.pubkey()})")
        return count


# --------------------------------------------------------------------------- CPU engine

def cpu_search(pattern, stop, on_match, on_progress, threads=1):
    """Fallback: brute force with solders on `threads` CPU threads. Blocks until stopped."""
    lock = threading.Lock()

    def worker():
        chunk = 2000
        while not stop.is_set():
            started = time.perf_counter()
            for _ in range(chunk):
                keypair = Keypair()
                if pattern.matches(str(keypair.pubkey())):
                    with lock:
                        if stop.is_set():
                            return
                        if on_match(keypair) is False:
                            stop.set()
                            return
            on_progress(chunk, time.perf_counter() - started)

    pool = [threading.Thread(target=worker, daemon=True) for _ in range(max(1, threads))]
    for t in pool:
        t.start()
    for t in pool:
        t.join()
