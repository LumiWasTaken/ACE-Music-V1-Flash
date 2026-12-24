# Notice of Modification: Modified from upstream ACE-Music/ACE-Music-V1-Flash for ACE-Music-Studio (2026).
"""Run the DiT with the release weights and its flow sampler."""

from collections import OrderedDict
import json
import math
import os
import threading
from pathlib import Path
from time import perf_counter
import warnings
import weakref

import numpy as np
from safetensors import safe_open
import torch
from torch import nn
from transformers import AutoTokenizer

from ...lm.conditions import Condition, format_condition
from ...host.accelerator import gpu_api, is_gpu_type
from ...host.logging_setup import get_logger
from ...lora import merge_flash_dit
from ...timeline import WINDOW_FRAMES
from . import compiled
from . import encoder_quant
from .compiled import Compiled
from .dit_model import FlowText2Music
from .dit_noise import seeded_noise
from ...solver import DEFAULT_SAMPLER, evaluations
from .dit_sampling import flow_sample
from .dit_tower import Tower, kernel_name, load_kernels
from .residency import GIB, Resident, default_budget

log = get_logger("dit")

# The audio decoder's weights in float32 (0.67 GiB); float16 takes half.
DECODER_BYTES = int(0.7 * GIB)


def map_tensors(path):
    """Map a safetensors file read-only and return zero-copy tensors.

    On Windows, safetensors' PyTorch loader slices a ``torch.UntypedStorage``
    file mapping, and reading such a slice of a file above 4 GiB is an access
    violation (torch 2.14, safetensors 0.8). A read-only NumPy mapping has no
    such limit and does not charge the whole file to the commit limit.

    Each tensor has a mapping of its own, so freeing a tensor (once it has been
    copied to the GPU, say) unmaps its pages. With one mapping for the whole file,
    any tensor still alive (the host-side embedding tables) kept every page read
    during loading in the process's working set.
    """
    with open(path, "rb") as file:
        length = int.from_bytes(file.read(8), "little")
        header = json.loads(file.read(length))
    header.pop("__metadata__", None)
    dtypes = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32, "I64": torch.int64}
    tensors = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        for name, entry in header.items():
            begin, end = (8 + length + offset for offset in entry["data_offsets"])
            dtype = dtypes[entry["dtype"]]
            if end == begin:
                # A zero-length mapping would map the whole file on Windows.
                tensors[name] = torch.empty(entry["shape"], dtype=dtype)
                continue
            data = np.memmap(path, dtype=np.uint8, mode="r", offset=begin, shape=(end - begin,))
            tensors[name] = torch.from_numpy(data).view(dtype).reshape(entry["shape"])
    return tensors


def _beta_bell_weight(
    raw_t: float, peak_t: float = 0.55, t_min: float = 0.10, t_max: float = 0.86, conc: float = 2.5
) -> float:
    """Exact mode-aligned Beta kernel in (t_min, t_max): unique peak == 1.0 at raw_t == peak_t (zero flat-top clipping)."""
    if raw_t <= t_min or raw_t >= t_max:
        return 0.0
    u = (raw_t - t_min) / (t_max - t_min)
    u_p = min(0.92, max(0.08, (peak_t - t_min) / (t_max - t_min)))
    a = conc * u_p
    b = conc * (1.0 - u_p)
    val = (u / u_p) ** a * ((1.0 - u) / (1.0 - u_p)) ** b
    return float(min(1.0, max(0.0, val)))


def project_triple_gram_schmidt_one_sided(
    d_lyric: torch.Tensor,
    d_spk: torch.Tensor,
    d_style: torch.Tensor,
    eps: float = 1e-8,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Hierarchical one-sided Gram-Schmidt projection (`Lyric > Speaker > Style`).

    Guarantees zero destructive cancellation across all three conditioning axes:
      - ``<d_spk_orth, d_lyric_orth> >= 0``
      - ``<d_style_orth, d_lyric_orth> >= 0``
      - ``<d_style_orth, d_spk_orth> >= 0``
    """
    orig_dtype = d_lyric.dtype
    dl = d_lyric.double()
    ds = d_spk.double()
    dst = d_style.double()

    n_lyr = torch.linalg.vector_norm(dl, dim=-1, keepdim=True)
    u_1 = torch.where(n_lyr > eps, dl / n_lyr.clamp_min(eps), torch.zeros_like(dl))

    dot_spk_1 = torch.sum(ds * u_1, dim=-1, keepdim=True)
    ds_orth = ds - torch.clamp(dot_spk_1, max=0.0) * u_1

    # Orthonormalize second basis vector u_2 perpendicular to u_1 so sequential projections commute cleanly
    e_2 = ds_orth - torch.sum(ds_orth * u_1, dim=-1, keepdim=True) * u_1
    n_2 = torch.linalg.vector_norm(e_2, dim=-1, keepdim=True)
    u_2 = torch.where(n_2 > eps, e_2 / n_2.clamp_min(eps), torch.zeros_like(e_2))

    dst_1 = dst - torch.clamp(torch.sum(dst * u_1, dim=-1, keepdim=True), max=0.0) * u_1
    dst_orth = dst_1 - torch.clamp(torch.sum(dst_1 * u_2, dim=-1, keepdim=True), max=0.0) * u_2
    return dl.to(orig_dtype), ds_orth.to(orig_dtype), dst_orth.to(orig_dtype)


def _apply_apg_tail(
    state: torch.Tensor,
    x0_c: torch.Tensor,
    dx0: torch.Tensor,
    raw_t: float,
    previous: torch.Tensor,
    valid: torch.Tensor,
    momentum_beta: float,
    eta: float,
    scale: float,
    tau: float = 1.25,
    w_high: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    if w_high != 1.0 and dx0.shape[0] >= 3:
        pad = torch.cat((dx0[:1], dx0, dx0[-1:]), dim=0)
        low = 0.25 * pad[:-2] + 0.5 * pad[1:-1] + 0.25 * pad[2:]
        dx0 = low + w_high * (dx0 - low)
    m = (dx0 + momentum_beta * previous) * valid
    norm = torch.linalg.vector_norm(m, dim=-1, keepdim=True)
    m_capped = m * torch.clamp(tau / (norm + 1e-8), max=1.0)
    u_c = x0_c / (torch.linalg.vector_norm(x0_c, dim=-1, keepdim=True) + 1e-8)
    parallel = torch.sum(m_capped * u_c, dim=-1, keepdim=True) * u_c
    orthogonal = m_capped - parallel
    x0_guided = x0_c + (scale - 1.0) * (orthogonal + eta * parallel)
    v_guided = (state - x0_guided) / max(raw_t, 1e-5)
    return v_guided * valid, m


def _dual_orth_apg_x0(
    state, v_cond, v_style_only, v_uncond, raw_t, previous, valid, momentum_beta, eta, scale, tau=1.25, w_high=1.0
):
    """3-pass dual orthogonalized x0-APG.

    Prevents dense style guidance (`d_style = x0_{prm,0} - x0_{0,0}`) from destructively
    canceling lyric conditioning (`d_lyric = x0_{prm,lyr} - x0_{prm,0}`) via one-sided
    Gram-Schmidt projection over in-distribution condition triples.
    """
    x0_c = (state - raw_t * v_cond) * valid
    x0_u = (state - raw_t * v_uncond) * valid
    if v_style_only is not None:
        x0_s = (state - raw_t * v_style_only) * valid
        d_style = x0_s - x0_u
        d_lyric = x0_c - x0_s
        u_lyr = d_lyric / (torch.linalg.vector_norm(d_lyric, dim=-1, keepdim=True) + 1e-8)
        dot_sl = torch.sum(d_style * u_lyr, dim=-1, keepdim=True)
        # Remove only destructive negative projection of style onto lyric!
        d_style_orth = d_style - torch.clamp(dot_sl, max=0.0) * u_lyr
        w_sty = _beta_bell_weight(raw_t, peak_t=0.55)
        w_lyr = _beta_bell_weight(raw_t, peak_t=0.38)
        dx0 = w_sty * d_style_orth + w_lyr * 1.15 * d_lyric
    else:
        dx0 = _beta_bell_weight(raw_t, peak_t=0.52) * (x0_c - x0_u)

    return _apply_apg_tail(state, x0_c, dx0, raw_t, previous, valid, momentum_beta, eta, scale, tau=tau, w_high=w_high)


def _triple_orth_apg_x0(
    state: torch.Tensor,
    v_cond: torch.Tensor,
    v_style_vocal: torch.Tensor,
    v_style_only: torch.Tensor,
    v_uncond: torch.Tensor,
    raw_t: float,
    previous: torch.Tensor,
    valid: torch.Tensor,
    momentum_beta: float,
    eta: float,
    scale: float,
    vocal_scale: float = 1.15,
    lyric_scale: float = 1.15,
    tau: float = 1.25,
    w_high: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """4-Branch Triple One-Sided Gram-Schmidt `x0-APG` (`Lyric > Speaker > Style`).

    Branches (`V = 8` on all 4 branches so `audio_start` RoPE never shifts):
      - `v_uncond`      : `(p_null, l_null, v_null)`
      - `v_style_only`  : `(prompt, l_null, v_null)`
      - `v_style_vocal` : `(prompt, l_null, v_ref)`
      - `v_cond`        : `(prompt, lyric,  v_ref)`
    """
    x0_000 = (state - raw_t * v_uncond) * valid
    x0_100 = (state - raw_t * v_style_only) * valid
    x0_110 = (state - raw_t * v_style_vocal) * valid
    x0_111 = (state - raw_t * v_cond) * valid

    d_style = x0_100 - x0_000
    d_spk = x0_110 - x0_100
    d_lyric = x0_111 - x0_110

    d_lyric_orth, d_spk_orth, d_style_orth = project_triple_gram_schmidt_one_sided(d_lyric, d_spk, d_style)
    w_sty = _beta_bell_weight(raw_t, peak_t=0.55)
    w_spk = _beta_bell_weight(raw_t, peak_t=0.46)
    w_lyr = _beta_bell_weight(raw_t, peak_t=0.38)
    dx0 = w_sty * d_style_orth + w_spk * float(vocal_scale) * d_spk_orth + w_lyr * float(lyric_scale) * d_lyric_orth
    return _apply_apg_tail(
        state, x0_111, dx0, raw_t, previous, valid, momentum_beta, eta, scale, tau=tau, w_high=w_high
    )


def _slerp(a, b, weight):
    """Per-frame norm-preserving spherical interpolation for streaming overlap seams."""
    na = torch.linalg.vector_norm(a, dim=-1, keepdim=True)
    nb = torch.linalg.vector_norm(b, dim=-1, keepdim=True)
    ua = a / torch.clamp(na, min=1e-8)
    ub = b / torch.clamp(nb, min=1e-8)
    dot = torch.clamp(torch.sum(ua * ub, dim=-1, keepdim=True), -0.9999, 0.9999)
    omega = torch.acos(dot)
    sin_o = torch.sin(omega)
    dir_interp = torch.where(
        sin_o > 1e-4,
        (torch.sin((1.0 - weight) * omega) * ua + torch.sin(weight * omega) * ub) / torch.clamp(sin_o, min=1e-6),
        torch.lerp(ua, ub, weight),
    )
    return ((1.0 - weight) * na + weight * nb) * dir_interp


def shared_memory(device):
    """Whether the GPU's memory is system RAM (an integrated Intel GPU).

    There a host copy of a weight is a second copy in the same RAM, not a saving: nothing
    is parked in host memory, and the text encoders, which run once per song, wait in
    their read-only file mapping between songs.
    """
    device = torch.device(device)
    if device.type != "xpu":
        return False
    return bool(getattr(torch.xpu.get_device_properties(device), "is_integrated_gpu", False))


def release_pages(tensors):
    """Windows: take the pages of file-mapped host tensors out of this process's working set.

    They stay in the system file cache, which Windows counts as cached rather than in use
    and hands to whoever needs it; the next read finds them there or on disk. VirtualUnlock
    on pages that were never locked does exactly this (and reports ERROR_NOT_LOCKED).
    Only for tensors backed by a file mapping: private pages would go to the page file.
    """
    if os.name != "nt":
        return
    import ctypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.VirtualUnlock.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    kernel32.VirtualUnlock.restype = ctypes.c_int
    for tensor in tensors:
        if tensor.device.type == "cpu" and tensor.numel():
            kernel32.VirtualUnlock(tensor.data_ptr(), tensor.numel() * tensor.element_size())


def encoders_fit_pinned(tensors, *, take_turns):
    """Whether both text encoders may be pinned: only when the budget holds every parked model.

    The encoders upload once per new text, but in low-VRAM mode the DiT and the audio decoder
    upload for every window, and they are always pinned. With less RAM than all of them need,
    the encoders stay in their file mapping, which the OS can page out.
    """
    encoders = others = 0
    for key, tensor in tensors.items():
        size = tensor.numel() * tensor.element_size()
        if not key.startswith(("prompt_encoder.", "lyrics_encoder.")):
            others += size
        elif ".embed_tokens." not in key:  # the token tables never leave the host
            encoders += size
    needed = encoders + (others + DECODER_BYTES if take_turns else 0)
    limit = default_budget().limit_bytes
    if needed > limit:
        log.info(
            "text encoders stay unpinned: pinning every parked model takes {:.1f} GiB, the budget is {:.1f} GiB",
            needed / GIB,
            limit / GIB,
        )
    return needed <= limit


class AceMusicFlashDiT:
    """Encode text conditions and predict a whole song or one streaming window."""

    def __init__(self, assets: Path, device):
        assets = Path(assets)
        self.device = torch.device(device)
        config = json.loads((assets / "config.json").read_text())
        if config["patch_size"] != 1:
            raise ValueError("Flash requires a Patch1 DiT checkpoint")
        self.settings = config["sampler"]
        self.patch = 1
        self.tokenizer = AutoTokenizer.from_pretrained(assets / "tokenizer", local_files_only=True)
        # ACEMUSIC_LOW_VRAM=1: the two text encoders (2.8 GiB) run once per song, so they
        # wait in host memory and visit the GPU only while a new condition is encoded, and
        # the DiT and decoder take turns on the card.
        # ACEMUSIC_PARK_ENCODERS=1 parks only the two one-shot BF16 text encoders in their
        # file mapping while keeping the DiT backbone and audio decoder resident on the GPU
        # (freeing 1.89 GiB of VRAM without quantizing the encoders).
        # An integrated GPU always parks the encoders that way, in their file mapping, and
        # never moves the DiT out of device memory (shared_memory).
        self.shared = shared_memory(self.device)
        gpu = is_gpu_type(self.device.type) or self.device.type == "xpu"
        self.low_vram = self.shared or (gpu and os.environ.get("ACEMUSIC_LOW_VRAM") == "1")
        self.park_encoders = self.low_vram or (gpu and os.environ.get("ACEMUSIC_PARK_ENCODERS") == "1")
        kernels = load_kernels(self.device)
        self.gdn_backend = kernel_name(kernels[1])
        self.conv_backend = kernel_name(kernels[0]) if kernels[0] is not None else None
        self.text_cache = {"prompt": OrderedDict(), "lyric": OrderedDict()}

        if os.name == "nt":
            tensors = map_tensors(assets / "weights.safetensors")
        else:
            with safe_open(str(assets / "weights.safetensors"), framework="pt", device="cpu") as archive:
                tensors = {key: archive.get_tensor(key) for key in archive.keys()}
        merged = merge_flash_dit(tensors)
        if merged:
            log.info("DiT LoRA merged into {} layers", merged)

        def load_tower(prefix, norm, spec, *, bidirectional, host=False):
            # host=True keeps the weights where `tensors` has them (on Windows, the file mapping).
            place = (lambda tensor: tensor) if host else (lambda tensor: tensor.to(self.device))
            state = {
                key.removeprefix(prefix): place(tensors.pop(key)) for key in tuple(tensors) if key.startswith(prefix)
            }
            return Tower(
                spec,
                state,
                place(tensors.pop(norm)),
                self.device,
                bidirectional=bidirectional,
                kernels=kernels,
            )

        self.encoders = {}
        self._residents = {}
        # Every Linear of both encoders is stored at 4 bits by default (all of them; 8 bits
        # keeps ``mlp.down_proj`` wide), the token tables never quantized and always on the
        # host (encoder_quant.py).
        encoder_bits = encoder_quant.requested_bits() if encoder_quant.available() else 0
        pin_encoders = (
            self.park_encoders
            and not self.shared
            and os.environ.get("ACEMUSIC_PIN_ENCODERS", "1") == "1"
            and encoders_fit_pinned(tensors, take_turns=self.low_vram)
        )
        for name, prefix in (("prompt", "prompt_encoder"), ("lyric", "lyrics_encoder")):
            # Low-VRAM mode: the encoders (2.8 GiB) run once per song. Their host copy is the
            # read-only file mapping itself, so they take no anonymous RAM. On this 16 GB
            # laptop the WSL LM pushes anonymous copies to the pagefile, and the first
            # upload of a song then waited 4.3 s on page-ins. A visit uploads the tower and
            # dropping the device tensors parks it; nothing is ever downloaded.
            tower = load_tower(
                f"{prefix}.transformer.",
                f"{prefix}.norm.weight",
                config["text_tower"],
                bidirectional=False,
                host=self.park_encoders,
            )
            # The table stays on the host in every mode: it costs 485 MiB per encoder and a
            # song looks up a few hundred rows, so a lookup uploads those rows instead.
            embedding = nn.Embedding.from_pretrained(tensors.pop(f"{prefix}.embed_tokens.weight"))
            self.encoders[name] = (embedding, tower)
            if self.park_encoders:
                self._residents[name] = Resident(tower, self.device, pin=pin_encoders, slab=pin_encoders)
            if encoder_bits and not self.park_encoders:
                # Parking already frees the whole tower, and bitsandbytes modules do not move
                # between devices cleanly, so the two are never combined.
                replaced = encoder_quant.quantize(tower, encoder_bits)
                log.debug("{} encoder: {} Linear layers at {} bits", name, replaced, encoder_bits)
        self._on_before_encode = None
        self._on_after_encode = None

        backbone = load_tower(
            "model.transformer.",
            "model.final_norm.weight",
            config["tower"],
            bidirectional=True,
        )
        self.prompt_null = tensors.pop("prompt_null_emb").to(self.device)
        self.lyrics_null = tensors.pop("lyrics_null_emb").to(self.device)
        self.silence = tensors.pop("silence_latents")[0].to(self.device)
        state = {key.removeprefix("model."): value for key, value in tensors.items()}
        with torch.device("meta"):
            model = FlowText2Music(config["tower"]["hidden_size"], config["text_tower"]["hidden_size"], state)
        model.load_state_dict(state, strict=True, assign=True)
        model.transformer = backbone
        self.model = model.to(self.device).eval().requires_grad_(False)
        self.vocal_lora = None
        adapter_env = os.environ.get("ACEMUSIC_VOCAL_ADAPTER_DIR", "").strip()
        if adapter_env and Path(adapter_env).exists():
            log.warning(
                "ACEMUSIC_VOCAL_ADAPTER_DIR ({}) ignored: in-DiT vocal adapter is not enabled in this release",
                adapter_env,
            )
        # TorchInductor only with ACEMUSIC_COMPILE=1 (compiled.py): the audio decoder
        # compiles by default, but prompt, lyrics and window lengths differ from song to
        # song, so here each new sequence length would cost a compile of its own.
        self.forward = Compiled(self.model, "DiT", dynamic=True) if compiled.enabled(self.device) else self.model

    def load_vocal_adapter(self, adapter_dir: Path | str):
        """Placeholder hook for experimental in-DiT vocal conditioning adapters."""
        raise NotImplementedError(
            f"In-DiT vocal adapter loading ({adapter_dir}) is experimental and not included in this release; "
            "use post-generation RVC v2 stem conversion in acemusic.studio."
        )

    def set_vocal_lora_scale(self, scale: float) -> None:
        if self.vocal_lora is not None:
            self.vocal_lora.set_scale(float(scale))

    def resolve_vocal_reference(
        self,
        *,
        vocal_ref_safetensors: Path | str | None = None,
        vocal_adapter_dir: Path | str | None = None,
        lora_scale: float = 1.0,
    ) -> torch.Tensor | None:
        """Extract precomputed `[1, V, D]` `vocal_ref_tokens` if supplied in `vocal_ref.safetensors`."""
        if vocal_adapter_dir:
            ad_p = str(vocal_adapter_dir)
            if getattr(self, "_loaded_vocal_adapter_dir", None) != ad_p and Path(ad_p).exists():
                self.load_vocal_adapter(ad_p)
                self._loaded_vocal_adapter_dir = ad_p
        self.set_vocal_lora_scale(float(lora_scale))
        if not vocal_ref_safetensors or not Path(vocal_ref_safetensors).is_file():
            return None
        from safetensors.torch import load_file

        vsf = load_file(str(vocal_ref_safetensors), device="cpu")
        if "vocal_ref_tokens" in vsf:
            return vsf["vocal_ref_tokens"].to(self.device)
        if "clean_waveform_48k" in vsf and hasattr(self.model, "vocal_ref_encoder"):
            venc = self.model.vocal_ref_encoder
            if callable(venc) and hasattr(venc, "num_tokens"):
                with torch.no_grad():
                    return venc([vsf["clean_waveform_48k"].to(self.device)])
        return None

    def _park(self, name, device):
        """Move one text encoder between the GPU and host memory (low-VRAM mode)."""
        is_cpu = torch.device(device).type == "cpu"
        resident = self._residents.get(name)
        if resident is not None:
            resident.leave() if is_cpu else resident.enter()
        else:
            for module in self.encoders[name]:
                module.to(device)
        if is_cpu:
            if is_gpu_type(self.device.type) or self.device.type == "xpu":
                gpu_api(self.device.type).empty_cache()
            if self.shared:
                hosts = (
                    [host for _, _, host, _ in resident.slots]
                    if resident is not None
                    and not getattr(resident, "pinned", False)
                    and not getattr(resident, "slab_backed", False)
                    else []
                )
                release_pages(hosts + [self.encoders[name][0].weight])

    def prefetch_condition(self):
        """Start paging the parked encoder towers in from their file mapping (low-VRAM mode).

        The coordinator calls this when a song starts, so the page-ins overlap the plan stage instead
        of delaying the first upload, which needs them right after the plan stage ends. It returns at
        once; a background thread reads the pages.
        """
        pageable_residents = [
            resident
            for resident in self._residents.values()
            if not getattr(resident, "pinned", False) and not getattr(resident, "slab_backed", False)
        ]
        ranges = [
            (host.data_ptr(), host.numel() * host.element_size())
            for resident in pageable_residents
            for _, _, host, _ in resident.slots
            if host.device.type == "cpu"
        ]
        if not ranges:
            return {"prefetch": False}
        thread = getattr(self, "_prefetching", None)
        if thread is not None and thread.is_alive():
            return {"prefetch": "running"}

        def read_pages():
            if os.name == "nt":
                # One prefetch request lets Windows issue large reads; touching then waits.
                import ctypes

                class Range(ctypes.Structure):
                    _fields_ = [("address", ctypes.c_void_p), ("size", ctypes.c_size_t)]

                entries = (Range * len(ranges))(*ranges)
                kernel32 = ctypes.WinDLL("kernel32")
                kernel32.GetCurrentProcess.restype = ctypes.c_void_p
                kernel32.PrefetchVirtualMemory.argtypes = [
                    ctypes.c_void_p,
                    ctypes.c_size_t,
                    ctypes.c_void_p,
                    ctypes.c_ulong,
                ]
                kernel32.PrefetchVirtualMemory(kernel32.GetCurrentProcess(), len(ranges), entries, 0)
            for resident in pageable_residents:
                for _, _, host, _ in resident.slots:
                    if host.device.type == "cpu":
                        flat = host.view(-1)
                        flat[:: max(1, 4096 // flat.element_size())].sum()

        self._prefetching = threading.Thread(target=read_pages, name="encoder-prefetch", daemon=True)
        self._prefetching.start()
        return {"prefetch": True, "bytes": sum(size for _, size in ranges)}

    def _sync(self):
        if is_gpu_type(self.device.type) or self.device.type == "xpu":
            gpu_api(self.device.type).synchronize(self.device)
        elif self.device.type == "mps":
            torch.mps.synchronize()

    def _conditions(self, request):
        """Tokenize and encode caption and lyrics with their respective causal towers."""
        texts = format_condition(Condition(**request))
        hidden = []
        hits = {}
        home = None
        encode_token = None
        entered_encode = False
        was_on = False
        need_encode = any(text not in self.text_cache[name] for name, text in zip(("prompt", "lyric"), texts))
        on_before = getattr(self, "_on_before_encode", None)
        on_after = getattr(self, "_on_after_encode", None)
        if (on_before is None) != (on_after is None):
            raise ValueError("_on_before_encode and _on_after_encode must be configured as a pair")
        model_resident = None
        if on_before is None:
            res_ref = getattr(self.model, "_acemusic_resident", None)
            if isinstance(res_ref, weakref.ref):
                model_resident = res_ref()
            elif res_ref is not None:
                model_resident = res_ref
        if self.low_vram and not self.shared and need_encode:
            # An encoder takes the room of the DiT while it runs, then gives it back. Not on an
            # integrated GPU, where the DiT's host copy would be a second copy in the same RAM.
            if on_before is not None:
                encode_token = on_before()
                entered_encode = True
            elif model_resident is not None:
                was_on = model_resident.on_device
                model_resident.leave()
                if was_on and (is_gpu_type(self.device.type) or self.device.type == "xpu"):
                    gpu_api(self.device.type).empty_cache()
            else:
                home = next(self.model.parameters()).device
                self.model.to("cpu")
        # ACEMUSIC_PROFILE_CONDITION=1 synchronizes between phases to time them.
        profile = os.environ.get("ACEMUSIC_PROFILE_CONDITION") == "1"
        phases = self.condition_phases = {}

        def mark(label, began):
            if profile:
                self._sync()
                phases[label] = round(perf_counter() - began, 4)
            return perf_counter()

        unlimited_text = os.environ.get("ACEMUSIC_UNLIMITED_TEXT") == "1"
        try:
            for name, text, limit in zip(("prompt", "lyric"), texts, (512, 2048)):
                cache = self.text_cache[name]
                hits[name] = text in cache
                if not hits[name]:
                    began = perf_counter()
                    embed, tower = self.encoders[name]
                    tok_kwargs = (
                        dict(add_special_tokens=False, truncation=False, return_tensors="pt")
                        if unlimited_text
                        else dict(add_special_tokens=False, truncation=True, max_length=limit, return_tensors="pt")
                    )
                    ids = self.tokenizer(text, **tok_kwargs).input_ids.to(embed.weight.device)
                    began = mark(f"{name}_tokenize", began)
                    if profile and name in self._residents:
                        # Read one element per 4 KiB page of the host copy: page-in cost alone.
                        for _, _, host, _ in self._residents[name].slots:
                            flat = host.view(-1)
                            flat[:: max(1, 4096 // flat.element_size())].float().sum()
                        began = mark(f"{name}_pagein", began)
                    tokens = None
                    try:
                        if self.park_encoders:
                            self._park(name, self.device)
                        began = mark(f"{name}_upload", began)
                        tokens = embed(ids).to(self.device)
                        encoded = tower(tokens, tower.positions(ids.shape[1], tokens.dtype))
                        if not torch.isfinite(encoded).all():
                            # bitsandbytes' int8 path quantizes activations, and an activation large
                            # enough makes that GEMM return NaN without raising (encoder_quant.py).
                            raise RuntimeError(
                                f"The {name} encoder produced a non-finite condition with "
                                f"ACEMUSIC_ENCODER_BITS={encoder_quant.requested_bits()}; "
                                f"set it to 4 (the default) or 0 to keep the encoders in bfloat16"
                            )
                        cache[text] = encoded
                        began = mark(f"{name}_encode", began)
                    finally:
                        if self.park_encoders:
                            if tokens is not None:
                                del tokens
                            self._park(name, torch.device("cpu"))
                            mark(f"{name}_park", began)
                    if len(cache) > 8:
                        cache.popitem(last=False)
                cache.move_to_end(text)
                hidden.append(cache[text])
        finally:
            if entered_encode:
                on_after(encode_token)
            elif model_resident is not None:
                if was_on:
                    model_resident.enter()
            elif home is not None:
                self.model.to(home)
        return hidden, hits

    @torch.inference_mode()
    def prepare_condition(self, condition):
        """Warm the two encoders before the first music-token window arrives."""
        started = perf_counter()
        _, hits = self._conditions(condition)
        self._sync()
        finished = perf_counter()
        result = {"seconds": finished - started, "finished_at": finished, "cache_hits": hits}
        if self.condition_phases:
            result["phases"] = self.condition_phases
        return result

    @torch.inference_mode()
    def generate(
        self,
        music_tokens,
        condition,
        reference,
        *,
        seed=None,
        redo=0,
        steps=16,
        scale=1.0,
        sampler=DEFAULT_SAMPLER,
        full_context=False,
        noise=None,
        shift=None,
        frame_offset=0,
        inpaint_mask=None,
        context_latents=None,
        beat_latents=None,
        beat_gate=None,
        beat_strength=0.55,
        vocal_ref_h=None,
        vocal_scale=1.15,
        soft_music_h=None,
        soft_music_alpha=0.0,
        skip_final_sync=False,
    ):
        """Denoise a single music-token sequence. Session steps count solver intervals."""
        started = perf_counter()
        device = self.device
        frames = len(music_tokens)
        reference = torch.as_tensor(reference, device=device, dtype=torch.float32)
        if reference.ndim != 2 or reference.shape[1] != 128 or not 0 <= redo <= len(reference) < frames:
            raise ValueError("Invalid reference or overlap for DiT generation")
        if not full_context and frames > WINDOW_FRAMES:
            raise ValueError("music-token input exceeds one streaming window")
        if not 1.0 <= float(scale) <= 20.0:
            raise ValueError("DiT guidance scale must be between 1 and 20")
        scale = float(scale)
        (prompt, lyric), hits = self._conditions(condition)
        self._sync()
        condition_seconds = perf_counter() - started

        # The full-song recipe repeats the final token and inserts one silence row for odd lengths.
        padded = frames + (frames % 2 if full_context else 0)
        source = self.silence.repeat(math.ceil(padded / len(self.silence)), 1)[:padded]
        codes = torch.as_tensor(music_tokens, dtype=torch.long, device=device)
        codes = torch.cat((codes, codes[-1:].expand(padded - frames)))
        offset = max(0, int(frame_offset)) if not full_context else 0
        if noise is None:
            rows = frames if full_context else WINDOW_FRAMES
            if seed is None:
                noise = torch.randn((rows, 128), device=device)[:frames]
            else:
                noise = seeded_noise(offset + rows, seed).to(device)[offset : offset + frames]
        else:
            noise = torch.as_tensor(noise, dtype=torch.float32, device=device)
            if not full_context and noise.shape == (WINDOW_FRAMES, 128):
                noise = noise[:frames]
            if noise.shape != (frames, 128):
                raise ValueError("Expected one row of noise per music-token frame")
        initial = torch.cat((noise, source[frames:]))
        mask = torch.arange(padded, device=device) < frames
        locked = len(reference) - redo
        if inpaint_mask is not None and context_latents is not None:
            gen_mask_f = torch.as_tensor(inpaint_mask, dtype=torch.bool, device=device)[:frames]
            ctx_lat = torch.as_tensor(context_latents, dtype=torch.float32, device=device)[:frames]
            gen_mask = torch.cat((gen_mask_f, torch.zeros(padded - frames, dtype=torch.bool, device=device)))
            source = source.clone()
            source[:frames] = torch.where(gen_mask_f[:, None], source[:frames], ctx_lat.to(source.dtype))
            clean_anchor = source.float().clone()
            clean_anchor[:frames] = ctx_lat
            chunk_mask = gen_mask.long()
            valid = gen_mask[:, None].float()
        elif locked > 0 and redo == 0 and os.environ.get("ACEMUSIC_CLEAN_RETAKE") == "1":
            gen_mask = mask.clone()
            gen_mask[:locked] = False
            source = source.clone()
            source[:locked] = reference[:locked].to(source.dtype)
            clean_anchor = source.float().clone()
            clean_anchor[:locked] = reference[:locked]
            chunk_mask = gen_mask.long()
            valid = gen_mask[:, None].float()
        else:
            gen_mask = mask
            clean_anchor = None
            chunk_mask = mask.long()
            valid = mask[:, None].float()

        beat_lat_t = None
        beat_gate_t = None
        if beat_latents is not None and beat_gate is not None:
            bl = torch.as_tensor(beat_latents, dtype=torch.float32, device=device)[:frames]
            bg = torch.as_tensor(beat_gate, dtype=torch.float32, device=device)[:frames]
            if bg.ndim == 1:
                bg = bg[:, None]
            beat_lat_t = torch.cat((bl, source[frames:].float()), dim=0)
            beat_gate_t = torch.cat((bg, torch.zeros((padded - frames, 1), dtype=torch.float32, device=device)), dim=0)

        soft_music_t = None
        eff_soft_alpha = float(soft_music_alpha)
        if soft_music_h is not None and eff_soft_alpha > 0.0:
            sm = torch.as_tensor(soft_music_h, dtype=prompt.dtype, device=device)
            if sm.ndim == 3:
                sm = sm[0]
            sm = sm[:frames]
            if padded > frames:
                sm = torch.cat((sm, sm[-1:].expand(padded - frames, -1)), dim=0)
            soft_music_t = sm

        v_cond_tok = None
        v_null_tok = None
        v_count = 1
        if vocal_ref_h is not None:
            vh = torch.as_tensor(vocal_ref_h, dtype=prompt.dtype, device=device)
            if vh.ndim == 2:
                vh = vh.unsqueeze(0)
            v_cond_tok = vh
            v_count = int(vh.shape[1])
            null_base = self.model.vocal_ref_encoder.null_token.to(device=device, dtype=prompt.dtype)
            v_null_tok = (
                null_base[:, :1, :].expand(1, v_count, -1).contiguous()
                if null_base.shape[1] != v_count
                else null_base.contiguous()
            )

        p_null = self.prompt_null.to(device=device, dtype=prompt.dtype).expand(prompt.shape) if scale > 1.0 else None
        l_null = self.lyrics_null.to(device=device, dtype=lyric.dtype).expand(lyric.shape) if scale > 1.0 else None
        apg_mom = torch.zeros((padded, 128), device=device, dtype=torch.float32)
        opts = self.settings
        actual_nfe = 0

        from ...lm.contract import is_instrumental_lyric

        use_erg = os.environ.get("ACEMUSIC_DIT_ERG", "0") == "1"
        erg_tau = float(os.environ.get("ACEMUSIC_ERG_TAU", "0.35"))
        apg_w_high = float(os.environ.get("ACEMUSIC_APG_W_HIGH", "1.0"))
        has_real_lyrics = not is_instrumental_lyric(condition.get("lyrics", ""))
        use_dual_cfg = has_real_lyrics and (os.environ.get("ACEMUSIC_DUAL_CFG", "1") == "1")
        erg_layers = [
            self.model.transformer.layers[idx].self_attn
            for idx in (11, 15, 19)
            if idx < len(self.model.transformer.layers) and hasattr(self.model.transformer.layers[idx], "self_attn")
        ]

        cond_prepared = self.model.prepare_window(source, chunk_mask, codes, prompt, lyric) if soft_music_t is None else None

        def _call_single(val, src, cmask, cds, tm, prm, lyr):
            if soft_music_t is not None:
                return self.model(
                    val,
                    src,
                    cmask,
                    cds,
                    tm,
                    prm,
                    lyr,
                    soft_music_h=soft_music_t,
                    soft_music_alpha=eff_soft_alpha,
                ).float()
            prep = cond_prepared if (prm is prompt and lyr is lyric) else None
            return self.forward(val, src, cmask, cds, tm, prm, lyr, prepared=prep).float()

        def _forward_uncond_erg(val, src, cmask, cds, tm, prm, lyr):
            if not use_erg or not erg_layers:
                return _call_single(val, src, cmask, cds, tm, prm, lyr)
            orig_scales = [attn.scaling for attn in erg_layers]
            try:
                for attn in erg_layers:
                    attn.scaling = attn.scaling * erg_tau
                return _call_single(val, src, cmask, cds, tm, prm, lyr)
            finally:
                for attn, sc in zip(erg_layers, orig_scales):
                    attn.scaling = sc

        def velocity(x0, eps, raw_t):
            """State-pair callback with Clean-Context M3 Inpaint + Dual/Triple Orthogonalized APG + ERG."""
            nonlocal apg_mom, actual_nfe
            state = (1.0 - raw_t) * x0 + raw_t * eps
            if clean_anchor is not None:
                value = torch.where(gen_mask[:, None], state, clean_anchor)
            else:
                if locked:
                    state[:locked] = (1.0 - raw_t) * reference[:locked] + raw_t * noise[:locked]
                value = torch.where(mask[:, None], state, source.float())
            time = torch.tensor([raw_t], device=device)

            if v_cond_tok is not None:
                if scale > 1.0 and 0.10 < raw_t < 0.86:
                    if has_real_lyrics:
                        erg_vec = (
                            torch.tensor([erg_tau, 1.0, 1.0, 1.0], device=device, dtype=torch.float32)
                            if (use_erg and erg_layers)
                            else None
                        )
                        vel_4 = self.model.forward_batched(
                            value,
                            source,
                            chunk_mask,
                            codes,
                            time,
                            [p_null, prompt, prompt, prompt],
                            [l_null, l_null, l_null, lyric],
                            vocal_ref_tokens=[v_null_tok, v_null_tok, v_cond_tok, v_cond_tok],
                            num_vocal_tokens=v_count,
                            soft_music_h=soft_music_t,
                            soft_music_alpha=eff_soft_alpha,
                            erg_scale=erg_vec,
                        )
                        uncond_v, style_v, style_vocal_v, cond_v = vel_4[0], vel_4[1], vel_4[2], vel_4[3]
                        actual_nfe += 4
                    else:
                        erg_vec = (
                            torch.tensor([erg_tau, 1.0, 1.0], device=device, dtype=torch.float32)
                            if (use_erg and erg_layers)
                            else None
                        )
                        vel_3 = self.model.forward_batched(
                            value,
                            source,
                            chunk_mask,
                            codes,
                            time,
                            [p_null, prompt, prompt],
                            [l_null, l_null, l_null],
                            vocal_ref_tokens=[v_null_tok, v_null_tok, v_cond_tok],
                            num_vocal_tokens=v_count,
                            soft_music_h=soft_music_t,
                            soft_music_alpha=eff_soft_alpha,
                            erg_scale=erg_vec,
                        )
                        uncond_v, style_v, style_vocal_v = vel_3[0], vel_3[1], vel_3[2]
                        cond_v = style_vocal_v
                        actual_nfe += 3

                    is_half = bool(getattr(velocity, "is_midpoint", False))
                    out_v, new_mom = _triple_orth_apg_x0(
                        value,
                        cond_v,
                        style_vocal_v,
                        style_v,
                        uncond_v,
                        raw_t,
                        apg_mom,
                        valid,
                        opts.get("apg_momentum", -0.75),
                        opts.get("apg_eta", 0.0),
                        scale,
                        vocal_scale=float(vocal_scale),
                        w_high=1.0 if is_half else apg_w_high,
                    )
                    if not is_half:
                        apg_mom = new_mom
                else:
                    cond_v = self.model(
                        value,
                        source,
                        chunk_mask,
                        codes,
                        time,
                        prompt,
                        lyric,
                        vocal_ref_tokens=v_cond_tok,
                        num_vocal_tokens=v_count,
                        soft_music_h=soft_music_t,
                        soft_music_alpha=eff_soft_alpha,
                    ).float()
                    actual_nfe += 1
                    out_v = cond_v * valid
            else:
                cond_v = _call_single(value, source, chunk_mask, codes, time, prompt, lyric)
                actual_nfe += 1
                if scale > 1.0 and 0.10 < raw_t < 0.86:
                    uncond_v = _forward_uncond_erg(value, source, chunk_mask, codes, time, p_null, l_null)
                    actual_nfe += 1
                    style_v = None
                    if use_dual_cfg:
                        style_v = _call_single(value, source, chunk_mask, codes, time, prompt, l_null)
                        actual_nfe += 1
                    is_half = bool(getattr(velocity, "is_midpoint", False))
                    out_v, new_mom = _dual_orth_apg_x0(
                        value,
                        cond_v,
                        style_v,
                        uncond_v,
                        raw_t,
                        apg_mom,
                        valid,
                        opts.get("apg_momentum", -0.75),
                        opts.get("apg_eta", 0.0),
                        scale,
                        w_high=1.0 if is_half else apg_w_high,
                    )
                    if not is_half:
                        apg_mom = new_mom
                else:
                    out_v = cond_v * valid

            if beat_lat_t is not None and 0.35 <= raw_t <= 0.92:
                g_t = float(beat_strength) * beat_gate_t
                x0_hat = value - raw_t * out_v
                x0_locked = (1.0 - g_t) * x0_hat + g_t * beat_lat_t
                out_v = ((value - x0_locked) / max(raw_t, 1e-5)) * valid
            return out_v

        solver_steps = evaluations(sampler, steps)
        native_sampler = "euler" if sampler in ("euler16", "euler50") else sampler
        eff_shift = float(shift) if shift is not None else float(opts["shift"])

        prev_lora_scale = None
        prev_active_v = None
        if v_cond_tok is None and self.vocal_lora is not None:
            # Preserve stock DiT output when no vocal_ref_h is supplied
            prev_lora_scale = float(self.vocal_lora.lora_scale)
            self.vocal_lora.set_scale(0.0)
            if hasattr(self.model.vocal_ref_encoder, "active_num_tokens"):
                prev_active_v = int(self.model.vocal_ref_encoder.active_num_tokens)
                self.model.vocal_ref_encoder.active_num_tokens = 1
        try:
            result = flow_sample(native_sampler, velocity, initial, solver_steps, eff_shift)[:frames]
        finally:
            if prev_lora_scale is not None and self.vocal_lora is not None:
                self.vocal_lora.set_scale(prev_lora_scale)
            if prev_active_v is not None:
                self.model.vocal_ref_encoder.active_num_tokens = prev_active_v
        if clean_anchor is not None:
            result = torch.where(gen_mask[:frames, None], result, clean_anchor[:frames])
        else:
            result[:locked] = reference[:locked]
            if redo:
                blend = torch.linspace(0, 1, redo, device=device)[:, None]
                if os.environ.get("ACEMUSIC_SLERP_OVERLAP") == "1":
                    result[locked : len(reference)] = _slerp(reference[locked:], result[locked : len(reference)], blend)
                else:
                    result[locked : len(reference)] = torch.lerp(reference[locked:], result[locked : len(reference)], blend)
        if not skip_final_sync:
            self._sync()
        return result, {
            "frames": frames,
            "model_frames": padded,
            "steps": steps,
            "nfe": actual_nfe or solver_steps,
            "sampler": sampler,
            "condition_cache_hit": all(hits.values()),
            "condition_seconds": condition_seconds,
            "seconds": perf_counter() - started,
            "gdn_backend": self.gdn_backend,
            "conv_backend": self.conv_backend,
            "shift": eff_shift,
            "guidance": ("triple_apg_x0" if v_cond_tok is not None else "apg_x0") if scale > 1.0 else "none",
            "cfg_scale": scale,
        }
