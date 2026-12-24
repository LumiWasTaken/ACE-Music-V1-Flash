# Notice of Modification: Modified from upstream ACE-Music/ACE-Music-V1-Flash for ACE-Music-Studio (2026).
"""Run the PyTorch DiT and spectral decoder for the music session coordinator."""

import argparse
import os
from pathlib import Path
import sys

from ...host.accelerator import enable_gpu_compatibility, gpu_api, is_gpu_type
from ...host.loading import model_load, report_model_loads
from ...host.encoding import utf8_streams
from ...host.logging_setup import configure, get_logger
from ..audio import audio_handler, serve_requests

# Moore Threads: load the compatibility layer before ``serve`` imports torch, so the audio
# models land on the MUSA device. This process never imports vLLM, so nothing else would.
enable_gpu_compatibility()

log = get_logger("audio/pytorch")


def select_device(name):
    """Use the PyTorch CUDA API for CUDA and ROCm, MUSA on Moore Threads, or Metal on Apple."""
    import torch

    if name:
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch, "musa") and torch.musa.is_available():
        return torch.device("musa")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def take_turns(dit, decoder, device):
    """Low-VRAM mode: only one of the DiT and the audio decoder is on the GPU at a time.

    The two models alternate for every window, so each waits in host memory while the
    other runs. PCM leaves the GPU chunk by chunk. On NVIDIA, the capped allocator
    can reuse the freed blocks until this request ends.
    """
    import torch

    from .residency import PinnedBudget, Resident

    # Both upload for every window, so they are pinned whatever the budget: it only decides
    # whether the text encoders are pinned as well (dit.encoders_fit_pinned).
    always = PinnedBudget(sys.maxsize)
    dit_weights = Resident(dit.model, device, budget=always)
    decoder_weights = Resident(decoder.model, device, budget=always)
    # Until its first window the DiT waits in host memory, like the text encoders.
    dit_weights.leave()
    gpu_api(device.type).empty_cache()

    class Dit:
        @staticmethod
        def prefetch_condition():
            return dit.prefetch_condition()

        @staticmethod
        def prepare_condition(condition):
            # The text encoders visit next; the DiT's own copy must be the one in host memory.
            dit_weights.leave()
            return dit.prepare_condition(condition)

        @staticmethod
        def generate(*args, **kwargs):
            decoder_weights.leave()
            gpu_api(device.type).empty_cache()
            dit_weights.enter()
            try:
                return dit.generate(*args, **kwargs)
            finally:
                gpu_api(device.type).empty_cache()

    class Decoder:
        @staticmethod
        def iter_pcm(latent, *, start_sample=0):
            dit_weights.leave()
            gpu_api(device.type).empty_cache()
            decoder_weights.enter()
            # ROCm also uses the "cuda" device type. Preserve its per-chunk release.
            reuse = device.type == "cuda" and torch.version.cuda is not None and torch.version.hip is None
            try:
                for piece in decoder.iter_pcm(latent, start_sample=start_sample):
                    piece = piece.float().cpu()
                    if not reuse:
                        gpu_api(device.type).empty_cache()
                    yield piece
            finally:
                # A first-packet request can close the generator after just one yield.
                if reuse:
                    gpu_api(device.type).empty_cache()

        @classmethod
        def decode(cls, latent, *, start_sample=0, enable_refiner=None):
            pieces = list(cls.iter_pcm(latent, start_sample=start_sample))
            audio = torch.cat(pieces) if pieces else torch.empty((0, 2))
            if getattr(decoder, "refiner", None) is not None and enable_refiner is not False and len(audio) >= 4096:
                refined = decoder.refiner.refine_waveform(
                    audio.T.contiguous().to(device), chunk_stft_frames=512, use_cpu_pocketfft=decoder.cpu_istft
                )
                return refined.T.contiguous().float().cpu()
            return audio

    return Dit, Decoder


_index_override = None


def index_on_cpu():
    """Work around an Intel iGPU driver bug: run advanced indexing on the CPU.

    On an Arc integrated GPU (seen with PyTorch 2.15 XPU and driver 32.0.101.6556),
    ``tensor[index]``, ``tensor[mask]`` and ``tensor[mask] = values`` (aten::index,
    aten::_index_put_impl_) trip a device assertion even for valid indices: the driver prints
    AssertHandler::printMessage, then either the queue fails with UR_RESULT_ERROR_OUT_OF_RESOURCES
    or the process crashes in ze_intel_gpu64.dll. index_select, gather, take, embedding lookups
    and assigning a scalar through an index work. On an integrated GPU the round trip is a copy
    within the same RAM. ACEMUSIC_XPU_INDEX_ON_CPU=0 turns this off.
    """
    global _index_override
    if _index_override is not None:
        return
    import torch

    def on_cpu(indices):
        return [None if index is None else index.cpu() for index in indices]

    def index(self, indices):
        return torch.ops.aten.index.Tensor(self.cpu(), on_cpu(indices)).to(self.device)

    def index_put_impl(self, indices, values, accumulate=False, unsafe=False):
        result = torch.ops.aten.index_put.default(self.cpu(), on_cpu(indices), values.cpu(), accumulate)
        return self.copy_(result)

    library = torch.library.Library("aten", "IMPL")
    library.impl("index.Tensor", index, "XPU")
    library.impl("_index_put_impl_", index_put_impl, "XPU")
    _index_override = library  # the overrides last as long as this object


def return_cache(dit, decoder, device):
    """Integrated GPU: return the allocator's cached blocks after every DiT window and decode.

    PyTorch keeps freed device memory for reuse. On an integrated GPU that memory is system
    RAM the rest of the computer cannot use while PyTorch holds it, so the cache is emptied
    once each step is done, and the step's memory use is logged. Every other attribute
    passes through to the models unchanged.
    """
    import torch

    accelerator = gpu_api(device.type)
    gib = 2**30

    def release(step):
        log.info(
            "{} done on {}: {:.2f} GiB in use, peak {:.2f} GiB, {:.2f} GiB held by the allocator, returned",
            step,
            device,
            accelerator.memory_allocated(device) / gib,
            accelerator.max_memory_allocated(device) / gib,
            accelerator.memory_reserved(device) / gib,
        )
        accelerator.empty_cache()

    class Dit:
        def __getattr__(self, name):
            return getattr(dit, name)

        def generate(self, *args, **kwargs):
            result = dit.generate(*args, **kwargs)
            release("DiT window")
            return result

    class Decoder:
        def __getattr__(self, name):
            return getattr(decoder, name)

        def iter_pcm(self, latent, *, start_sample=0):
            # Not after each chunk: the next chunk needs the same memory again. Returning it
            # in between cost 0.5 to 1.2 s per chunk and did not lower the song's peak in
            # system RAM.
            yield from decoder.iter_pcm(latent, start_sample=start_sample)
            release("decode")

        def decode(self, latent, *, start_sample=0, enable_refiner=None):
            audio = decoder.decode(latent, start_sample=start_sample, enable_refiner=enable_refiner)
            release("decode")
            return audio

    return Dit(), Decoder()


def _configure_allocator():
    """Opt-in expandable CUDA allocator segments for the audio worker (prevents FP32 decoder slab fragmentation)."""
    if os.environ.get("ACEMUSIC_AUDIO_EXPANDABLE_SEGMENTS") == "1" and not os.environ.get("PYTORCH_ALLOC_CONF"):
        os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"


def audio_classes(device):
    """Select the DiT and audio decoder classes for ``device``."""
    from .audio_decoder import AceMusicFlashAudioDecoder
    from .dit import AceMusicFlashDiT

    if device.type == "musa" and os.environ.get("ACEMUSIC_MUSA_AUDIO_OPT", "1") != "0":
        try:
            from . import musa

            if musa.available():
                return musa.audio_classes()
        except ImportError:
            pass
    return AceMusicFlashDiT, AceMusicFlashAudioDecoder


def serve(args):
    """Load both models once. Keep model diagnostics off the JSON reply stream."""
    output = sys.stdout
    sys.stdout = sys.stderr
    # Loader events and replies are read as UTF-8 whatever the machine's code page is.
    utf8_streams(output, sys.stderr)
    configure("audio/pytorch")
    _configure_allocator()
    import torch

    from . import hissyfilter
    from .dit import shared_memory

    device = select_device(args.device)
    dit_cls, decoder_cls = audio_classes(device)
    gpu = is_gpu_type(device.type) or device.type == "xpu"
    log.info(
        "PyTorch audio worker on {}{}",
        device,
        f" ({gpu_api(device.type).get_device_name(device)})" if gpu else "",
    )
    if device.type == "xpu" and os.environ.get("ACEMUSIC_XPU_INDEX_ON_CPU", "1") != "0":
        index_on_cpu()
        log.info("tensor[index] lookups run on the CPU to work around an Intel iGPU driver bug")
    # On an integrated GPU, taking turns would keep a pinned host copy of both models in the
    # same RAM the GPU allocates from: one copy of each stays on the device instead.
    shared = shared_memory(device)
    low_vram = gpu and os.environ.get("ACEMUSIC_LOW_VRAM") == "1" and not shared
    if shared:
        log.info(
            "integrated GPU: its memory is system RAM, so the weights stay on {} with no host copy, "
            "the text encoders wait in their file mapping, and freed memory is returned after each step",
            device,
        )
    if low_vram:
        log.info("low-VRAM mode: the DiT and decoder take turns on {}", device)
        # One decoder chunk needs about 1.2 GiB of activations in float16, but the caching
        # allocator reserves several times that unless it is capped. Under the cap it frees
        # cached blocks before asking for more.
        budget = float(os.environ.get("ACEMUSIC_AUDIO_VRAM_GIB", "4")) * 2**30
        total = gpu_api(device.type).get_device_properties(device).total_memory
        gpu_api(device.type).set_per_process_memory_fraction(min(1.0, budget / total), device.index or 0)

    def synchronize():
        # Include device uploads in loader timing, even on asynchronous backends.
        if is_gpu_type(device.type) or device.type == "xpu":
            gpu_api(device.type).synchronize(device)
        elif device.type == "mps":
            torch.mps.synchronize()

    with report_model_loads(output, "pytorch"):
        with model_load("DiT", args.dit):
            dit = dit_cls(args.dit, device=device)
            synchronize()
        with model_load("Audio decoder", args.decoder):
            decoder = decoder_cls(args.decoder, device=device)
            synchronize()
    if low_vram:
        dit, decoder = take_turns(dit, decoder, device)
    elif shared:
        accelerator = gpu_api(device.type)
        log.info(
            "models loaded: {:.2f} GiB on {} ({:.2f} GiB held by the allocator)",
            accelerator.memory_allocated(device) / 2**30,
            device,
            accelerator.memory_reserved(device) / 2**30,
        )
        dit, decoder = return_cache(dit, decoder, device)

    handle = torch.inference_mode()(
        audio_handler(
            dit,
            decoder,
            backend="pytorch",
            to_array=lambda values: torch.from_numpy(values).to(device),
            to_numpy=lambda values: torch.as_tensor(values).float().cpu().numpy(),
            post_filter=hissyfilter.loader(args.hissyfilter, device) if args.hissyfilter else None,
        )
    )
    ready = {"ready": "audio", "backend": "pytorch", "device": str(device)}
    serve_requests(output, ready, handle)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dit", type=Path, required=True)
    parser.add_argument("--decoder", type=Path, required=True)
    parser.add_argument("--hissyfilter", type=Path, help="weights of the optional filter after the decoder")
    parser.add_argument("--device", help="PyTorch audio device, for example cuda, mps or cpu")
    serve(parser.parse_args())


if __name__ == "__main__":
    main()
