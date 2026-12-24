# Notice of Modification: Modified from upstream ACE-Music/ACE-Music-V1-Flash for ACE-Music-Studio (2026).
"""The resident audio worker: one request protocol for every backend.

A backend supplies its two models and the conversion between NumPy arrays and its own
tensors. The requests, the files they read and write and the replies are the same everywhere:

- ``{"prefetch_condition": true}`` starts reading parked text-encoder weights into memory
  when a song begins, and replies at once;
- ``{"prepare_condition": condition}`` encodes the text condition ahead of the first window;
- ``{"music_tokens": ..., "condition": ..., "reference": path, "out": path, ...}`` runs the DiT and saves
  the latent;
- ``{"latent": path, "out": path, ...}`` runs the audio decoder and saves stereo PCM.
"""

from collections import OrderedDict
import inspect
import json
import sys
from time import perf_counter
import traceback

import numpy as np

from ..solver import DEFAULT_SAMPLER, default_steps
from ..host.encoding import utf8_streams
from ..host.loading import WarmupTimer
from ..host.logging_setup import configure, get_logger
from ..timeline import SAMPLE_RATE, SAMPLES_PER_FRAME
from .audio_ipc import ShmWorkerClient, fused_supported, shm_supported

log = get_logger("audio")

# Bounded per-worker cache for W0 latents reused between first-packet and full-window decode
# (covers concurrent multi-song groups without unbounded device memory retention).
MAX_CACHED_LATENTS = 8


def _accepts_keyword(fn, name: str) -> bool:
    try:
        return name in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False


def _make_device_event(backend: str):
    if backend != "pytorch":
        return None
    import torch

    if hasattr(torch, "musa") and torch.musa.is_available():
        return torch.musa.Event(enable_timing=True)
    if torch.cuda.is_available():
        return torch.cuda.Event(enable_timing=True)
    return None


def audio_handler(dit, decoder, *, backend, to_array, to_numpy, measure=None, post_filter=None):
    """Answer the coordinator's requests with ``dit`` and ``decoder``.

    ``to_array`` moves a NumPy array to the backend's device and ``to_numpy`` brings a result
    back. ``measure`` returns extra fields for every reply, such as the device's memory use.
    ``post_filter`` wraps the decoder for a request that asks for the Hissyfilter.
    """
    shm = ShmWorkerClient()
    cached_latents: OrderedDict = OrderedDict()
    has_skip_sync = _accepts_keyword(dit.generate, "skip_final_sync")
    has_prep_seed = _accepts_keyword(dit.prepare_condition, "seed")

    def decoder_for(request):
        """The decoder, with the Hissyfilter behind it when the song asks for one."""
        strength = request.get("hissyfilter")
        if not strength:
            return decoder
        if post_filter is None:
            raise ValueError("This audio backend has no Hissyfilter")
        return post_filter(decoder, strength)

    def store_latent(key, tensor):
        cached_latents[key] = tensor
        cached_latents.move_to_end(key)
        while len(cached_latents) > MAX_CACHED_LATENTS:
            cached_latents.popitem(last=False)

    def save_array(array, shm_spec, fallback_path):
        if shm_spec is not None:
            shape = shm.write(shm_spec, array)
            if shape is not None:
                return shape
        if fallback_path is None:
            raise ValueError("Shared-memory buffer too small and no fallback path was provided")
        np.save(fallback_path, array, allow_pickle=False)
        return None

    def load_reference(request):
        if "shm_ref" in request:
            return to_array(shm.read(request["shm_ref"]))
        return to_array(np.load(request["reference"], allow_pickle=False))

    def denoise(request):
        sampler = request.get("sampler", DEFAULT_SAMPLER)
        scale = request.get("cfg_scale")
        extra = {}
        if backend == "pytorch":
            if request.get("shift") is not None:
                extra["shift"] = request["shift"]
            if "frame_offset" in request:
                extra["frame_offset"] = int(request["frame_offset"])
            if request.get("inpaint_mask") is not None:
                extra["inpaint_mask"] = np.load(request["inpaint_mask"], allow_pickle=False)
            if request.get("context_latents") is not None:
                extra["context_latents"] = np.load(request["context_latents"], allow_pickle=False)
            if request.get("beat_latents") is not None:
                extra["beat_latents"] = np.load(request["beat_latents"], allow_pickle=False)
            if request.get("beat_gate") is not None:
                extra["beat_gate"] = np.load(request["beat_gate"], allow_pickle=False)
            if request.get("beat_strength") is not None:
                extra["beat_strength"] = float(request["beat_strength"])
            if hasattr(dit, "resolve_vocal_reference") and (
                request.get("vocal_ref_safetensors") or request.get("vocal_adapter_dir")
            ):
                v_h = dit.resolve_vocal_reference(
                    vocal_ref_safetensors=request.get("vocal_ref_safetensors"),
                    vocal_adapter_dir=request.get("vocal_adapter_dir"),
                    lora_scale=float(request["vocal_lora_scale"]) if request.get("vocal_lora_scale") is not None else 1.0,
                )
                if v_h is not None:
                    extra["vocal_ref_h"] = v_h
            if request.get("vocal_scale") is not None:
                extra["vocal_scale"] = float(request["vocal_scale"])
        fused_fp = bool(request.get("fused_first_piece"))
        fused_dec = bool(request.get("fused_decode"))
        use_skip_sync = (fused_fp or fused_dec) and has_skip_sync
        ev0 = _make_device_event(backend) if use_skip_sync else None
        ev1 = _make_device_event(backend) if use_skip_sync else None
        if ev0 is not None:
            ev0.record()
        t_dit = perf_counter()
        if use_skip_sync:
            extra["skip_final_sync"] = True
        latent, metrics = dit.generate(
            request["music_tokens"],
            request["condition"],
            load_reference(request),
            seed=request["seed"],
            redo=request["redo"],
            steps=request.get("steps") or default_steps(sampler),
            scale=1.0 if scale is None else scale,
            sampler=sampler,
            full_context=bool(request.get("full_context")),
            **extra,
        )
        if ev1 is not None:
            ev1.record()
        cache_key = request.get("cache_latent_key")
        if cache_key:
            store_latent(cache_key, latent)

        if fused_fp:
            dit_measured = measure() if measure is not None else None
            t_fp = perf_counter()
            audio = next(decoder_for(request).iter_pcm(latent, start_sample=0))
            stable_end = request.get("stable_pcm_end")
            if stable_end is not None:
                audio = audio[:stable_end]
            pcm = to_numpy(audio)
            fp_frames = len(pcm) // SAMPLES_PER_FRAME
            pcm_shape = save_array(pcm, request.get("shm_pcm"), request.get("out_pcm"))
            lat_shape = save_array(to_numpy(latent[:fp_frames]), request.get("shm_lat"), request.get("out"))
            t_end = perf_counter()
            if ev0 is not None and ev1 is not None:
                dit_s = ev0.elapsed_time(ev1) / 1000.0
                fp_s = max(0.0, (t_end - t_dit) - dit_s)
            else:
                dit_s = metrics.get("seconds", 0.0)
                fp_s = t_end - t_fp
            dit_reply = {**metrics, "seconds": dit_s, "backend": backend}
            if dit_measured is not None:
                dit_reply.update(dit_measured)
            fp_reply = {
                "samples": len(pcm),
                "seconds": fp_s,
                "pcm_start": 0,
                "codec_tail": 0,
                "backend": backend,
            }
            if pcm_shape is not None:
                fp_reply["pcm_shape"] = pcm_shape
            if lat_shape is not None:
                fp_reply["lat_shape"] = lat_shape
            log.debug(
                "DiT+first_piece: {} frames ({} padded), {} steps in {:.2f} s + {:.2f} s",
                dit_reply.get("frames", len(request["music_tokens"])),
                dit_reply.get("model_frames", "?"),
                dit_reply.get("steps", "?"),
                dit_s,
                fp_s,
            )
            return {"dit": dit_reply, "first_piece": fp_reply}

        if fused_dec:
            dit_measured = measure() if measure is not None else None
            t_dec = perf_counter()
            start = request.get("pcm_start", 0)
            dec = decoder_for(request)
            dec_kwargs = {"start_sample": start}
            if "enable_refiner" in request and _accepts_keyword(dec.decode, "enable_refiner"):
                dec_kwargs["enable_refiner"] = request.get("enable_refiner")
            audio = dec.decode(latent, **dec_kwargs)
            pcm = to_numpy(audio)
            pcm_shape = save_array(pcm, request.get("shm_pcm"), request.get("out_pcm"))
            lat_shape = save_array(to_numpy(latent), request.get("shm_lat"), request.get("out"))
            t_end = perf_counter()
            if ev0 is not None and ev1 is not None:
                dit_s = ev0.elapsed_time(ev1) / 1000.0
                dec_s = max(0.0, (t_end - t_dit) - dit_s)
            else:
                dit_s = metrics.get("seconds", 0.0)
                dec_s = t_end - t_dec
            dit_reply = {**metrics, "seconds": dit_s, "backend": backend}
            if dit_measured is not None:
                dit_reply.update(dit_measured)
            dec_reply = {
                "samples": len(pcm),
                "seconds": dec_s,
                "pcm_start": start,
                "codec_tail": 0,
                "backend": backend,
            }
            if pcm_shape is not None:
                dec_reply["pcm_shape"] = pcm_shape
            if lat_shape is not None:
                dec_reply["lat_shape"] = lat_shape
            log.debug(
                "DiT+decoder: {} frames, {} samples in {:.2f} s + {:.2f} s",
                dit_reply.get("frames", len(request["music_tokens"])),
                len(pcm),
                dit_s,
                dec_s,
            )
            return {"dit": dit_reply, "decoder": dec_reply}

        lat_shape = save_array(to_numpy(latent), request.get("shm_lat"), request.get("out"))
        # The coordinator reports each window; this detail stays in the audio log.
        log.debug(
            "DiT: {} frames ({} padded), {} steps, {} in {:.2f} s",
            metrics.get("frames", len(request["music_tokens"])),
            metrics.get("model_frames", "?"),
            metrics.get("steps", "?"),
            metrics.get("sampler", sampler),
            metrics.get("seconds", 0.0),
        )
        reply = {**metrics, "backend": backend}
        if lat_shape is not None:
            reply["lat_shape"] = lat_shape
        return reply

    def decode(request):
        started = perf_counter()
        use_key = request.get("use_cached_latent")
        latent = cached_latents.pop(use_key, None) if use_key else None
        if latent is None:
            if "shm_lat_in" in request:
                latent = to_array(shm.read(request["shm_lat_in"]))
            else:
                latent = to_array(np.load(request["latent"], allow_pickle=False))
        start = request.get("pcm_start", 0)
        dec = decoder_for(request)
        if request.get("first_piece"):
            # The first stable piece of a window, published while the rest is still decoding.
            audio = next(dec.iter_pcm(latent, start_sample=start))
        else:
            dec_kwargs = {"start_sample": start}
            if "enable_refiner" in request and _accepts_keyword(dec.decode, "enable_refiner"):
                dec_kwargs["enable_refiner"] = request.get("enable_refiner")
            audio = dec.decode(latent, **dec_kwargs)
        pcm = to_numpy(audio)
        pcm_shape = save_array(pcm, request.get("shm_pcm"), request.get("out"))
        lat_shape = None
        if request.get("shm_lat_out") is not None or request.get("out_latent") is not None:
            lat_shape = save_array(to_numpy(latent), request.get("shm_lat_out"), request.get("out_latent"))
        seconds = perf_counter() - started
        log.debug(
            "decoder: {} samples from sample {} in {:.2f} s ({:.1f}x realtime)",
            len(pcm),
            start,
            seconds,
            len(pcm) / SAMPLE_RATE / seconds if seconds > 0 else 0.0,
        )
        reply = {"samples": len(pcm), "seconds": seconds, "pcm_start": start, "codec_tail": 0, "backend": backend}
        if pcm_shape is not None:
            reply["pcm_shape"] = pcm_shape
        if lat_shape is not None:
            reply["lat_shape"] = lat_shape
        return reply

    def handle(request):
        if "drop_cached_latent" in request:
            cached_latents.pop(request["drop_cached_latent"], None)
            return {"dropped": True}
        if "prefetch_condition" in request:
            # Optional: backends without parked encoders have nothing to read ahead.
            prefetch = getattr(dit, "prefetch_condition", None)
            return prefetch() if prefetch is not None else {"prefetch": False}
        if "prepare_condition" in request:
            log.debug("encoding the text condition")
            seed = request.get("seed")
            if seed is not None and has_prep_seed:
                result = dit.prepare_condition(request["prepare_condition"], seed=seed)
            else:
                result = dit.prepare_condition(request["prepare_condition"])
            log.debug("condition encoded in {:.2f} s (cache {})", result.get("seconds", 0.0), result.get("cache_hits"))
            return result
        is_decode = "latent" in request or "use_cached_latent" in request or "shm_lat_in" in request
        result = decode(request) if is_decode else denoise(request)
        if measure is not None:
            measured = measure()
            if "dit" in result and ("decoder" in result or "first_piece" in result):
                result["decoder" if "decoder" in result else "first_piece"].update(measured)
            else:
                result.update(measured)
        return result

    handle.close = shm.close
    return handle


def serve_requests(output, ready, handle):
    """Publish readiness once and answer each coordinator request on the same stream."""
    # Replies carry paths and messages from any script; the parent reads UTF-8 everywhere.
    # ``output`` is named explicitly: a worker has already pointed sys.stdout at its stderr.
    utf8_streams(output, sys.stderr)
    configure(f"audio/{ready.get('backend', '?')}")
    ready = {"fused_audio": fused_supported(), "shm_ipc": shm_supported(), **ready}
    log.debug("audio worker ready: {}", ready)
    print(json.dumps(ready), file=output, flush=True)
    warmup_timer = WarmupTimer(output)
    try:
        for line in sys.stdin:
            if not line.strip():
                continue
            try:
                request = json.loads(line)
                component = (
                    "decoder"
                    if ("latent" in request or "use_cached_latent" in request or "shm_lat_in" in request)
                    else "dit"
                )
                with warmup_timer.measure(component, request.pop("_warmup", False)):
                    reply = {"result": handle(request)}
            except Exception as error:
                traceback.print_exc(file=sys.stderr)
                reply = {"error": str(error)}
            print(json.dumps(reply), file=output, flush=True)
    finally:
        close = getattr(handle, "close", None)
        if close is not None:
            close()
