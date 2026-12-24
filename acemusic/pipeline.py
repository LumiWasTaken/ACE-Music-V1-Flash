# Notice of Modification: Modified from upstream ACE-Music/ACE-Music-V1-Flash for ACE-Music-Studio (2026).
"""Run the language model and audio processes for a session, or for several sessions whose
language-model stages are decoded together, and publish each session's ordered events."""

import os
from pathlib import Path
from queue import Queue
from threading import Lock, Thread
from time import perf_counter
from uuid import uuid4

import numpy as np

from .backend.audio_ipc import ShmBufferPool, fused_supported, shm_supported
from .host.logging_setup import get_logger
from .process import Worker
from .quality_gate import measure_static_quality
from .session import Session
from .timeline import CODEC_TAIL, CONTEXT, FRAME_RATE, SAMPLE_RATE, SAMPLES_PER_FRAME, WINDOW_FRAMES

log = get_logger("pipeline")


def report_music(session, *, finished=False):
    state = session.state or {}
    count = len(state.get("music_tokens") or ())
    if count and not session.timeline.committed:
        seconds = (state.get("condition") or {}).get("duration_seconds") or session.options.get("duration")
        target = int(seconds * FRAME_RATE) if seconds else None
        first = WINDOW_FRAMES if session.timeline.fixed_window else CONTEXT
        session.music_progress(count, target, first, finished=finished)


def rate(tokens: int, seconds: float) -> str:
    """Tokens per second of one sampling pass, as a log fragment."""
    if seconds <= 0:
        return f"{tokens} tokens"
    return f"{tokens} tokens in {seconds:.1f} s ({tokens / seconds:.1f} tok/s)"


def forward_cancel(lm: Worker, session: Session, job_id: str):
    """While the job runs, a cancel of this session reaches the language model over its pipe."""

    def notify():
        try:
            lm.send({"control": "cancel", "job_id": job_id})
        except OSError:
            # The worker has exited, and its job with it.
            pass

    with session.lock:
        session.on_cancel = notify
        if session.cancelled.is_set():
            notify()


class Pipeline:
    """Run one generation, or a group whose language-model stages decode together, letting the
    language model stream ahead during audio inference."""

    staged = False
    warmup = False

    def __init__(self, commands: dict, logs: Path, *, staged: bool = False, on_load=None, quiet: bool = False):
        logs.mkdir(parents=True, exist_ok=True)
        self.on_load = on_load
        # Unless quiet, model processes copy their diagnostics to this process's stderr too.
        self.quiet = quiet
        self.commands = commands
        self.logs = logs
        self.lm_command = commands.get("lm", [])
        self.lm_log = logs / "lm.log"
        # Only the MLX language model can be reloaded at another weight precision.
        self.can_initialize = "acemusic.backend.mlx.lm" in self.lm_command
        # Staged: the language model writes the whole song and leaves the GPU before the
        # audio models start, for a GPU that cannot hold both. Audio begins after the last
        # music token instead of streaming alongside the language model.
        self.staged = staged
        # Low-VRAM mode (chosen for small GPUs): hold the language model while a window renders,
        # so the two workers do not time-slice the GPU. A large GPU runs both at once.
        self.pause_lm = os.environ.get("ACEMUSIC_LOW_VRAM") == "1"
        self.workers = {}
        # One audio call at a time: sessions of a group render in their own threads.
        self.audio = Lock()
        # Lazily allocated POSIX shared-memory slots for audio worker transfers.
        self._shm_pool = None
        log.debug("model processes: {}", {name: " ".join(command) for name, command in commands.items()})
        try:
            if staged:
                log.info("staged mode: the language model runs alone, then the DiT and decoder")
                self.start("lm")
            else:
                self.start("lm", "dit", "decoder")
        except Exception:
            # A later executable can be missing after the first model process was started.
            self.close()
            raise

    def start(self, *names):
        """Start resident processes that are not running yet."""
        for name in names:
            if name not in self.workers and self.commands.get(name):
                log.info("starting the {} worker (loading its models)", name)
                self.workers[name] = Worker(
                    self.commands[name], self.logs / f"{name}.log", on_load=self.on_load, quiet=self.quiet, name=name
                )
        if "dit" in names and "dit" not in self.workers and self.commands.get("audio"):
            # Audio calls are sequential. The language model keeps draining on its own worker.
            log.info("starting the audio worker (DiT and decoder load together)")
            self.workers["dit"] = self.workers["decoder"] = Worker(
                self.commands["audio"], self.logs / "audio.log", on_load=self.on_load, quiet=self.quiet, name="audio"
            )

    def _close_shm_pool(self):
        pool, self._shm_pool = self._shm_pool, None
        if pool is not None:
            pool.close()

    def _audio_worker_supports(self, capability: str) -> bool:
        """Whether a combined audio worker advertised ``capability`` and IPC is enabled."""
        if not fused_supported():
            return False
        if capability == "shm_ipc" and not shm_supported():
            return False
        dit = self.workers.get("dit")
        decoder = self.workers.get("decoder")
        if dit is None or dit is not decoder:
            return False
        dit.wait_ready()
        ready = dit.ready
        return isinstance(ready, dict) and ready.get(capability) is True

    def _get_shm_pool(self):
        """Return the lazily created shared-memory pool when supported, else ``None``."""
        if not self._audio_worker_supports("shm_ipc"):
            return None
        if self._shm_pool is None:
            self._shm_pool = ShmBufferPool()
        return self._shm_pool

    def restart_exited(self):
        """Start again a resident process that has exited, for example one the system ended
        when memory ran out, so that one failed song does not fail every song after it."""
        exited = [name for name, worker in self.workers.items() if worker.process.poll() is not None]
        if exited:
            log.warning("model worker(s) {} exited; starting them again", ", ".join(exited))
        if "dit" in exited or "decoder" in exited:
            self._close_shm_pool()
        for worker in dict.fromkeys(self.workers.pop(name) for name in exited):
            worker.detach()
        self.start(*exited)

    def stop(self, *names):
        """Close resident processes and wait until they have exited."""
        closing = [name for name in names if name in self.workers]
        if closing:
            log.info("stopping the {} worker(s) and unloading their models", ", ".join(closing))
        if "dit" in closing or "decoder" in closing:
            self._close_shm_pool()
        for worker in dict.fromkeys(self.workers.pop(name) for name in names if name in self.workers):
            worker.close()

    def take_stage(self, stage):
        """Staged mode: hand the device to the language model or to the audio models."""
        if stage == "lm":
            log.info("handing the device to the language model")
            self.stop("dit", "decoder")
            self.start("lm")
        else:
            log.info("language model finished; handing the device to the DiT and decoder")
            self.stop("lm")
            self.start("dit", "decoder")

    def open_lm(self, weight_bits: int) -> Worker:
        """Apply the selection to resident MLX workers and future staged launches."""
        if not self.can_initialize:
            raise ValueError("This service cannot change the model precision")
        os.environ["ACEMUSIC_WEIGHT_BITS"] = str(weight_bits)
        if self.staged:
            self.stop("dit", "decoder")
        elif "acemusic.backend.mlx.worker" in self.commands.get("audio", []):
            # Both names refer to the same worker. Restart it once to drop the old
            # encoder weights and cached conditions before accepting another song.
            audio = self.workers.get("dit")
            if audio is None or (audio.ready or {}).get("text_encoder_bits") != weight_bits:
                self.stop("dit", "decoder")
                self.start("dit", "decoder")
                self.workers["dit"].wait_ready()
        log.info("loading the language model at {}-bit weights", weight_bits)
        return Worker(self.lm_command, self.lm_log, on_load=self.on_load, quiet=self.quiet, name="lm")

    @property
    def max_batch(self):
        """How many new songs the language model can decode together (1: one at a time)."""
        lm = self.workers.get("lm")
        if self.staged or lm is None or not lm.ready:
            return 1
        return int(lm.ready.get("max_batch", 1))

    def call_audio(self, name, request):
        """One request to the DiT or the decoder, never interleaved with another session's."""
        with self.audio:
            return self.workers[name].call({**request, **({"_warmup": True} if self.warmup else {})})

    def _call_audio_ipc(self, name, request, *, shm_inputs=(), shm_out_slots=(), read_slots=()):
        """Run one audio RPC and transfer shared-memory arrays atomically under ``self.audio``."""
        with self.audio:
            pool = self._get_shm_pool()
            req = dict(request)
            for key, slot, array, fallback_key, fallback_path in shm_inputs:
                spec = pool.write(slot, array) if pool is not None else None
                if spec is not None:
                    req[key] = spec
                else:
                    np.save(fallback_path, array, allow_pickle=False)
                    req[fallback_key] = fallback_path
            if pool is not None:
                for slot_key, slot_name in shm_out_slots:
                    spec = pool.slot_spec(slot_name)
                    if spec is not None:
                        req[slot_key] = spec
            if self.warmup:
                req["_warmup"] = True
            reply = self.workers[name].call(req)
            arrays = {}
            for target_key, sub_key, shape_key, slot_name, fallback_path in read_slots:
                container = reply if sub_key is None else reply[sub_key]
                shape = container.pop(shape_key, None)
                if shape is not None and pool is not None:
                    arrays[target_key] = pool.read(slot_name, shape)
                else:
                    arrays[target_key] = np.load(fallback_path, allow_pickle=False)
            return reply, arrays

    def prepare_dit_condition(self, condition, *, seed=None):
        dit = self.workers["dit"]
        req = {"prepare_condition": condition, **({"_warmup": True} if self.warmup else {})}
        if seed is not None and self._audio_worker_supports("fused_audio"):
            req["seed"] = seed
        dit.send(req)
        return dit

    def render_ready(self, session: Session, closed: bool, *, collect_condition=None):
        """Render windows as soon as their music tokens are available."""
        state = session.state
        if not session.options["music"] or not state.get("condition"):
            return
        timeline = session.timeline
        if not session.options.get("streaming", True) and not len(timeline.latent) and not timeline.retake:
            if closed and state["music_tokens"] and not session.cancelled.is_set():
                self.render_whole(session, collect_condition)
            return
        lm = self.workers.get("lm")
        while not session.cancelled.is_set():
            window = session.timeline.next_window(len(state["music_tokens"]), closed)
            if not window:
                if closed:
                    # A live Retake snapshots both the committed cursor and the PCM under this lock.
                    with session.lock:
                        session.append(*session.timeline.finish())
                return
            if collect_condition is not None:
                collect_condition()
                if session.cancelled.is_set():
                    return
            # On a small GPU the language model's time slices roughly double the DiT and decoder
            # times: a 20.48 s window then takes longer than its playback and the audio gaps.
            # The language model needs only 25 music-token frames per second of music and decodes several
            # times faster alone, so in low-VRAM mode it pauses while any window renders (vLLM keeps
            # the request and its KV cache, so its tokens are unchanged) and catches up in between.
            hold = not closed and self.pause_lm and lm is not None
            if hold:
                lm.send({"control": "pause"})
            try:
                self.render_window(session, window)
            finally:
                if hold:
                    lm.send({"control": "resume"})

    @staticmethod
    def _effective_static_gate(options: dict) -> float | None:
        if options.get("static_gate") is not None:
            val = float(options["static_gate"])
            return val if val > 0.0 else None
        env_gate = os.environ.get("ACEMUSIC_STATIC_GATE", "").strip()
        if env_gate:
            val = float(env_gate)
            return val if val > 0.0 else None
        return None

    @staticmethod
    def _effective_qc_retries(options: dict) -> int:
        if options.get("qc_retries") is not None:
            return max(0, int(options["qc_retries"]))
        env_ret = os.environ.get("ACEMUSIC_QC_RETRIES", "").strip()
        return max(0, int(env_ret)) if env_ret else 3

    def render_window(self, session: Session, window):
        """Denoise and decode one window, then accept it into the timeline."""
        gate = self._effective_static_gate(session.options)
        if gate is None and self._audio_worker_supports("fused_audio") and not self.warmup:
            self._render_window_fused(session, window)
            return
        state = session.state
        work = session.directory
        ref = str(work / "overlap.npy")
        latent = str(work / "window.npy")
        pcm = str(work / "decoded.npy")
        np.save(ref, session.timeline.reference(window), allow_pickle=False)
        # Every window of a song uses the song's seed, as the reference implementation does.
        base_seed = session.options["seed"]
        max_attempts = 1 + (self._effective_qc_retries(session.options) if gate is not None else 0)
        enable_refiner = session.options.get("enable_refiner")

        # Streaming first-packet early publish is only valid when no retry loop can discard the prefix.
        allow_early_first = (
            gate is None
            and window.start == 0
            and window.overlap == 0
            and window.stable_pcm_end > 0
            and session.timeline.committed == 0
            and not len(session.timeline.pending)
        )

        best_pair: tuple[np.ndarray, np.ndarray] | None = None
        best_quality = -1e9
        best_decoded: dict = {}

        for attempt_idx in range(max_attempts):
            if session.cancelled.is_set():
                return
            seed = (base_seed + attempt_idx * 7919) & 0x7FFFFFFF if attempt_idx > 0 else base_seed
            log.debug("DiT window {}-{} ({} frames) starts (attempt {})", window.start, window.end, window.end - window.start, attempt_idx + 1)
            dit_req = dict(
                music_tokens=state["music_tokens"][window.start : window.end],
                condition=state["condition"],
                seed=seed,
                reference=ref,
                redo=window.redo,
                out=latent,
                sampler=session.options["sampler"],
                steps=session.options.get("steps"),
                cfg_scale=session.options.get("cfg_scale"),
                shift=session.options.get("shift"),
                frame_offset=(window.start if os.environ.get("ACEMUSIC_WINDOW_NOISE_OFFSET") == "1" else 0),
                hissyfilter=session.options.get("hissyfilter"),
            )
            dit = self.call_audio("dit", dit_req)
            session.emit("dit", start=window.start, end=window.end, locked=window.locked, redo=window.redo, **dit)
            log.info(
                "DiT window {}-{}: {} frames, {} steps in {:.2f} s ({})",
                window.start,
                window.end,
                dit.get("frames", window.end - window.start),
                dit.get("steps", "?"),
                dit.get("seconds", 0.0),
                dit.get("sampler", session.options["sampler"]),
            )
            if session.cancelled.is_set():
                return
            worker = self.workers["decoder"]
            worker.wait_ready()
            request = dict(latent=latent, seed=seed, out=pcm, hissyfilter=session.options.get("hissyfilter"))
            if enable_refiner is not None:
                request["enable_refiner"] = enable_refiner
            first_seconds = 0.0
            if allow_early_first and attempt_idx == 0:
                first = self.call_audio("decoder", dict(request, first_piece=True))
                first_seconds = first["seconds"]
                prefix = np.load(pcm, allow_pickle=False)[: window.stable_pcm_end]
                with session.lock:
                    if session.cancelled.is_set():
                        return
                    frames_p = len(prefix) // SAMPLES_PER_FRAME
                    packet_latent = np.load(latent, allow_pickle=False)[:frames_p].copy()
                    session.append(0, prefix)
                    session.timeline.first_packet_latent = packet_latent
                    session.timeline.committed = len(prefix)
            request["pcm_start"] = session.timeline.committed - window.start * SAMPLES_PER_FRAME
            decoded = self.call_audio("decoder", request)
            decoded["seconds"] += first_seconds
            decoded["first_piece_seconds"] = first_seconds
            cur_lat = np.load(latent, allow_pickle=False)
            cur_pcm = np.load(pcm, allow_pickle=False)
            if gate is None:
                best_pair = (cur_lat, cur_pcm)
                best_decoded = decoded
                break
            qc = measure_static_quality(cur_pcm, static_gate=gate)
            q_score = float(qc["quality"])
            if q_score > best_quality:
                best_quality = q_score
                best_pair = (cur_lat, cur_pcm)
                best_decoded = decoded
            session.emit("quality_gate", start=window.start, end=window.end, attempt=attempt_idx + 1, seed=seed, **qc)
            if qc["passed"]:
                break
            log.warning(
                "window {}-{} static gate retry {}/{}: {}",
                window.start,
                window.end,
                attempt_idx + 1,
                max_attempts - 1,
                qc["reason"],
            )

        assert best_pair is not None
        # The event keeps its original name: saved songs and the page's timeline read it.
        session.emit("decoder", start=window.start, end=window.end, **best_decoded)
        log.info(
            "decoder window {}-{}: {} samples in {:.2f} s",
            window.start,
            window.end,
            best_decoded.get("samples", 0),
            best_decoded.get("seconds", 0.0),
        )
        if session.cancelled.is_set():
            return
        with session.lock:
            session.append(
                *session.timeline.accept(
                    window,
                    best_pair[0],
                    best_pair[1],
                    pcm_start=best_decoded.get("pcm_start", 0),
                    codec_tail=best_decoded.get("codec_tail", CODEC_TAIL),
                )
            )

    def _render_window_fused(self, session: Session, window):
        """Fused window render using shared memory and in-worker latent reuse."""
        state = session.state
        work = session.directory
        ref = str(work / "overlap.npy")
        latent = str(work / "window.npy")
        pcm = str(work / "decoded.npy")
        ref_array = session.timeline.reference(window)
        seed = session.options["seed"]
        want_first_piece = (
            window.start == 0
            and window.overlap == 0
            and window.stable_pcm_end > 0
            and session.timeline.committed == 0
            and not len(session.timeline.pending)
        )
        log.debug("DiT window {}-{} ({} frames) starts", window.start, window.end, window.end - window.start)
        base_req = dict(
            music_tokens=state["music_tokens"][window.start : window.end],
            condition=state["condition"],
            seed=seed,
            redo=window.redo,
            out=latent,
            out_pcm=pcm,
            sampler=session.options["sampler"],
            steps=session.options.get("steps"),
            cfg_scale=session.options.get("cfg_scale"),
            shift=session.options.get("shift"),
            frame_offset=(window.start if os.environ.get("ACEMUSIC_WINDOW_NOISE_OFFSET") == "1" else 0),
            hissyfilter=session.options.get("hissyfilter"),
        )
        if session.options.get("enable_refiner") is not None:
            base_req["enable_refiner"] = session.options["enable_refiner"]
        shm_inputs = (("shm_ref", "ref", ref_array, "reference", ref),)
        shm_out_slots = (("shm_pcm", "pcm"), ("shm_lat", "lat"))

        if want_first_piece:
            cache_key = f"{session.id}:{window.start}:{window.end}:{uuid4().hex[:8]}"
            reply, arrays = self._call_audio_ipc(
                "dit",
                dict(
                    base_req,
                    fused_first_piece=True,
                    stable_pcm_end=window.stable_pcm_end,
                    cache_latent_key=cache_key,
                ),
                shm_inputs=shm_inputs,
                shm_out_slots=shm_out_slots,
                read_slots=(
                    ("prefix", "first_piece", "pcm_shape", "pcm", pcm),
                    ("packet_latent", "first_piece", "lat_shape", "lat", latent),
                ),
            )
            dit = reply["dit"]
            first = reply["first_piece"]
            first_seconds = first["seconds"]
            session.emit("dit", start=window.start, end=window.end, locked=window.locked, redo=window.redo, **dit)
            log.info(
                "DiT window {}-{}: {} frames, {} steps in {:.2f} s ({})",
                window.start,
                window.end,
                dit.get("frames", window.end - window.start),
                dit.get("steps", "?"),
                dit.get("seconds", 0.0),
                dit.get("sampler", session.options["sampler"]),
            )
            cancelled = False
            with session.lock:
                if session.cancelled.is_set():
                    cancelled = True
                else:
                    prefix = arrays["prefix"][: window.stable_pcm_end]
                    frames = len(prefix) // SAMPLES_PER_FRAME
                    packet_latent = arrays["packet_latent"][:frames].copy()
                    session.append(0, prefix)
                    session.timeline.first_packet_latent = packet_latent
                    session.timeline.committed = len(prefix)
            if cancelled:
                try:
                    self.call_audio("decoder", {"drop_cached_latent": cache_key})
                except Exception:
                    pass
                return
            pcm_start = session.timeline.committed - window.start * SAMPLES_PER_FRAME
            dec_cached_req = dict(
                use_cached_latent=cache_key,
                hissyfilter=session.options.get("hissyfilter"),
                seed=seed,
                out=pcm,
                out_latent=latent,
                pcm_start=pcm_start,
            )
            if session.options.get("enable_refiner") is not None:
                dec_cached_req["enable_refiner"] = session.options["enable_refiner"]
            decoded, dec_arrays = self._call_audio_ipc(
                "decoder",
                dec_cached_req,
                shm_out_slots=(("shm_pcm", "pcm"), ("shm_lat_out", "lat")),
                read_slots=(
                    ("pcm", None, "pcm_shape", "pcm", pcm),
                    ("latent", None, "lat_shape", "lat", latent),
                ),
            )
            decoded["seconds"] += first_seconds
            decoded["first_piece_seconds"] = first_seconds
            window_latent = dec_arrays["latent"]
            decoded_pcm = dec_arrays["pcm"]
        else:
            pcm_start = session.timeline.committed - window.start * SAMPLES_PER_FRAME
            reply, arrays = self._call_audio_ipc(
                "dit",
                dict(base_req, fused_decode=True, pcm_start=pcm_start),
                shm_inputs=shm_inputs,
                shm_out_slots=shm_out_slots,
                read_slots=(
                    ("pcm", "decoder", "pcm_shape", "pcm", pcm),
                    ("latent", "decoder", "lat_shape", "lat", latent),
                ),
            )
            dit = reply["dit"]
            decoded = reply["decoder"]
            decoded["first_piece_seconds"] = 0.0
            session.emit("dit", start=window.start, end=window.end, locked=window.locked, redo=window.redo, **dit)
            log.info(
                "DiT window {}-{}: {} frames, {} steps in {:.2f} s ({})",
                window.start,
                window.end,
                dit.get("frames", window.end - window.start),
                dit.get("steps", "?"),
                dit.get("seconds", 0.0),
                dit.get("sampler", session.options["sampler"]),
            )
            if session.cancelled.is_set():
                return
            window_latent = arrays["latent"]
            decoded_pcm = arrays["pcm"]

        # The event keeps its original name: saved songs and the page's timeline read it.
        session.emit("decoder", start=window.start, end=window.end, **decoded)
        log.info(
            "decoder window {}-{}: {} samples in {:.2f} s",
            window.start,
            window.end,
            decoded.get("samples", 0),
            decoded.get("seconds", 0.0),
        )
        if session.cancelled.is_set():
            return
        with session.lock:
            session.append(
                *session.timeline.accept(
                    window,
                    window_latent,
                    decoded_pcm,
                    pcm_start=decoded.get("pcm_start", 0),
                    codec_tail=decoded.get("codec_tail", CODEC_TAIL),
                )
            )

    def render_whole(self, session: Session, collect_condition=None):
        """Non-streaming: one DiT pass over every frame of the song, then one decode (with optional static-gate retry)."""
        if collect_condition is not None:
            collect_condition()
        state, work, base_seed = session.state, session.directory, session.options["seed"]
        ref, latent, pcm = (str(work / name) for name in ("overlap.npy", "window.npy", "decoded.npy"))
        empty_ref = np.empty((0, session.timeline.latent_dim), np.float32)
        frames = len(state["music_tokens"])
        gate = self._effective_static_gate(session.options)
        max_attempts = 1 + (self._effective_qc_retries(session.options) if gate is not None else 0)
        enable_refiner = session.options.get("enable_refiner")
        use_fused = self._audio_worker_supports("fused_audio") and not self.warmup
        if not use_fused:
            np.save(ref, empty_ref, allow_pickle=False)

        best_audio: np.ndarray | None = None
        best_latent: np.ndarray | None = None
        best_quality = -1e9
        best_decoded: dict = {}

        for attempt_idx in range(max_attempts):
            if session.cancelled.is_set():
                return
            seed = (base_seed + attempt_idx * 7919) & 0x7FFFFFFF if attempt_idx > 0 else base_seed
            log.info(
                "whole-song DiT pass over {} frames starts (seed {}, attempt {}/{})",
                frames,
                seed,
                attempt_idx + 1,
                max_attempts,
            )
            if use_fused:
                fused_req = dict(
                    music_tokens=state["music_tokens"],
                    condition=state["condition"],
                    seed=seed,
                    redo=0,
                    out=latent,
                    out_pcm=pcm,
                    sampler=session.options["sampler"],
                    steps=session.options.get("steps"),
                    cfg_scale=session.options.get("cfg_scale"),
                    shift=session.options.get("shift"),
                    hissyfilter=session.options.get("hissyfilter"),
                    full_context=True,
                    fused_decode=True,
                    pcm_start=0,
                )
                if enable_refiner is not None:
                    fused_req["enable_refiner"] = enable_refiner
                reply, arrays = self._call_audio_ipc(
                    "dit",
                    fused_req,
                    shm_inputs=(("shm_ref", "ref", empty_ref, "reference", ref),),
                    shm_out_slots=(("shm_pcm", "pcm"), ("shm_lat", "lat")),
                    read_slots=(
                        ("pcm", "decoder", "pcm_shape", "pcm", pcm),
                        ("latent", "decoder", "lat_shape", "lat", latent),
                    ),
                )
                dit = reply["dit"]
                decoded = reply["decoder"]
                session.emit("dit", start=0, end=frames, locked=0, redo=0, **dit)
                log.info(
                    "whole-song DiT: {} frames, {} steps in {:.2f} s",
                    dit.get("frames", frames),
                    dit.get("steps", "?"),
                    dit.get("seconds", 0.0),
                )
                if session.cancelled.is_set():
                    return
                cur_audio = arrays["pcm"]
                cur_lat = arrays["latent"].astype(np.float32, copy=False)
            else:
                dit_req = dict(
                    music_tokens=state["music_tokens"],
                    condition=state["condition"],
                    seed=seed,
                    reference=ref,
                    redo=0,
                    out=latent,
                    sampler=session.options["sampler"],
                    steps=session.options.get("steps"),
                    cfg_scale=session.options.get("cfg_scale"),
                    shift=session.options.get("shift"),
                    hissyfilter=session.options.get("hissyfilter"),
                    full_context=True,
                )
                dit = self.call_audio("dit", dit_req)
                session.emit("dit", start=0, end=frames, locked=0, redo=0, **dit)
                log.info(
                    "whole-song DiT: {} frames, {} steps in {:.2f} s ({})",
                    dit.get("frames", frames),
                    dit.get("steps", "?"),
                    dit.get("seconds", 0.0),
                    dit.get("sampler", session.options["sampler"]),
                )
                if session.cancelled.is_set():
                    return
                worker = self.workers["decoder"]
                worker.wait_ready()
                dec_req = dict(latent=latent, seed=seed, out=pcm, hissyfilter=session.options.get("hissyfilter"))
                if enable_refiner is not None:
                    dec_req["enable_refiner"] = enable_refiner
                decoded = self.call_audio("decoder", dec_req)
                cur_audio = np.load(pcm, allow_pickle=False)
                cur_lat = np.load(latent, allow_pickle=False).astype(np.float32, copy=False)

            if gate is None:
                best_audio, best_latent, best_decoded = cur_audio, cur_lat, decoded
                break
            qc = measure_static_quality(cur_audio, static_gate=gate)
            q_score = float(qc["quality"])
            if q_score > best_quality:
                best_quality = q_score
                best_audio, best_latent, best_decoded = cur_audio, cur_lat, decoded
            session.emit("quality_gate", start=0, end=frames, attempt=attempt_idx + 1, seed=seed, **qc)
            if qc["passed"]:
                break
            log.warning(
                "whole-song static gate retry {}/{}: {}",
                attempt_idx + 1,
                max_attempts - 1,
                qc["reason"],
            )

        assert best_audio is not None and best_latent is not None
        session.emit("decoder", start=0, end=frames, **best_decoded)
        log.info("whole-song decode: {} samples in {:.2f} s", best_decoded.get("samples", 0), best_decoded.get("seconds", 0.0))
        if session.cancelled.is_set():
            return
        with session.lock:
            session.timeline.latent = best_latent
            session.timeline.validate_latent()
            session.append(0, best_audio)
            session.timeline.committed = len(best_audio)

    def run_group(self, sessions):
        """Several new songs at once. The language model decodes their stages together (its
        events carry the song's index); each song follows them and renders its audio in its own
        thread, exactly as ``run`` does for one song."""
        self.restart_exited()
        lm = self.workers["lm"]
        jobs = [dict(options=s.options, state=s.state, cancel=str(s.cancel), job_id=uuid4().hex) for s in sessions]
        lm.send({"group": jobs})
        for session, job in zip(sessions, jobs):
            forward_cancel(lm, session, job["job_id"])
        queues = [Queue() for _ in sessions]

        def route():
            pending = set(range(len(queues)))
            try:
                while (reply := lm.read()).get("event") != "group_end":
                    if "job" in reply:
                        index = reply.pop("job")
                        if reply.get("event") in ("result", "error"):
                            pending.discard(index)
                        queues[index].put(reply)
                    else:
                        for index in pending:  # an error before any song started
                            queues[index].put(dict(reply))
                        if reply.get("event") == "error":
                            pending.clear()
                # A dropped or unreadable terminal message must not strand a song's consumer.
                for index in pending:
                    queues[index].put(RuntimeError(f"Language model group ended without a result for job {index}"))
            except Exception as error:
                for index in pending:
                    queues[index].put(error)

        reader = Thread(target=route, daemon=True)
        reader.start()
        threads = [
            Thread(target=self.run, args=(session, queue), daemon=True) for session, queue in zip(sessions, queues)
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        reader.join()
        for session in sessions:
            session.on_cancel = None

    def run(self, session: Session, packets=None):
        """Stream events, resume from the saved cursor and finalize the playable tail.

        ``packets`` is given when the song runs in a group (``run_group``): its language-model
        events then come from there instead of a request of its own.
        """
        grouped = packets is not None
        if not grouped:
            self.restart_exited()
        session.status = "running"
        session.emit("status", status="running", seed=session.options["seed"])
        log.info(
            "song {} starts: seed {} | {}",
            session.id[:8],
            session.options["seed"],
            str(session.options.get("caption", ""))[:80],
        )
        sent = grouped
        reader = None
        preparing = None
        error_stage = "ar"

        def prepare(condition):
            nonlocal preparing
            # A staged pipeline has no audio worker until the language model has finished.
            if (
                condition
                and session.options["music"]
                and not session.cancelled.is_set()
                and preparing is None
                and not self.staged
            ):
                session.emit("dit_condition_start")
                if grouped:
                    # Other songs share the audio worker: prepare and collect in one call.
                    started = perf_counter()
                    req = {"prepare_condition": condition}
                    if self._audio_worker_supports("fused_audio"):
                        req["seed"] = session.options["seed"]
                    result = self.call_audio("dit", req)
                    ready_elapsed = result.pop("finished_at") - session.started
                    waited = perf_counter() - started
                    log.info("DiT condition encoded in {:.2f} s (waited {:.2f} s)", result.get("seconds", 0.0), waited)
                    session.emit("dit_condition", ready_elapsed=ready_elapsed, wait_seconds=waited, **result)
                    return
                preparing = self.prepare_dit_condition(condition, seed=session.options["seed"])

        def collect_condition():
            nonlocal preparing
            if preparing is None:
                return
            # Drain the prepare reply before this worker accepts a denoise request.
            dit, preparing = preparing, None
            waiting = perf_counter()
            result = dit.receive()
            ready_elapsed = result.pop("finished_at") - session.started
            waited = perf_counter() - waiting
            log.info("DiT condition encoded in {:.2f} s (waited {:.2f} s)", result.get("seconds", 0.0), waited)
            session.emit("dit_condition", ready_elapsed=ready_elapsed, wait_seconds=waited, **result)

        try:
            if not grouped and session.state and session.state.get("lm_complete"):
                if self.staged:
                    self.take_stage("audio")
                self.render_ready(session, closed=True)
                session.status = "paused" if session.cancelled.is_set() else "complete"
                return
            if not grouped:
                if self.staged:
                    self.take_stage("lm")
                lm = self.workers["lm"]
                job_id = uuid4().hex
                lm.send(
                    dict(
                        options=session.options,
                        state=session.state,
                        cancel=str(session.cancel),
                        job_id=job_id,
                        **({"_warmup": True} if self.warmup else {}),
                    )
                )
                forward_cancel(lm, session, job_id)
                # If audio prefetch fails, the error handler still needs a
                # queue to cancel and drain this language-model request.
                packets, reader = lm.stream()
                sent = True
                if session.options["music"] and not self.staged and "dit" in self.workers:
                    # Overlap the encoders' page-ins with the plan stage; their upload follows right after it.
                    error_stage = "audio"
                    self.workers["dit"].call({"prefetch_condition": True})
                    error_stage = "ar"
            if session.state:
                prepare(session.state.get("condition"))
            while True:
                reply = packets.get()
                if isinstance(reply, Exception):
                    sent = False
                    raise reply
                event = reply.pop("event")
                if event == "error":
                    sent = False
                    raise RuntimeError(reply["message"])
                if event == "checkpoint":
                    with session.lock:
                        session.state = reply["state"]
                elif event == "abc_prefix":
                    session.emit("abc", text=reply["text"])
                elif event == "delta":
                    stage = reply["stage"]
                    with session.lock:
                        session.state["ids"].extend(reply["ids"])
                        if stage == "music":
                            session.state["music_tokens"].extend(reply["music_tokens"])
                    if stage == "music":
                        report_music(session)
                        if not session.cancelled.is_set() and not self.staged:
                            error_stage = "audio"
                            self.render_ready(session, closed=False, collect_condition=collect_condition)
                            error_stage = "ar"
                    elif stage == "plan":
                        if "metadata" in reply:
                            session.emit("metadata_preview", metadata=reply["metadata"])
                    else:
                        session.emit(stage, text=reply["text"])
                elif event == "result":
                    sent = False
                    # Audio can still be paused after the language model exits.
                    with session.lock:
                        session.on_cancel = None
                    status = reply["status"]
                    if status == "complete":
                        report_music(session, finished=True)
                        error_stage = "audio"
                        if self.staged and session.options["music"] and not session.cancelled.is_set():
                            session.emit("stage_handoff", stage="audio")
                            self.take_stage("audio")
                        self.render_ready(session, closed=True, collect_condition=collect_condition)
                    session.status = "paused" if session.cancelled.is_set() else status
                    log.info(
                        "language model {} ({} music tokens)",
                        status,
                        len(session.state.get("music_tokens") or ()) if session.state else 0,
                    )
                    break
                else:
                    if event == "stage_end" and "first_music_at" in reply:
                        reply["first_music_elapsed"] = reply.pop("first_music_at") - session.started
                        reply["last_music_elapsed"] = reply.pop("last_music_at") - session.started
                    if event == "lm_progress":
                        seconds = reply.get("seconds") or 0.0
                        if seconds > 0:
                            log.info("{}: {}", reply["stage"], rate(reply.get("tokens", 0), seconds))
                        else:
                            log.info("{}: sampling starts", reply["stage"])
                    elif event == "stage_end":
                        if reply.get("tokens") is None:
                            log.info("{}: {}", reply["stage"], reply.get("reason", "given"))
                        else:
                            log.info(
                                "{} finished ({}): {}",
                                reply["stage"],
                                reply.get("reason", "?"),
                                rate(reply["tokens"], reply.get("seconds") or 0.0),
                            )
                    session.emit(event, **reply)
                    if event == "metadata":
                        error_stage = "audio"
                        meta = reply.get("metadata") or {}
                        log.info(
                            "plan: {} bpm, {}, {}, {} s",
                            meta.get("bpm", "?"),
                            meta.get("keyscale", "?"),
                            meta.get("timesignature", "?"),
                            (reply.get("condition") or {}).get("duration_seconds", "?"),
                        )
                        if reply.get("source") == "score":
                            # The plan now follows its score: drop the condition prepared
                            # from the first plan and encode the corrected one.
                            collect_condition()
                        prepare(reply.get("condition"))
                        error_stage = "ar"
        except Exception as error:
            session.status = "failed"
            log.opt(exception=error).error("song {} failed in {}: {}", session.id[:8], error_stage, error)
            extra = (
                {"stage": getattr(error, "profile_stage", error_stage), "error_type": type(error).__name__}
                if session.options.get("profile_timing")
                else {}
            )
            session.emit("error", message=str(error), **extra)
            if sent:
                session.request_cancel()
                while True:
                    reply = packets.get()
                    if isinstance(reply, Exception) or reply.get("event") in ("error", "result"):
                        break
        finally:
            if reader is not None:
                reader.join()
                session.on_cancel = None
            try:
                collect_condition()
            except Exception as error:
                # Pause or EOS can leave one preparation outstanding without a window.
                session.emit("warning", message=f"DiT condition preparation: {error}")
            # Keep the terminal event and its searchable snapshot visible together.
            with session.lock:
                session.emit("status", status=session.status, samples=session.timeline.committed)
                session.save()
            log.info(
                "song {} {}: {} samples ({:.1f} s of audio)",
                session.id[:8],
                session.status,
                session.timeline.committed,
                session.timeline.committed / SAMPLE_RATE,
            )

    def close(self):
        self._close_shm_pool()
        for worker in dict.fromkeys(self.workers.values()):
            worker.close()
