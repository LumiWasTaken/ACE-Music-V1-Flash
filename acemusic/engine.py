# Notice of Modification: Modified from upstream ACE-Music/ACE-Music-V1-Flash for ACE-Music-Studio (2026).
"""Local model executor for the Rust service (version 1 JSON Lines protocol).

This module has no HTTP routes, business queue, public job state or library writes.
Rust assigns IDs and execution attempts. Python owns model parameters and computation
files and reports facts only after the corresponding write has completed.
"""

import argparse
from copy import copy
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
import signal
import subprocess
import time
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threading import Event, Lock, Thread
from time import perf_counter

import numpy as np

from .backend import add_model_arguments, worker_commands
from .host.encoding import child_environment, utf8_streams
from .host.logging_setup import configure, get_logger
from .host.worker_startup import noninteractive_dll_errors
from .options import SAMPLING_DEFAULTS, resolve_seed, validate_options
from .pipeline import Pipeline
from .process import NO_WINDOW
from .session import Session
from .timeline import CONTEXT, FRAME_RATE, HOP, SAMPLES_PER_FRAME, WINDOW_FRAMES
from .visuals import model_data

log = get_logger("engine")

PROTOCOL = 1
MAX_MESSAGE = 4 * 1024 * 1024


NO_HISSYFILTER = (
    "The Hissyfilter needs the PyTorch or MLX audio backend and its weights: "
    "run acemusic setup --audio-encoder, then restart the service"
)


def small_mac():
    """Whether this is a Mac below 24 GiB, where ACE-Step 1.5 also runs in stages."""
    if sys.platform != "darwin":
        return False
    return os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") < 24 * 2**30


class Computation(Session):
    """Pipeline-compatible computation state; public state and events belong to Rust.

    ``status`` is the existing Pipeline's local return value. It is never persisted
    or published as a job status. A finished fact follows the durable checkpoint.
    """

    def __init__(self, root, options, key, attempt, publish):
        super().__init__(root, options, key)
        self.attempt = attempt
        self.publish = publish
        self.engine_seq = 0
        self.branch_spec = None
        self.finished = False
        self.checkpoint = self.directory / f"compute-{attempt}.npz"
        self.cover_latent = None

    def fact(self, kind, **fields):
        with self.lock:
            self.engine_seq += 1
            self.publish(
                dict(
                    version=PROTOCOL,
                    kind=kind,
                    job=self.id,
                    attempt=self.attempt,
                    sequence=self.engine_seq,
                    elapsed=perf_counter() - self.started,
                    **fields,
                )
            )

    def emit(self, event, **fields):
        with self.lock:
            if event == "status":
                if fields.get("status") == "running":
                    self.fact("started", seed=fields.get("seed"))
                return
            # Only score events are needed by fork_score; do not retain an unbounded log.
            if event == "abc":
                self.events = [dict(event=event, **fields)]
            self.fact(
                "progress",
                data=dict(event=event, elapsed=perf_counter() - self.started, **fields),
            )

    def save(self):
        with self.lock:
            temporary = self.checkpoint.with_suffix(".tmp.npz")
            metadata = dict(
                version=1,
                id=self.id,
                attempt=self.attempt,
                options=self.options,
                state=self.state,
                committed=self.timeline.committed,
                retake=self.timeline.retake,
                first_pcm=self.first_pcm,
            )
            # A paused cover must resume with the exact same source draw,
            # even if the recording has since been removed from the library.
            extra = {}
            if self.cover_latent is not None and self.status != "complete":
                extra["cover_latent"] = self.cover_latent
            np.savez(
                temporary,
                **extra,
                metadata=json.dumps(metadata, ensure_ascii=False),
                latent=self.timeline.latent,
                pending=self.timeline.pending,
                first_packet_latent=self.timeline.first_packet_latent,
            )
            # Flush before advertising a recovery point. Rust commits the reference separately.
            # Opened for update: Windows flushes a file only through a handle that may write.
            with self.pcm.open("r+b") as audio:
                os.fsync(audio.fileno())
            with temporary.open("r+b") as stream:
                os.fsync(stream.fileno())
            temporary.replace(self.checkpoint)
            self.fact(
                "checkpoint",
                file=self.checkpoint.name,
                samples=self.timeline.committed,
                status=self.status,
            )
            if self.status in ("paused", "complete", "failed") and not self.finished:
                # A member can pause while the rest of its assigned group is still computing.
                self.fact("finished", outcome=self.status)
                self.finished = True

    def load(self, filename):
        if Path(filename).name != filename:
            raise ValueError("Invalid checkpoint name")
        if filename == "state.npz":
            # Reuse the original validation, including first-window latent shape and PCM length.
            restored = Session.restore(self.directory.parent, self.id)
            self.state = restored.state
            self.timeline = restored.timeline
            self.events = [event for event in restored.events if event["event"] == "abc"][-1:]
            self.first_pcm = restored.first_pcm
            self.started = restored.started
            return
        with np.load(self.directory / filename, allow_pickle=False) as saved:
            metadata = json.loads(saved["metadata"].item())
            requires_latent = not self.options.get("upload") and self.options.get("model") not in ("ace-step-1.5", "yue2", "ace-step-1.0", "audiocpp")
            self.state = metadata["state"]
            if "cover_latent" in saved:
                self.cover_latent = saved["cover_latent"]
            self.timeline.latent = saved["latent"]
            self.timeline.validate_latent()
            self.timeline.pending = saved["pending"]
            if "first_packet_latent" in saved:
                self.timeline.first_packet_latent = saved["first_packet_latent"]
            elif metadata["committed"] and not len(self.timeline.latent) and requires_latent:
                self.timeline.first_packet_latent = np.load(self.directory / "window.npy", allow_pickle=False)
            self.timeline.committed = metadata["committed"]
            self.timeline.retake = metadata.get("retake", False)
            if metadata["committed"] and not len(self.timeline.latent) and requires_latent:
                prefix = self.timeline.first_packet_latent
                frames = metadata["committed"] // SAMPLES_PER_FRAME
                if prefix.ndim != 2 or prefix.shape[1] != self.timeline.latent_dim or len(prefix) < frames:
                    raise ValueError("stored first-packet latent does not cover the published audio")
                self.timeline.first_packet_latent = prefix[:frames].copy()
        expected = self.timeline.committed * 8
        if self.pcm.stat().st_size != expected:
            # Session.restore reports inconsistent files; migration must not silently trim audio.
            raise ValueError("stored PCM length does not match the saved cursor")
        # A new Retake has retained audio but has not emitted its first newly computed PCM.
        # Preserve that distinction when Rust hands its checkpoint to a new assignment.
        self.first_pcm = metadata.get("first_pcm", self.timeline.committed > 0)

    def new_branch(self, root, options):
        if self.branch_spec is None:
            raise ValueError("Rust must allocate a retake ID and attempt")
        key, attempt = self.branch_spec
        return Computation(root, options, key, attempt, self.publish)


def timed_notes(path, limit=20000):
    """[[start, end, MIDI pitch], ...] from a SheetSage2 note list; empty when it wrote none."""
    notes = []
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return notes
    for line in lines[:limit]:
        fields = line.split()
        try:
            start, end, pitch = float(fields[0]), float(fields[1]), int(float(fields[2]))
        except (IndexError, ValueError):
            continue
        if 0 <= start < end and 0 <= pitch <= 127:
            notes.append([round(start, 4), round(end, 4), pitch])
    return notes


class Executor:
    def __init__(self, args, publish):
        self.args, self.publish = args, publish
        self.step_dit = getattr(args, "step_dit", None)
        self.step_vae = getattr(args, "step_vae", "official")
        self.yue2 = getattr(args, "yue2", False)
        self.step10 = getattr(args, "step10", False)
        self.audiocpp = getattr(args, "audiocpp", None)
        self.whole_song = bool(self.step_dit or self.yue2 or self.step10 or self.audiocpp)
        # worker_commands resolves defaults in-place. Preserve the explicit launch options
        # when probing another backend, whose default drafter and device may differ.
        self.launch_args = copy(args)
        self.profile_cancel = None
        self.shutting_down = Event()
        self.root = args.out.resolve() / "versions"
        self.root.mkdir(parents=True, exist_ok=True)
        self.pipeline = None
        self.executions = {}  # Currently assigned computations, never pending jobs.
        self.thread = None
        self.lock = Lock()
        self.media_lock = Lock()
        # Held while a song is generated or an upload is encoded: either needs the whole device.
        self.device_lock = Lock()
        self.encoder = None  # the running encoder process
        self.encoding = False  # set for all of an encode, with any unloading and reloading of the models
        # One separation at a time, apart from exports and transcriptions.
        self.separation_lock = Lock()
        self.separation_server = None
        # Set by a cancel: stops the running server and any later piece from starting one.
        self.tool_cancelled = Event()
        # One playback worker owns the scalar gains. Never cache a mapped file.
        self.playback_gains = {}
        self.warmup_started = perf_counter()
        self.warmup_finished = None
        self.info = {
            "readiness": "warming",
            "sampling_defaults": SAMPLING_DEFAULTS,
            "max_batch": 1,
            "mode": "live",
            "playback_gain": 1.0,
            "output_target_lufs": -16.0,
            "flash_precision": None,
            "lm_backend": None,
            "audio_backend": None,
            "audio_device": None,
            "can_initialize": False,
            "dit_window_frames": WINDOW_FRAMES if args.fixed_window else None,
        }

    def report_hardware(self):
        """Publish best-effort device facts independently from model readiness."""
        from .host.hardware import detect

        self.publish(dict(version=PROTOCOL, kind="hardware", data=detect()))

    def report_load(self, event):
        """Forward loader measurements; the service owns their public snapshot."""
        self.publish(dict(version=PROTOCOL, kind=event["event"], data=event))

    def bootstrap(self):
        warm = adapter_info = dit_info = None
        # Detect hardware alongside loading; slow system tools must not delay inference.
        Thread(target=self.report_hardware, daemon=True).start()
        log.info("loading the models for the service")
        try:
            from .lora import FLASH_DIT, configure as configure_lora

            if self.audiocpp:
                from .backend.audiocpp import MODEL, Pipeline as AudioCppPipeline

                if getattr(self.args, "lora", None) or getattr(self.args, "dit_lora", None):
                    raise ValueError("audio.cpp does not support local LoRA adapters")
                self.pipeline = AudioCppPipeline(self.args)
                self.info.update(
                    readiness="ready", model=MODEL, audio_backend=MODEL,
                    audio_device=self.pipeline.device, dit_window_frames=None,
                    **self.pipeline.describe(),
                )
                return
            if self.step10:
                model = "ace-step-1.0"
            elif self.yue2:
                model = "yue2"
            else:
                model = "ace-step-1.5" if self.step_dit else "flash"
            adapter_info = configure_lora(
                getattr(self.args, "lora", None), getattr(self.args, "lora_scale", 1.0), model, self.step_dit
            )
            dit_lora = getattr(self.args, "dit_lora", None)
            if dit_lora and model != "flash":
                raise ValueError("A separate DiT LoRA requires Flash")
            if dit_lora and getattr(self.args, "backend", None) == "cpp":
                raise ValueError("The C++ audio backend cannot load a DiT LoRA. Use the PyTorch or MLX backend")
            dit_info = configure_lora(dit_lora, getattr(self.args, "dit_lora_scale", 1.0), FLASH_DIT)
            if self.whole_song:
                mlx = getattr(self.args, "backend", None) == "mlx"
                from .backend.whole_song import MetalOwner

                params = (self.args,)
                if self.step10:
                    from .backend.step10.pipeline import MODEL

                    if mlx:
                        from .backend.step10.mlx import Pipeline as adapter
                    else:
                        from .backend.step10.pipeline import Step10Pipeline as adapter
                elif self.yue2:
                    from .backend.yue2.native import MODEL

                    if mlx:
                        from .backend.yue2.mlx import Pipeline as adapter
                    else:
                        from .backend.yue2.native import NativePipeline as adapter
                else:
                    from .backend.step15.pipeline import MODEL, StepPipeline as adapter

                    params = (self.args, self.report_load)
                    self.info.update(step_lm=self.args.step_lm, step_dit=self.step_dit, step_vae=self.step_vae)
                self.pipeline = MetalOwner(adapter, *params) if mlx else adapter(*params)
                if mlx and not self.step10:
                    bits = self.args.bits or 4
                    self.info["lm_precision"] = "BF16" if bits == 16 else f"{bits}-bit"
                self.info.update(
                    readiness="ready",
                    model=MODEL,
                    lm_backend=None if self.step10 else self.pipeline.backend,
                    audio_backend="mlx" if mlx else "pytorch",
                    audio_device=self.pipeline.device,
                    # The web client uses mode="live" for a connected service.
                    streaming=bool(self.step_dit),
                    staged=self.pipeline.staged,
                    dit_window_frames=None,
                )
                return
            commands = (
                json.loads(self.args.commands.read_text(encoding="utf-8"))
                if self.args.commands
                else worker_commands(self.args)
            )
            self.pipeline = Pipeline(
                commands, self.root.parent / "logs", staged=self.args.staged, on_load=self.report_load, quiet=True
            )
            if "--hissyfilter" in commands.get("audio", []):
                self.info["hissyfilter"] = True
            self.pipeline.warmup = True
            preset = json.loads((Path(__file__).parent / "data" / "warmup.json").read_text())
            frames = WINDOW_FRAMES + HOP if self.args.fixed_window else WINDOW_FRAMES
            options = validate_options(
                dict(
                    preset,
                    abc=False,
                    music=True,
                    seed=831001,
                    duration=frames / FRAME_RATE,
                    fixed_window=self.args.fixed_window,
                )
            )
            with TemporaryDirectory(prefix="warmup-", dir=self.root.parent) as folder:
                # Private warmup has no service job, and its files disappear on completion.
                warm = Session(Path(folder), options)
                self.executions = {warm.id: warm}
                self.pipeline.run(warm)
                self.check_warmup(warm)
            self.refresh_info()
            self.info["readiness"] = "ready"
            log.success(
                "models ready: {} language model on {} audio",
                self.info.get("lm_backend"),
                self.info.get("audio_backend"),
            )
        except Exception as error:
            log.opt(exception=error).error("model warm-up failed: {}", error)
            self.info["readiness"] = "failed"
            if getattr(self.args, "lora", None) or getattr(self.args, "dit_lora", None):
                self.info["lora_error"] = str(error)[:500]
        finally:
            if self.info["readiness"] == "ready" and adapter_info:
                self.info["lora"] = adapter_info
            if self.info["readiness"] == "ready" and dit_info:
                self.info["dit_lora"] = dit_info
            if self.pipeline is not None:
                self.pipeline.warmup = False
            self.executions = {}
            self.warmup_finished = perf_counter()
            self.publish(dict(version=PROTOCOL, kind="capabilities", data=self.capabilities()))
            if warm is not None:
                self.publish(
                    dict(
                        version=PROTOCOL,
                        kind="warmup_metrics",
                        data={
                            "readiness": self.info["readiness"],
                            "seconds": self.warmup_finished - self.warmup_started,
                            "seed": warm.options["seed"],
                            "fixed_window": self.args.fixed_window,
                            "stages": [
                                event
                                for event in warm.events
                                if event["event"]
                                in (
                                    "dit_condition",
                                    "dit",
                                    "decoder",
                                    "first_pcm",
                                    "error",
                                )
                            ],
                        },
                    )
                )

    def check_warmup(self, session):
        """The models are ready only after the warm-up song produced both expected windows."""
        expected = (
            [(0, WINDOW_FRAMES), (HOP, HOP + WINDOW_FRAMES)]
            if self.args.fixed_window
            else [(0, CONTEXT), (0, WINDOW_FRAMES)]
        )
        actual = [(event["start"], event["end"]) for event in session.events if event["event"] == "decoder"]
        same = (
            len(actual) == len(expected)
            and actual[:-1] == expected[:-1]
            and actual[-1][0] == expected[-1][0]
            and actual[-1][0] < actual[-1][1] <= expected[-1][1]
        )
        if session.status != "complete" or not same:
            detail = next(
                (event["message"] for event in session.events if event["event"] == "error"),
                actual,
            )
            raise RuntimeError(f"warmup {session.status}, expected {expected}, got {detail}")

    def capabilities(self):
        """Read current worker metadata without owning HTTP or service task state."""
        if self.pipeline is not None:
            try:
                self.refresh_info()
            except (FileNotFoundError, KeyError, ValueError):
                # The HTTP service, including hardware profiling, remains reachable when
                # normal warmup is about to report a missing or invalid local model.
                if self.info["readiness"] not in ("warming", "failed"):
                    raise
        end = self.warmup_finished or perf_counter()
        return {**self.info, "warmup_seconds": round(end - self.warmup_started, 1)}

    def refresh_info(self):
        if self.whole_song:
            return
        lm = self.pipeline.workers.get("lm")
        audio = self.pipeline.workers.get("dit")
        ready = (lm.ready if lm else None) or {}
        ar = (audio.ready if audio else None) or {}
        precision = ready.get("weight_precision")
        if lm is None and self.pipeline.staged and self.pipeline.can_initialize:
            # The LM exits during the audio stage. Its selected precision still applies.
            bits = self.args.bits or 4
            precision = "BF16" if bits == 16 else f"{bits}-bit"
        if ready.get("loop_depth") is not None:
            self.info["loop_depth"] = ready["loop_depth"]
        self.info.update(
            flash_precision=precision,
            lm_backend=ready.get("backend"),
            audio_backend=ar.get("backend"),
            audio_device=ar.get("device"),
            max_batch=self.pipeline.max_batch,
            can_initialize=self.pipeline.can_initialize,
        )
        if not self.args.commands:
            dit = json.loads((self.args.dit / "config.json").read_text())
            self.info.update(dit_patch_size=dit["patch_size"])

    def normalize(self, values):
        result = self._normalize(values)
        # The executor owns this snapshot. Never trust adapter metadata sent by a client.
        for slot in ("lora", "dit_lora"):
            result["options"].pop(slot, None)
            adapter = getattr(self, "info", {}).get(slot)
            if not adapter:
                continue
            result["options"][slot] = result["model_revision"][slot] = adapter
            key = result["group_key"] + json.dumps(adapter, sort_keys=True)
            result["group_key"] = hashlib.sha256(key.encode()).hexdigest()
        return result

    def _normalize(self, values):
        # A plan-only request must never start an expensive whole-song generation.
        plan_only = values.get("music") is False and values.get("abc") is False
        if (self.step10 or self.yue2 or self.step_dit or getattr(self, "audiocpp", None)) and (
            plan_only or values.get("plan_caption") or values.get("plan_caption_prompt")
        ):
            raise ValueError("Plan editing requires Flash")
        if "reference_id" in values and not self.step_dit:
            raise ValueError("Direct source audio requires ACE-Step 1.5. Use a score for Flash or YuE2")
        if values.get("think") is False and not self.step_dit:
            raise ValueError("Generation without thinking requires ACE-Step 1.5")
        if getattr(self, "audiocpp", None):
            return self.pipeline.normalize(values)
        if self.step10:
            from .backend.step10.pipeline import normalize

            return normalize(values)
        if self.yue2:
            from .backend.yue2.native import normalize

            return normalize(values)
        if self.step_dit:
            from .backend.step15.pipeline import normalize

            return normalize(values, self.args.step_lm, self.step_dit, self.root, vae=self.step_vae)
        normalized = validate_options({**values, "fixed_window": self.args.fixed_window})
        if normalized.get("hissyfilter") and not self.info.get("hissyfilter"):
            raise ValueError(NO_HISSYFILTER)
        # Custom workers can supply the depth they actually loaded in the ready message.
        depth = self.info.get("loop_depth")
        if depth is None and not self.args.commands:
            from .lm.loop_config import loop_depth

            depth = loop_depth()
        revision = {"precision": self.info.get("flash_precision")}
        if depth is not None:
            normalized["loop_depth"] = revision["loop_depth"] = depth
        if self.info.get("flash_precision"):
            normalized["flash_precision"] = self.info["flash_precision"]
        # This mirrors Pipeline.run_group's compatibility contract in one model-owned place.
        compatible = json.dumps(
            [
                normalized["sampling"],
                normalized["concurrency"],
                normalized.get("flash_precision"),
            ],
            sort_keys=True,
        )
        return dict(
            options=normalized,
            batch_count=int(values.get("batch") or 1),
            schema=1,
            model_revision=revision,
            group_key=hashlib.sha256(compatible.encode()).hexdigest(),
            capacity=min(normalized["concurrency"], self.info["max_batch"]),
        )

    def computation(self, spec):
        session = Computation(self.root, spec["options"], spec["id"], spec["attempt"], self.publish)
        session.started -= spec.get("elapsed", 0.0)
        if spec.get("checkpoint"):
            session.load(spec["checkpoint"])
        return session

    def execute(self, sessions):
        log.info(
            "assignment: {} song(s), seeds {}", len(sessions), [session.options.get("seed") for session in sessions]
        )
        try:
            with self.device_lock:
                if len(sessions) > 1:
                    self.pipeline.run_group(sessions)
                else:
                    self.pipeline.run(sessions[0])
        except Exception as error:
            log.opt(exception=error).error("assignment failed: {}", error)
            for session in sessions:
                session.status = "failed"
                session.fact("progress", data={"event": "error", "message": str(error)})
        finally:
            with self.lock:
                self.executions = {}
            for session in sessions:
                if not session.finished:
                    session.fact("finished", outcome=session.status)
                    session.finished = True
            # The whole batch has drained, including model reader threads.
            self.publish(dict(version=PROTOCOL, kind="idle"))

    def handle(self, op, data):
        """Dispatch local model operations; HTTP and job admission remain in Rust."""
        if op == "hello":
            return {"protocol": PROTOCOL, "info": self.capabilities()}
        if op == "normalize":
            return self.normalize(data)
        if op == "normalize_next":
            # Keep the original collision rule for random draws. Apply it
            # before model-specific seed validation and duration selection.
            values = data["input"]
            seed = resolve_seed(values.get("seed"))
            if seed == data["first_seed"]:
                seed += data["index"]
            return self.normalize(dict(values, seed=seed))
        if op == "start":
            return self.start_assignment(data)
        if op == "cancel":
            return self.cancel_assignment(data)
        if op == "import":
            return self.legacy_metadata(data)
        if op == "validate":
            # Restore on first access; a malformed PCM file or latent is reported as an error.
            try:
                if data.get("checkpoint"):
                    self.computation(data)
                elif data["options"].get("upload") or data.get("audio_only"):
                    if (self.root / data["id"] / "audio.f32").stat().st_size != data["samples"] * 8:
                        raise ValueError("stored PCM length does not match the saved cursor")
                else:
                    return {"missing": True}
            except FileNotFoundError:
                return {"missing": True}
            return {"missing": False}
        if self.whole_song and op in ("initialize", "retake", "encode", "profile", "profile_options", "profile_validate"):
            raise ValueError("This operation requires Flash")
        if op == "retake":
            return self.retake(data)
        if op == "encode":
            # One at a time: the caller runs them on a single thread.
            self.encoding = True
            try:
                return self.encode(data)
            finally:
                self.encoding = False
        if op in ("initialize", "profile") and self.encoding:
            raise ValueError("Wait until the uploaded song has been encoded")
        if op == "initialize":
            return self.initialize(data)
        if op in ("profile_options", "profile_validate"):
            from .profile.selection import catalog, validate

            options = catalog(self.launch_args)
            return options if op == "profile_options" else validate(data, options)
        if op == "profile":
            return self.measure_profile(data["id"], data.get("full", False), data.get("selection"))
        if op == "wake":
            if self.info["readiness"] == "cold":
                self.info["readiness"] = "warming"
                self.warmup_started = perf_counter()
                self.thread = Thread(target=self.bootstrap)
                self.thread.start()
            return {"accepted": True}
        if op == "pcm":
            # Each range reads committed samples and has its own destination file.
            # An export or transcription can hold media_lock for minutes.
            return self.media(op, data)
        if op == "separate_cancel":
            return {"cancelled": self.cancel_tool()}
        if op == "separate":
            with self.separation_lock:
                self.tool_cancelled.clear()
                return self.separate(data)
        if op == "track_task":
            # One audio.cpp model process at a time, the same lock as separation.
            with self.separation_lock:
                self.tool_cancelled.clear()
                return self.track_task(data)
        with self.media_lock:
            return self.media(op, data)

    def start_assignment(self, data):
        """Run only the group assigned by Rust; this adapter has no pending queue."""
        with self.lock:
            if self.executions:
                raise ValueError("Executor already has an assignment")
            if self.info["readiness"] != "ready":
                raise ValueError("Models are not ready")
            log.info("starting an assignment of {} song(s)", len(data["jobs"]))
            sessions = [self.computation(spec) for spec in data["jobs"]]
            for session, spec in zip(sessions, data["jobs"]):
                session.cancelled.clear()
                if spec.get("cancel"):
                    session.cancelled.set()
            self.executions = {s.id: s for s in sessions}
            self.thread = Thread(target=self.execute, args=(sessions,))
            self.thread.start()
        return {"accepted": True}

    def cancel_assignment(self, data):
        """Cancel the matching execution attempt without touching a later resume."""
        with self.lock:
            session = self.executions.get(data["id"])
            if session and session.attempt == data["attempt"]:
                session.request_cancel()
        return {"accepted": True}

    def legacy_metadata(self, data):
        """Read the headers of songs saved before session.json existed; Rust imports their service metadata."""
        records = []
        paths = sorted(path for path in self.root.glob("*/state.npz") if path.parent.name > data.get("after", ""))
        for path in paths[:32]:
            try:
                header = Session.saved_metadata(path)
                records.append({**header, "state": None, "updated": path.stat().st_mtime})
            except (ValueError, OSError, KeyError):
                continue
        return {
            "records": records,
            "next": paths[31].parent.name if len(paths) > 32 else None,
        }

    def retake(self, data):
        """Use Session.fork/fork_score unchanged, with the branch ID allocated by Rust."""
        # Session.fork takes the live computation lock before copying its cursor/audio.
        # Rust cancels the source only after this snapshot succeeds.
        with self.lock:
            source = self.executions.get(data["source"]["id"])
        if source is None:
            source = self.computation(data["source"])
        if source.options.get("upload"):
            self.prepare_upload(source)
        if data.get("hissyfilter") is not None:
            source.options = self.with_hissyfilter(source.options, data["hissyfilter"])
        source.branch_spec = (data["id"], data["attempt"])
        if data.get("rerender"):
            branch = source.rerender(self.root, data["seed"])
        elif "abc_prefix" in data:
            branch = source.fork_score(self.root, data["seed"], str(data["abc_prefix"]))
            if "music" in data:
                branch.options["music"] = bool(data["music"])
                branch.save()
        else:
            branch = source.fork(
                self.root,
                data["seed"],
                float(data["seconds"]),
                overrides={key: data[key] for key in ("duration", "max_duration") if key in data},
            )
        return {
            "options": branch.options,
            "checkpoint": branch.checkpoint.name,
            "samples": branch.timeline.committed,
        }

    def with_hissyfilter(self, options, strength):
        """A copy of the options with another filter strength; the source song keeps its own."""
        if float(strength) and not self.info.get("hissyfilter"):
            raise ValueError(NO_HISSYFILTER)
        return {**options, "hissyfilter": strength}

    def prepare_upload(self, source):
        """Give an encoded upload the plan and model settings a new version of it starts from."""
        from .cover.encoded import describe

        if not (source.state or {}).get("music_tokens"):
            raise ValueError("Encode the uploaded song first")
        source.state = describe(source.state, source.options)
        options = {key: value for key, value in source.options.items() if key != "upload"}
        # Any model can continue it, so the version records the one that is loaded.
        settings = self._normalize({**options, "abc": False, "music": True})["options"]
        for slot in ("lora", "dit_lora"):
            if self.info.get(slot):
                settings[slot] = self.info[slot]
        source.options = settings

    def encode(self, data):
        """Audio latents and music tokens of an uploaded song, saved as its checkpoint."""
        from .backend import AUDIO_ENCODER, ENCODER_FILES, encoder_backend
        from .cover.encoded import MAX_FRAMES, encoded_state

        directory = self.root / data["id"]
        folder = self.args.models / AUDIO_ENCODER
        language_model = self.args.models / "lm"
        needed = [folder / name for name in ENCODER_FILES]
        needed += [language_model / "model.safetensors", language_model / "loop" / "weights.safetensors"]
        missing = [str(path) for path in needed if not path.is_file()]
        if missing:
            raise ValueError(
                f"Install the audio encoder first: acemusic setup --audio-encoder (missing {', '.join(missing)})"
            )
        if data["samples"] > MAX_FRAMES * SAMPLES_PER_FRAME:
            raise ValueError(f"A song of up to {MAX_FRAMES // FRAME_RATE} seconds can be encoded")
        backend = encoder_backend(self.args.audio_python)
        if backend is None:
            raise ValueError("The audio encoder needs PyTorch or MLX, which this Python environment lacks")
        with TemporaryDirectory(prefix="encode-", dir=directory) as temporary:
            out = Path(temporary) / "encoded.npz"
            text = Path(temporary) / "text.json"
            text.write_text(
                json.dumps({name: data["options"].get(name) or "" for name in ("caption", "lyrics")}),
                encoding="utf-8",
            )
            command = [
                str(self.args.audio_python), "-m", "acemusic.backend.song_encoder", "--backend", backend,
                "--audio", str(directory / "audio.f32"), "--encoder", str(folder),
                "--decoder", str(self.args.decoder or self.args.models / "decoder"),
                "--lm", str(language_model), "--text", str(text), "--out", str(out),
            ]  # fmt: skip
            if self.args.audio_device:
                command += ["--device", self.args.audio_device]
            started = perf_counter()
            with self.device_lock:
                if self.info["readiness"] != "ready" or self.pipeline is None:
                    raise ValueError("Models are not ready")
                self.run_encoder(command)
            with np.load(out, allow_pickle=False) as encoded:
                latent, tokens, first = encoded["latent"], encoded["tokens"], int(encoded["first"])
                encoder_seconds, tokenizer_seconds = (float(value) for value in encoded["seconds"])
        frames = -(-data["samples"] // SAMPLES_PER_FRAME)
        if latent.shape != (frames, 128) or tokens.shape != (frames,):
            raise RuntimeError("The audio encoder returned another length than the song's")
        # The checkpoint is read back by Retake; Rust commits its name with the song.
        song = Computation(self.root, data["options"], data["id"], data["attempt"], lambda _: None)
        song.timeline.latent = latent.astype(np.float32, copy=False)
        song.timeline.committed = data["samples"]
        song.state = encoded_state(tokens, first)
        song.status, song.finished = "complete", True
        song.save()
        log.info("encoded {} frames in {:.1f} s", frames, perf_counter() - started)
        return {
            "checkpoint": song.checkpoint.name,
            "frames": frames,
            "encoder_seconds": round(encoder_seconds, 2),
            "tokenizer_seconds": round(tokenizer_seconds, 2),
            "seconds": round(perf_counter() - started, 2),
        }

    def run_encoder(self, command):
        """Run the encoder beside the resident models, or in their place when the GPU is full."""
        from .backend.song_encoder import OUT_OF_MEMORY

        def attempt():
            if self.shutting_down.is_set():
                raise RuntimeError("The service is stopping")
            self.encoder = subprocess.Popen(
                command, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True,
                encoding="utf-8", errors="replace", env=child_environment(), creationflags=NO_WINDOW,
            )  # fmt: skip
            try:
                _, errors = self.encoder.communicate()
                return self.encoder.returncode, errors.strip().splitlines()
            finally:
                self.encoder = None

        resident = list(self.pipeline.workers)
        # macOS swaps before Metal refuses memory, so a small Mac makes room first.
        code, errors = (OUT_OF_MEMORY, []) if resident and small_mac() else attempt()
        # Metal ends the process itself when a command buffer runs out.
        if code and "Insufficient Memory" in " ".join(errors):
            code = OUT_OF_MEMORY
        if code == OUT_OF_MEMORY and resident:
            log.info("the GPU has no room beside the resident models; unloading them to encode the song")
            self.pipeline.stop(*resident)
            try:
                code, errors = attempt()
            finally:
                self.pipeline.start(*resident)
                for worker in dict.fromkeys(self.pipeline.workers.values()):
                    worker.wait_ready()
        if code:
            raise RuntimeError("Audio encoder: " + (" ".join(errors[-3:]) or f"exit status {code}"))

    def initialize(self, data):
        """Apply the selected MLX precision and restore the previous models on failure."""
        if self.executions:
            raise ValueError("Pause or stop the current generation first")
        bits = data["weight_bits"]
        if type(bits) is not int or bits not in (4, 8, 16):
            raise ValueError("Choose BF16, 8-bit or 4-bit")
        if not self.pipeline.can_initialize:
            raise ValueError("This service cannot change the model precision")
        log.info("applying {}-bit MLX model weights", bits)
        previous = self.pipeline.workers.pop("lm", None)
        self.warmup_started = perf_counter()
        self.warmup_finished = None
        previous_bits = self.args.bits or 4
        if previous is not None:
            precision = (previous.ready or {}).get("weight_precision")
            if precision:
                previous_bits = 16 if precision == "BF16" else int(precision.split("-")[0])
            previous.close()
        try:
            try:
                self.pipeline.workers["lm"] = self.warm_lm(bits)
                self.args.bits = bits
            except Exception as error:
                log.opt(exception=error).error(
                    "MLX model reload failed at {}-bit weights: {}; restoring {}-bit weights",
                    bits,
                    error,
                    previous_bits,
                )
                self.pipeline.workers["lm"] = self.warm_lm(previous_bits)
            self.refresh_info()
            self.info["readiness"] = "ready"
        except Exception:
            self.info["readiness"] = "failed"
            raise
        finally:
            self.warmup_finished = perf_counter()
            self.publish(dict(version=PROTOCOL, kind="capabilities", data=self.capabilities()))
        return self.info

    def warm_lm(self, bits):
        """Exercise the replacement LM before returning it to Rust's scheduler."""
        worker = self.pipeline.open_lm(bits)
        try:
            preset = json.loads((Path(__file__).parent / "data" / "warmup.json").read_text())
            options = validate_options(dict(preset, abc=False, music=True, seed=831001, duration=1.28))
            with TemporaryDirectory(prefix="lm-warmup-", dir=self.root.parent) as folder:
                worker.send(dict(options=options, state=None, cancel=str(Path(folder) / "cancel")))
                while True:
                    reply = worker.read()
                    if reply.get("event") == "error":
                        raise RuntimeError(reply.get("message", "LM warmup failed"))
                    if reply.get("event") == "result":
                        if reply.get("status") != "complete":
                            raise RuntimeError("LM warmup did not finish")
                        return worker
        except Exception:
            worker.close()
            raise

    def measure_profile(self, run_id, full=False, selection=None):
        """Lend an idle device to the isolated measurement process, then restore its models."""
        if self.thread:
            self.thread.join()
        folder = self.root.parent / "profiles" / run_id
        marker = folder / "cancel"
        self.profile_cancel = marker
        restore = self.info["readiness"] == "ready"
        previous = self.info.copy()
        if self.pipeline:
            self.pipeline.close()
            self.pipeline = None
        command = [sys.executable, "-m", "acemusic.profile", "--cancel", str(marker)]
        if selection:
            command.extend(["--selection", json.dumps(selection)])
        if full:
            command.append("--full")
        for name in (
            "models",
            "target",
            "drafter",
            "dit",
            "decoder",
            "backend",
            "audio_device",
            "ar_python",
            "audio_python",
            "kv_cache_memory_bytes",
            "gpu_memory_utilization",
            "commands",
        ):
            value = getattr(self.launch_args, name)
            if value is not None:
                command.extend(["--" + name.replace("_", "-"), str(value)])
        result = None
        try:
            with subprocess.Popen(
                command,
                stdout=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                env=child_environment(),
                creationflags=NO_WINDOW,
            ) as child:
                for line in child.stdout:
                    packet = json.loads(line)
                    if packet["event"] == "result":
                        result = packet["data"]
                    else:
                        self.publish(dict(version=PROTOCOL, kind="profile", id=run_id, **packet))
                if child.wait() != 0 or result is None:
                    raise RuntimeError("Benchmark process exited before finishing; check the service log")
        finally:
            self.profile_cancel = None
            if restore and not self.shutting_down.is_set():
                self.publish(
                    dict(version=PROTOCOL, kind="profile", id=run_id, event="progress", data={"phase": "restore"})
                )
                # The user may have changed the resident MLX precision since service startup.
                if previous.get("lm_backend") == "mlx":
                    bits = {"4-bit": 4, "8-bit": 8, "BF16": 16}.get(previous["flash_precision"])
                    if bits is not None:
                        self.args.bits = bits
                self.info["readiness"] = "warming"
                self.warmup_started = perf_counter()
                self.warmup_finished = None
                self.bootstrap()
        if restore and self.info["readiness"] != "ready":
            result["restore_error"] = "Could not restore the resident models; check the service log"
        return result

    def _playback_gain(self, recording: Path, audio: np.ndarray) -> float:
        """Measure a finished song once across the player's range requests."""
        from .audio_output import track_gain

        stat = recording.stat()
        key = (recording, stat.st_ino, stat.st_size, stat.st_mtime_ns, len(audio))
        if key not in self.playback_gains:
            gain = track_gain(audio)
            # Bound the cache even when a service stays up across many library visits.
            if len(self.playback_gains) >= 64:
                self.playback_gains.pop(next(iter(self.playback_gains)))
            self.playback_gains[key] = gain
        return self.playback_gains[key]

    def remember_tool(self, server):
        """Called with each audio.cpp server of a Studio task before it starts."""
        if self.tool_cancelled.is_set():
            # A cancel between two pieces: start no more servers.
            raise RuntimeError("Cancelled")
        self.separation_server = server

    def cancel_tool(self):
        """Stop the running Studio task now: kill its audio.cpp server mid-chunk."""
        self.tool_cancelled.set()
        server = self.separation_server
        if server is not None:
            server.interrupt()
        return server is not None

    def separate(self, data):
        """Stems of one song through a private audio.cpp `sep` server (Rust picks the recipe and build)."""
        from .audio_output import committed_pcm
        from .backend.audiocpp import separate
        from . import progress, stems as stem_files

        directory = self.root / data["id"]
        audio = committed_pcm(directory / "audio.f32")[: data["samples"]]
        if not len(audio):
            raise ValueError("This song has no audio yet")
        output = directory / data["folder"]
        started = perf_counter()

        def remember(server):
            self.remember_tool(server)

        try:
            with TemporaryDirectory(prefix="ace-sep-") as temp, progress.track(directory, "sep", [("separate", 1)]) as tracked:
                tracked.step("separate")
                stems = separate(data["recipe"], data["server"], np.array(audio), temp, remember)
        finally:
            self.separation_server = None
        seconds = perf_counter() - started
        written, scale = stem_files.write(stems, output)
        metadata = data.get("metadata") or {}
        try:
            bpm = float(metadata.get("bpm") or 0) or None
            beats = int(str(metadata.get("timesignature") or "4").split("/")[0])
        except (TypeError, ValueError):
            bpm, beats = None, 4
        return {
            "stems": written,
            "scale": scale,
            # The listening gain of the song: the page and exports apply it to stems as well,
            # so switching between the song and its stems keeps the same loudness.
            "gain": round(self._playback_gain(directory / "audio.f32", audio), 6),
            "sections": stem_files.sections(audio, bpm=bpm, beats=beats),
            "seconds": round(seconds, 2),
            "duration": round(len(audio) / 48000, 3),
        }

    def track_audio(self, directory, source, length):
        """A track at the song's level: the song itself, one of its stems, or another song's.

        `source` is {"song": True} or {"file": path relative to the library, "scale": s}.
        """
        from .audio_output import committed_pcm
        from . import stems as stem_files

        if source.get("file"):
            path = (self.root / source["file"]).resolve()
            if self.root.resolve() not in path.parents:
                raise ValueError("Track outside the library")
            if path.suffix == ".f32":
                return np.array(committed_pcm(path)[: source.get("samples") or None])
            return stem_files.read(path, source.get("scale") or 1.0, length)
        return np.array(committed_pcm(directory / "audio.f32")[:length])

    def track_task(self, data):
        """Transcription, lyrics or a new voice for one track through a private audio.cpp server."""
        from .backend import audiocpp as cpp
        from . import midi, progress
        from . import stems as stem_files

        directory = self.root / data["id"]
        length = int(data["samples"])
        recipe = data["recipe"]
        kind = recipe["kind"]
        track = data["track"]
        started = perf_counter()

        def remember(server):
            self.remember_tool(server)

        # Each step's share of the bar, from measured times on a three-minute song.
        steps = {
            "midi": [("transcribe", 9), ("filter", 1)] if data.get("vocal") else [("transcribe", 1)],
            "asr": [("lyrics", 1)],
            "svc": [("convert", 1)],
            "svs": [("notes", 2), ("reference_notes", 2), ("sing", 6)],
        }.get(kind, [(kind, 1)])
        try:
            with TemporaryDirectory(prefix="ace-track-") as temp, progress.track(directory, kind, steps) as tracked:
                audio = self.track_audio(directory, data["source"], length)
                if kind == "midi":
                    tracked.step("transcribe")
                    data_midi = cpp.transcribe(recipe, data["server"], audio, temp, remember)
                    parsed = midi.read(data_midi)
                    filtered = None
                    if data.get("vocal"):
                        # A vocal keeps its voice part and the notes inside sung passages.
                        count = sum(len(part["notes"]) for part in parsed["parts"])
                        voices = midi.voice_parts(parsed["parts"])
                        tracked.step("filter")
                        sung, method = cpp.voiced(recipe.get("vad"), data["server"], audio, temp, remember)
                        parts = midi.sung(voices, sung)
                        filtered = {
                            "method": method,
                            "notes": count,
                            "voice": sum(len(part["notes"]) for part in voices),
                            "kept": sum(len(part["notes"]) for part in parts),
                            "dropped_parts": [part["name"] for part in parsed["parts"] if part not in voices],
                            "voiced_seconds": round(float(sung.sum()) / 100, 1),
                        }
                        parsed = {**parsed, "parts": parts}
                        data_midi = midi.write(parts)
                    folder = directory / "notes"
                    folder.mkdir(exist_ok=True)
                    (folder / f"{track}.mid").write_bytes(data_midi)
                    record = {
                        "model": data["model"], "family": recipe["family"], "license": data.get("license"),
                        "seconds": round(perf_counter() - started, 2), **parsed,
                    }
                    if filtered:
                        record["vocal"] = filtered
                    (folder / f"{track}.json").write_text(json.dumps(record), encoding="utf-8")
                    return {
                        "parts": len(parsed["parts"]),
                        "notes": sum(len(part["notes"]) for part in parsed["parts"]),
                        "seconds": record["seconds"],
                        **({"voiced": filtered} if filtered else {}),
                    }
                if kind == "asr":
                    from . import lyrics

                    # Qwen3-ASR plans its chunks with Silero VAD before it recognizes them.
                    tracked.step("lyrics", lead=("vad", 0.1))
                    heard = cpp.lyrics(
                        recipe, data["server"], audio, temp, remember, recipe.get("vad"), data.get("language")
                    )
                    record = {
                        "model": data["model"], "family": recipe["family"], "license": data.get("license"),
                        "seconds": round(perf_counter() - started, 2), "language": heard["language"],
                        "text": heard["text"], "lines": lyrics.lines(heard["text"], heard["words"]),
                        "words": heard["words"],
                    }
                    folder = directory / "lyrics"
                    folder.mkdir(exist_ok=True)
                    (folder / f"{track}.json").write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
                    return {"lines": len(record["lines"]), "seconds": record["seconds"]}
                if kind == "svc":
                    reference = stem_files.reference(
                        self.track_audio(directory, data["reference"], None), data.get("reference_seconds") or 30
                    )
                    tracked.step("convert")
                    voice = cpp.convert(recipe, data["server"], audio, reference, temp, remember, data.get("options"))
                    voice = stem_files.match_level(voice, audio)
                    written = stem_files.write_one(voice, directory / "stems", data["output"], data.get("scale") or 1.0)
                    return {**written, "seconds": round(perf_counter() - started, 2)}
                if kind == "svs":
                    return self.sing(data, directory, audio, length, temp, remember, started, tracked)
                raise ValueError(f"Unsupported track task {kind}")
        finally:
            self.separation_server = None

    def sing(self, data, directory, vocal, length, temp, remember, started, tracked):
        """The vocal sung again by a singing synthesis model, on the vocal's own notes.

        ROSVOT reads the notes and word boundaries of the vocal and of the reference
        voice; the lyrics are placed on those words. The reference is the best sung
        segment of its vocal, with its own song's lyrics.
        """
        from .backend import audiocpp as cpp
        from . import singing, stems as stem_files

        notes_recipe, notes_server = data["notes_recipe"], data["notes_server"]
        # Lyrics are checked before any model runs.
        lines, voice_lines = singing.syllables(data["lyrics"]), singing.syllables(data["reference_lyrics"])
        tracked.step("notes")
        target_notes = cpp.sung_notes(notes_recipe, notes_server, vocal, temp, remember)
        target = singing.segments(singing.align(target_notes, lines), length / 48000)
        voice = self.track_audio(directory, data["reference"], None)
        tracked.step("reference_notes")
        voice_notes = cpp.sung_notes(notes_recipe, notes_server, voice, temp, remember)
        voice_segments = singing.segments(
            singing.align(voice_notes, voice_lines), len(voice) / 48000
        )
        prompt, start, end = singing.reference(voice_segments)
        # The model counts the score's frames from its rounded durations, which can end a
        # frame past the segment; it trims the extra 0.1 s itself.
        clip = cpp.fit(voice[int(start * 48000) : int((end + 0.1) * 48000)], int((end - start + 0.1) * 48000))
        tracked.step("sing")
        sung = cpp.synthesize(
            data["recipe"], data["server"], clip, [prompt], target, length, temp, remember, data.get("options")
        )
        sung = stem_files.match_level(sung, vocal)
        written = stem_files.write_one(sung, directory / "stems", data["output"], data.get("scale") or 1.0)
        return {
            **written,
            "seconds": round(perf_counter() - started, 2),
            "segments": len(target),
            "notes": sum(len(s["note_type"].split()) for s in target),
            "reference_seconds": round(end - start, 2),
        }

    def media(self, op, data):
        # These are computations over Rust-selected files, with no library/settings writes.
        from .audio_output import (
            committed_pcm,
            write_audio,
            write_pcm_range,
        )
        from .cover.library import SheetSage2, decode_audio, read_tags, environment_python
        from .artwork import cover_pixels, png

        if op == "cover_check":
            folder = Path(data["folder"]).expanduser().resolve()
            result = {"folder": str(folder), "python": str(environment_python(folder))}
            try:
                report = SheetSage2().run(folder, "--check")
                result.update(report, ready=bool(report.get("ok")))
                if not result["ready"]:
                    result["error"] = "Missing " + ", ".join(report.get("missing", []))
            except (ValueError, RuntimeError, OSError) as error:
                result.update(ready=False, error=str(error))
            return result
        directory = self.root / data["id"]
        if op == "upload":
            content = (directory / "upload").read_bytes()
            audio = decode_audio(content)
            tags = read_tags(content)
            options = validate_options({"caption": tags["title"] or data["name"]})
            options.update(
                upload=data["name"],
                caption=tags["caption"],
                lyrics=tags["lyrics"],
            )
            audio.astype("<f4").tofile(directory / "audio.f32")
            return {
                "options": options,
                "samples": len(audio),
                "title": tags["title"] or Path(data["name"]).stem,
            }
        recording = directory / "audio.f32"
        audio = (
            committed_pcm(recording)[: data.get("samples", 0)] if recording.exists() else np.empty((0, 2), dtype="<f4")
        )
        if op == "export":
            path = directory / data["file"]
            write_audio(audio, path, data["format"], raw=bool(data.get("raw")))
            return {"file": path.name}
        if op == "reference":
            # A voice reference uploaded for one song, kept as 48 kHz stereo float PCM.
            folder = directory / "references"
            content = (folder / f"{data['file']}.upload").read_bytes()
            try:
                pcm = decode_audio(content)
            finally:
                (folder / f"{data['file']}.upload").unlink(missing_ok=True)
            if len(pcm) > 48000 * 600:
                raise ValueError("A voice reference must be shorter than 10 minutes")
            pcm.astype("<f4").tofile(folder / f"{data['file']}.f32")
            return {"samples": len(pcm), "seconds": round(len(pcm) / 48000, 2)}
        if op == "mixdown":
            # A new version of a song: chosen tracks at their volumes, written as a library recording.
            mix = np.zeros((int(data["samples"]), 2), dtype="float32")
            for part in data["tracks"]:
                mix += self.track_audio(directory, part["source"], len(mix)) * np.float32(part["volume"])
            target = self.root / data["target"]
            mix.astype("<f4").tofile(target / "audio.f32")
            return {"samples": len(mix), "peak": round(float(np.abs(mix).max()) if len(mix) else 0.0, 4)}
        if op == "track_export":
            # One stored track at the song's level, through the song's own listening gain.
            from . import stems as stem_files

            track = stem_files.read(directory / data["track"], data.get("scale") or 1.0, len(audio) or None)
            path = directory / data["file"]
            gain = data.get("gain") or (self._playback_gain(recording, audio) if len(audio) else 1.0)
            write_audio(track, path, data["format"], gain)
            return {"file": path.name}
        if op == "pcm":
            gain = self._playback_gain(recording, audio) if data["track"] and len(audio) else None
            path = directory / data["file"]
            write_pcm_range(audio, path, data["start"], data["end"], gain)
            return {"file": path.name}
        if op == "cover":
            path = directory / data["file"]
            path.write_bytes(png(cover_pixels(data.get("seed"), audio)))
            return {"file": path.name}
        if op == "visuals":
            path = directory / data["file"]
            # Uploads have no time of their own: seconds is then 0.
            written = {**model_data(directory, data.get("checkpoint")), "seconds": data.get("seconds") or 0}
            path.write_text(json.dumps(written), encoding="utf-8")
            return {"file": path.name}
        if op == "score":
            if data.get("checkpoint"):
                header = Session.saved_metadata(directory / data["checkpoint"])
                own = (header.get("state") or {}).get("abc")
                if own:
                    return {
                        "abc": own.strip(),
                        "source": "song",
                        "seconds": len(audio) / 48000,
                    }
            folder = self.root.parent / "cover-sources" / data["id"]
            folder.mkdir(parents=True, exist_ok=True)
            if data.get("stem"):
                # A separated stem is transcribed from its own file in the song's folder.
                source = directory / data["stem"]
                folder = folder / source.stem
                folder.mkdir(exist_ok=True)
                if source.suffix == ".opus":
                    # Transcription tools read WAV everywhere; Opus support varies with their FFmpeg.
                    from . import stems as stem_files
                    import soundfile as sf

                    decoded = folder / "stem.wav"
                    sf.write(str(decoded), stem_files.read(source, data.get("scale") or 1.0).clip(-1, 1), 48000, subtype="PCM_24")
                    source = decoded
            else:
                source = folder / "song.flac"
                write_audio(audio, source, "flac")
            result = SheetSage2().run(
                Path(data["folder"]),
                "--audio",
                str(source),
                "--out",
                str(folder / "sheetsage2"),
            )
            if result.get("abc_error") or not result.get("abc"):
                raise ValueError(f"SheetSage2 wrote no score: {result.get('abc_error') or 'no ABC'}")
            reply = {
                "abc": result["abc"].strip(),
                "source": "sheetsage2",
                "seconds": len(audio) / 48000,
                "transcribe_seconds": result["transcribe_seconds"],
            }
            if data.get("stem"):
                # The piano roll uses SheetSage2's notes in seconds, not the score's beat grid.
                reply["notes"] = timed_notes(folder / "sheetsage2" / "melody_full.lab")
            return reply
        raise ValueError(f"Unknown engine operation: {op}")

    def close(self):
        with self.lock:
            for session in self.executions.values():
                session.request_cancel()
        if self.thread:
            self.thread.join()
        if self.pipeline:
            self.pipeline.close()


def protocol_output():
    """Reserve the supervisor pipe before any inference worker starts."""
    # A spawned vLLM engine inherits descriptor 1 even if sys.stdout is
    # reassigned. Keep its native diagnostics out of the JSON Lines protocol.
    sys.stdout.flush()
    output = os.fdopen(os.dup(sys.stdout.fileno()), "w", encoding="utf-8", errors="backslashreplace")
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    sys.stdout = sys.stderr
    return output


def main():
    # Model workers inherit this process's error mode on Windows.
    noninteractive_dll_errors()
    parser = argparse.ArgumentParser(description=__doc__)
    add_model_arguments(parser)
    model = parser.add_mutually_exclusive_group()
    model.add_argument("--audiocpp")
    model.add_argument("--step10", action="store_true")
    model.add_argument("--yue2", action="store_true")
    parser.add_argument("--step-lm", choices=("4B", "0.6B"), default="4B")
    parser.add_argument("--step-vae", choices=("official", "scragvae"), default="official")
    model.add_argument("--step-dit", choices=("turbo", "sft", "xl-turbo", "xl-sft"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--commands", type=Path)
    parser.add_argument("--lora", type=Path)
    parser.add_argument("--lora-scale", type=float, default=1.0)
    parser.add_argument("--dit-lora", type=Path)
    parser.add_argument("--dit-lora-scale", type=float, default=1.0)
    parser.add_argument("--fixed-window", action="store_true")
    args = parser.parse_args()
    # The service reads this protocol as UTF-8 on every platform, and its log keeps the
    # diagnostics of any script a caption or a model message can contain.
    utf8_streams()
    # Diagnostics go to stderr, which the service keeps in its log; stdout is the protocol.
    configure("engine")
    output = protocol_output()
    requests = sys.stdin.buffer
    if os.name == "nt":
        # Read the supervisor's requests from a private handle and leave the null device as
        # standard input. Windows makes every other query of a pipe wait while one thread
        # reads it, and this thread reads it all the time: the first import of SciPy in a
        # media thread (its runtime looks at standard input) and the start of any child
        # Python that inherited the pipe then waited for the supervisor's next request.
        requests = os.fdopen(os.dup(0), "rb")
        null = os.open(os.devnull, os.O_RDONLY)
        os.dup2(null, 0)
        os.close(null)
    write_lock = Lock()

    def publish(message):
        line = json.dumps(message, ensure_ascii=False, allow_nan=False)
        if len(line.encode()) > MAX_MESSAGE:
            raise ValueError("Engine message exceeds 4 MiB")
        with write_lock:
            output.write(line + "\n")
            output.flush()

    # The OS lock prevents a replacement from loading models before an orphan exits.
    args.out.mkdir(parents=True, exist_ok=True)
    engine_lock = (args.out / "engine.lock").open("a+")
    if os.name == "nt":
        import msvcrt

        engine_lock.seek(0)
        if not engine_lock.read(1):
            engine_lock.write("0")
            engine_lock.flush()
        engine_lock.seek(0)
        msvcrt.locking(engine_lock.fileno(), msvcrt.LK_NBLCK, 1)
        # EOF also covers a supervisor dying before assigning its Windows Job Object.
        acknowledgement = requests.readline(MAX_MESSAGE + 1)
        if json.loads(acknowledgement or b"{}").get("op") != "supervised":
            raise RuntimeError("Rust supervisor exited before executor startup")
    else:
        import fcntl

        fcntl.flock(engine_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    parent = int(os.environ.get("ACEMUSIC_SUPERVISOR_PID", os.getppid()))
    # Not on Windows: a virtual environment's python.exe is a launcher, so this process's
    # parent is that launcher and never the supervisor. The acknowledgement above and the
    # supervisor's Job Object cover the same case there.
    if os.name != "nt" and os.getppid() != parent:
        raise RuntimeError("Rust supervisor exited before executor startup")

    def watch_parent():
        while os.getppid() == parent:
            time.sleep(0.25)
        # Rust owns our dedicated process group. A killed supervisor cannot run cleanup.
        os.killpg(os.getpgrp(), signal.SIGTERM)

    if os.name != "nt":
        Thread(target=watch_parent, daemon=True).start()
    executor = Executor(args, publish)
    if os.environ.get("ACEMUSIC_DEFER_MODELS") == "1":
        executor.info["readiness"] = "cold"
    else:
        executor.thread = Thread(target=executor.bootstrap)
        executor.thread.start()
    # Bound slow media work separately, leaving cancellation input responsive during transcription.
    slow = ThreadPoolExecutor(max_workers=2, thread_name_prefix="media")
    # Keep playback available even when both media workers are occupied. Serialize
    # ranges so a cold song computes its gain once and only one PCM block is mixed at a time.
    playback = ThreadPoolExecutor(max_workers=1, thread_name_prefix="playback")
    # Studio tasks run for minutes. Off the reading loop, so a cancel or a shutdown is read
    # while one runs; the separation lock still lets only one audio.cpp model run at a time.
    tools = ThreadPoolExecutor(max_workers=1, thread_name_prefix="tools")

    def respond(message):
        try:
            result = executor.handle(message["op"], message.get("data", {}))
            publish(dict(version=PROTOCOL, request=message["request"], result=result))
        except Exception as error:
            publish(
                dict(
                    version=PROTOCOL,
                    request=message["request"],
                    error=str(error),
                    error_type="invalid" if isinstance(error, (ValueError, KeyError, TypeError)) else "execution",
                )
            )

    try:
        while line := requests.readline(MAX_MESSAGE + 1):
            if len(line) > MAX_MESSAGE:
                raise ValueError("Engine request exceeds 4 MiB")
            message = json.loads(line)
            if message.get("version") != PROTOCOL:
                raise ValueError("Incompatible engine protocol")
            if message["op"] == "shutdown":
                break
            if message["op"] == "pcm":
                playback.submit(respond, message)
            elif message["op"] in {"separate", "track_task", "encode"}:
                tools.submit(respond, message)
            elif message["op"] in {
                "cover_check",
                "upload",
                "export",
                "track_export",
                "reference",
                "mixdown",
                "cover",
                "visuals",
                "score",
                "initialize",
                "profile",
            }:
                # HTTP admission already bounds outstanding requests. Wait in this pool
                # instead of inventing a new business error when media work is occupied.
                slow.submit(respond, message)
            else:
                respond(message)
    finally:
        executor.shutting_down.set()
        marker = executor.profile_cancel
        if marker is not None:
            marker.touch()
        with executor.lock:
            for computation in executor.executions.values():
                computation.request_cancel()
        # Quitting stops a Studio task's model process at once instead of waiting for it.
        executor.cancel_tool()
        encoder = executor.encoder
        if encoder is not None:
            encoder.terminate()
        tools.shutdown(wait=True)
        playback.shutdown(wait=True)
        slow.shutdown(wait=True)
        executor.close()


if __name__ == "__main__":
    main()
