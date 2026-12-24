# Notice of Modification: Modified from upstream ACE-Music/ACE-Music-V1-Flash for ACE-Music-Studio (2026).
"""One song version on disk: options, token cursor, events and committed audio."""

from copy import deepcopy
import json
import math
from pathlib import Path
import re
import subprocess
from threading import Event, RLock
from time import perf_counter
from uuid import uuid4

import numpy as np

from .lm import contract
from .lm.contract import MAX_DURATION_SECONDS, code_generation_budget
from .options import validate_options
from .timeline import CONTEXT, FRAME_RATE, SAMPLE_RATE, SAMPLES_PER_FRAME, Timeline


class Session:
    """Persist a version's exact token cursor, events and committed audio."""

    def __init__(self, root: Path, options: dict, key: str | None = None):
        self.id = key or uuid4().hex
        self.directory = root / self.id
        self.directory.mkdir(exist_ok=True)
        self.options = options
        self.timeline = Timeline(options["redo"], fixed_window=options.get("fixed_window", False))
        self.state = None
        self.events = []
        self.lock = RLock()
        self.listening_lock = RLock()
        self.listening_frames = -1
        self.listening_gain = 1.0
        self.status = "created"
        self.started = perf_counter()
        self.first_pcm = False
        self._last_progress = None
        # The language model's cancel key; only the C++ runtime's native program creates and
        # watches this file. The request itself is kept in memory: ``cancelled``.
        self.cancel = self.directory / "cancel"
        self.cancelled = Event()
        # Set by the pipeline while this version's language-model job runs: forwards a cancel.
        self.on_cancel = None
        self.pcm = self.directory / "audio.f32"
        self.pcm.touch(exist_ok=True)

    def request_cancel(self):
        """Stop this version's generation: its audio loop sees it at once, its language model next."""
        with self.lock:
            if self.cancelled.is_set():
                return
            self.cancelled.set()
            if self.on_cancel is not None:
                self.on_cancel()

    def music_progress(self, count, total, first_window=None, *, finished=False):
        """Only count audio codes. A duration cap alone does not predict an ending."""
        if first_window and self.options.get("streaming", True):
            if self.timeline.committed:
                return
            total = min(first_window, total) if total else first_window
            count = min(count, total)
            stage = "first_window"
        else:
            stage = "music"
        self._report_progress(stage, count, count if finished else total)

    def dit_progress(self, step, total):
        """The scheduler may shorten a cover or start another streaming window."""
        self._report_progress("dit", step, total)

    def _report_progress(self, stage, current, total):
        now = perf_counter()
        last = self._last_progress
        # Match UI polling without sending a message per token. Never skip
        # a change of stage, a new window or the last update.
        if last and last[0] == stage and last[2] == total:
            if current == last[1] or (current > last[1] and current != total and now - last[3] < 0.2):
                return
        self._last_progress = (stage, current, total, now)
        self.emit("generation_progress", stage=stage, current=current, total=total)

    def emit(self, event: str, **fields):
        """Publish contiguous sequence numbers and the time relative to this version."""
        with self.lock:
            entry = dict(
                event=event, id=self.id, seq=len(self.events) + 1, elapsed=perf_counter() - self.started, **fields
            )
            with (self.directory / "events.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
            self.events.append(entry)

    def save(self):
        """Write recovery data without exposing a partially written cursor."""
        with self.lock:
            state_file = self.directory / "state.npz"
            tmp = self.directory / "state.tmp.npz"
            metadata = json.dumps(
                {
                    "id": self.id,
                    "options": self.options,
                    "state": self.state,
                    "status": self.status,
                    "committed": self.timeline.committed,
                    "retake": self.timeline.retake,
                },
                ensure_ascii=False,
            )
            np.savez(
                tmp,
                metadata=metadata,
                latent=self.timeline.latent,
                pending=self.timeline.pending,
                first_packet_latent=self.timeline.first_packet_latent,
            )
            tmp.replace(state_file)

    @classmethod
    def saved_metadata(cls, checkpoint_path: Path):
        """Read the history header without loading latent or PCM arrays."""
        with np.load(checkpoint_path, allow_pickle=False) as checkpoint:
            return json.loads(checkpoint["metadata"].item())

    @classmethod
    def restore(cls, root: Path, key: str):
        """Load the most recently saved pause or completion point."""
        directory = root / key
        with np.load(directory / "state.npz", allow_pickle=False) as checkpoint:
            saved = json.loads(checkpoint["metadata"].item())
            version = cls(root, saved["options"], key)
            version.state = saved["state"]
            version.timeline.latent = checkpoint["latent"]
            version.timeline.validate_latent()
            version.timeline.pending = checkpoint["pending"]
            # An uploaded song is audio only: no DiT latent stands behind it.
            if saved["committed"] and not len(version.timeline.latent) and not saved["options"].get("upload"):
                # Some snapshots keep the first DiT result only in the worker output.
                if "first_packet_latent" in checkpoint:
                    prefix = checkpoint["first_packet_latent"]
                else:
                    prefix = np.load(directory / "window.npy", allow_pickle=False)
                frames = saved["committed"] // SAMPLES_PER_FRAME
                if prefix.ndim != 2 or prefix.shape[1] != version.timeline.latent_dim or len(prefix) < frames:
                    raise ValueError("stored first-packet latent does not cover the published audio")
                version.timeline.first_packet_latent = prefix[:frames].copy()
        if version.pcm.stat().st_size != saved["committed"] * 8:
            raise ValueError("stored PCM length does not match the saved cursor")
        version.timeline.committed = saved["committed"]
        version.timeline.retake = saved.get("retake", False)
        version.status = saved["status"]
        if version.status == "running":
            version.status = "paused"
        version.events = [json.loads(line) for line in (directory / "events.jsonl").read_text().splitlines()]
        if version.events:
            # Continue the timeline after restart without mixing in offline time.
            version.started = perf_counter() - version.events[-1]["elapsed"]
        version.first_pcm = version.timeline.committed > 0
        return version

    def append(self, start: int, values: np.ndarray, *, retained=False):
        """Append samples once and give the client a seekable absolute range."""
        if not len(values):
            return
        with self.lock, self.pcm.open("ab") as stream:
            if stream.tell() != start * 8:
                raise RuntimeError("PCM append would overwrite the committed prefix")
            # Write the buffer directly: retained PCM can span minutes of a mapped song.
            stream.write(np.ascontiguousarray(values, dtype="<f4"))
        self.emit("audio", start=start, end=start + len(values), sample_rate=SAMPLE_RATE, retained=retained)
        if not retained and not self.first_pcm:
            self.first_pcm = True
            self.emit("first_pcm", samples=len(values))

    def _retake_options(self, seed: int, overrides=None) -> dict:
        """Keep the model settings that produced the saved cursor, including for score edits."""
        options = validate_options({**self.options, **(overrides or {}), "seed": seed})
        # The executor owns these fields. Older recordings can omit them.
        for key in ("loop_depth", "lora", "dit_lora"):
            if key in self.options:
                options[key] = deepcopy(self.options[key])
        return options

    def fork(self, root: Path, seed: int, seconds: float, *, overrides=None):
        """Start a version at an even music-token frame and copy only the immutable prefix."""
        with self.lock:
            if not self.state or self.state["stage"] != "music":
                raise ValueError("audio Retake requires a music-token generation cursor")
            if not 0 <= seconds <= self.timeline.committed / SAMPLE_RATE:
                raise ValueError("cut is outside the committed audio")
            frame = int(seconds * FRAME_RATE) // 2 * 2
            overrides = overrides or {}
            if set(overrides) - {"duration", "max_duration"}:
                raise ValueError("Only duration and max_duration may be overridden in audio Retake")
            if overrides and self.options["abc"]:
                raise ValueError("Duration overrides currently require audio-only Retake")
            options = self._retake_options(seed, overrides)
            if overrides:
                limit = options["duration"] or options["max_duration"] or MAX_DURATION_SECONDS
                if code_generation_budget(limit) <= frame:
                    raise ValueError("The new duration must extend beyond the retained audio")
            samples = self.timeline.committed
            if self.pcm.stat().st_size != samples * 8:
                raise ValueError("stored PCM length does not match the saved cursor")
            # Timeline copies just its overlap. The rest of the discarded tail need not be read.
            pcm = np.memmap(self.pcm, mode="r", dtype="<f4", shape=(samples, 2)) if samples else np.empty((0, 2), "<f4")
            branch = self.new_branch(root, options)
            branch.timeline = self.timeline.fork(frame, pcm)
            branch.append(0, pcm[: branch.timeline.committed], retained=True)
            del pcm
            branch.state = deepcopy(self.state)
            if overrides and options["duration"] is not None:
                branch.state["retake_plan_duration"] = options["duration"]
            raw = branch.state["music_tokens"][:frame]
            # Preserve actual token IDs, including any non-music separators in the prefix.
            first, last = branch.state["music_id_range"]
            if frame:
                position = 0
                count = 0
                for position, token in enumerate(branch.state["ids"], 1):
                    count += first <= token <= last
                    if count == frame:
                        break
                if count != frame:
                    raise ValueError("cut is outside the retained music-token ID prefix")
            else:
                position = 0
            branch.state["ids"] = branch.state["ids"][:position]
            branch.state["music_tokens"] = raw
            branch.state.pop("lm_complete", None)
            branch.emit("plan", text=branch.state.get("plan", ""))
            branch.emit("metadata", metadata=branch.state.get("metadata", {}))
            if branch.state.get("abc"):
                branch.emit("abc", text=branch.state["abc"])
                branch.emit("stage_end", stage="abc", reason="retained")
            branch.emit(
                "fork", source=self.id, cut_frame=frame, seconds=frame / FRAME_RATE, seed=branch.options["seed"]
            )
            branch.save()
            return branch

    def rerender(self, root: Path, seed: int):
        """Start a version with this song's music tokens and all of its audio made again."""
        with self.lock:
            state = self.state or {}
            if state.get("stage") != "music" or not state.get("lm_complete") or not state.get("music_tokens"):
                raise ValueError("Rendering again requires a song whose music tokens are complete")
            branch = self.new_branch(root, self._retake_options(seed))
            branch.state = deepcopy(state)
            branch.emit("plan", text=state.get("plan", ""))
            branch.emit("metadata", metadata=state.get("metadata", {}))
            if state.get("abc"):
                branch.emit("abc", text=state["abc"])
                branch.emit("stage_end", stage="abc", reason="retained")
            branch.emit("fork", source=self.id, cut_frame=0, seconds=0.0, seed=branch.options["seed"], rerender=True)
            branch.save()
            return branch

    def fork_score(self, root: Path, seed: int, prefix: str):
        """Reuse the model's own ABC prefix and regenerate its dependent audio."""
        with self.lock:
            if not self.state or not self.state.get("condition") or not self.options["abc"]:
                raise ValueError("ABC Retake requires an existing score")
            state = deepcopy(self.state)
            latest = next((e["text"] for e in reversed(self.events) if e["event"] == "abc"), "")
            source = state.get("abc") or latest
            ends_at_boundary = prefix.rstrip().endswith(("|", "]", ":")) or re.search(r"^K:[^\n]*\n\s*\Z", prefix, re.M)
            if not prefix or not source.startswith(prefix) or not ends_at_boundary:
                raise ValueError("The selected bars are not a complete prefix of the original score")
            if state["stage"] != "abc":
                state["prefix"] = state.pop("abc_prompt_ids")
                state["ids"] = state.pop("abc_tokens")
            state.pop("abc", None)
            state.pop("lm_complete", None)
            state.update(stage="abc", music_tokens=[], abc_cut=prefix)
            branch = self.new_branch(root, self._retake_options(seed))
            branch.state = state
            branch.emit("plan", text=state.get("plan", ""))
            branch.emit("metadata", metadata=state["metadata"])
            branch.emit("fork", source=self.id, seed=branch.options["seed"])
            branch.save()
            return branch

    def new_branch(self, root, options):
        """A new session for a retake; the executor overrides this to use the ID the Rust service chose."""
        return Session(root, options)

    @classmethod
    def fork_external(
        cls,
        root: Path,
        *,
        pcm=None,
        latent=None,
        music_tokens=None,
        audio_path: str | Path | None = None,
        options: dict | None = None,
        caption: str = "Seamless studio continuation",
        lyrics: str = "[Instrumental]",
        bpm: float | int | None = None,
        keyscale: str | None = None,
        timesignature: str | int | None = None,
        language: str = "en",
        duration: float | None = None,
        extend_seconds: float | None = 30.0,
        cut_seconds: float | None = None,
        snap_to_bar: bool = False,
        seed: int = -1,
        abc_score: str | None = None,
        tokenizer=None,
        music_id_offset: int = 248_077,
        key: str | None = None,
    ) -> "Session":
        """Create a resumable music-stage session from external audio, SpecEncoder-4096 latents, and 25 Hz semantic tokens."""

        def _to_np(val):
            if hasattr(val, "detach"):
                return val.detach().cpu().numpy()
            return np.asarray(val)

        if pcm is None:
            if audio_path is None:
                raise ValueError("fork_external requires either pcm or audio_path")
            p = Path(audio_path)
            if not p.is_file():
                raise FileNotFoundError(f"External audio file not found: {p}")
            try:
                import scipy.signal
                import soundfile as sf

                arr, sr = sf.read(str(p), dtype="float32", always_2d=True)
                if arr.shape[1] == 1:
                    arr = np.repeat(arr, 2, axis=1)
                else:
                    arr = arr[:, :2]
                if sr != SAMPLE_RATE:
                    g = math.gcd(SAMPLE_RATE, sr)
                    arr = scipy.signal.resample_poly(arr, SAMPLE_RATE // g, sr // g, axis=0).astype(np.float32)
                pcm_2d = np.ascontiguousarray(arr, dtype=np.float32)
            except Exception:
                raw = subprocess.check_output(
                    ["ffmpeg", "-v", "error", "-i", str(p), "-ac", "2", "-ar", str(SAMPLE_RATE), "-f", "f32le", "-"]
                )
                pcm_2d = np.frombuffer(raw, dtype=np.float32).reshape(-1, 2).copy()
        else:
            pcm_arr = _to_np(pcm).astype(np.float32, copy=False)
            if pcm_arr.ndim == 3:
                pcm_arr = pcm_arr[0]
            if pcm_arr.ndim == 1:
                pcm_2d = np.stack([pcm_arr, pcm_arr], axis=-1)
            elif pcm_arr.shape[0] == 2 and pcm_arr.shape[1] != 2:
                pcm_2d = np.ascontiguousarray(pcm_arr.T)
            else:
                pcm_2d = np.ascontiguousarray(pcm_arr[:, :2])

        pcm_frames = len(pcm_2d) // SAMPLES_PER_FRAME
        if pcm_frames < 2:
            raise ValueError("External audio must contain at least 2 frames (0.08 s) at 48 kHz")

        if latent is None or music_tokens is None:
            try:
                import os
                import torch
                from .studio.cli import lazy_load_semantic_tokenizer, lazy_load_spec_encoder

                use_cuda = (
                    torch.cuda.is_available()
                    and os.environ.get("CUDA_VISIBLE_DEVICES", "0") != ""
                    and os.environ.get("ACEMUSIC_CPU_ONLY") != "1"
                )
                dev = "cuda" if use_cuda else "cpu"
                wav_t = torch.from_numpy(pcm_2d[: pcm_frames * SAMPLES_PER_FRAME].T.copy()).unsqueeze(0)
                if latent is None:
                    enc_mod, _ = lazy_load_spec_encoder(device=dev)
                    if enc_mod is not None:
                        if hasattr(enc_mod, "encode_full_song_overlap"):
                            latent = enc_mod.encode_full_song_overlap(wav_t.to(dev))[0].T.cpu().numpy()
                        else:
                            latent = enc_mod.encode(wav_t.to(dev))[0].T.cpu().numpy()
                        del enc_mod
                if music_tokens is None:
                    tok_mod, _ = lazy_load_semantic_tokenizer(device=dev)
                    if tok_mod is not None and hasattr(tok_mod, "encode_tokens"):
                        t_out = tok_mod.encode_tokens(wav_t.to(dev))
                        music_tokens = t_out[0].cpu().tolist()
                        del tok_mod
                    elif tok_mod is not None and hasattr(tok_mod, "decode_viterbi_beam"):
                        t_out, _ = tok_mod.decode_viterbi_beam(wav_t.to(dev))
                        music_tokens = t_out[0].cpu().tolist()
                        del tok_mod
                if use_cuda:
                    import gc

                    gc.collect()
                    torch.cuda.empty_cache()
            except Exception as exc:
                raise RuntimeError(
                    "External audio continuation failed while encoding prefix latents/tokens. "
                    "Run `python -m acemusic.studio.cli download` to install Studio checkpoints."
                ) from exc
            if latent is None or music_tokens is None:
                missing_parts = [
                    name
                    for name, val in (("spec_encoder_4096.safetensors", latent), ("semantic_tokenizer_25hz.safetensors", music_tokens))
                    if val is None
                ]
                raise FileNotFoundError(
                    f"Missing required Studio checkpoint(s) for external continuation: {', '.join(missing_parts)}. "
                    "Run `python -m acemusic.studio.cli download` first."
                )

        lat_np = _to_np(latent).astype(np.float32, copy=False)
        if lat_np.ndim == 3:
            lat_np = lat_np[0]
        if lat_np.ndim == 2 and lat_np.shape[0] == 128 and lat_np.shape[1] != 128:
            lat_np = lat_np.T
        if lat_np.ndim != 2 or lat_np.shape[1] != 128:
            raise ValueError(f"Expected latent shape (T, 128) or (128, T), got {lat_np.shape}")

        tok_list = [int(t) for t in _to_np(music_tokens).reshape(-1).tolist()]
        if any(not (0 <= t < contract.MUSIC_TOKEN_VOCAB) for t in tok_list):
            raise ValueError("music_tokens must all be in 0..32767")

        avail_frames = min(len(lat_np), len(tok_list), pcm_frames)
        base_opts = dict(options or {})
        eff_bpm = bpm if bpm is not None else base_opts.get("bpm")
        eff_ts = timesignature if timesignature is not None else base_opts.get("timesignature")

        cut_sec = (avail_frames / FRAME_RATE) if cut_seconds is None else float(cut_seconds)
        if not 0 < cut_sec <= (avail_frames / FRAME_RATE) + 1e-6:
            raise ValueError("cut_seconds is outside available external audio frames")
        if snap_to_bar and eff_bpm is not None and float(eff_bpm) > 0:
            beats = int(str(eff_ts).split("/")[0]) if eff_ts else 4
            bar_sec = (60.0 / float(eff_bpm)) * max(1, beats)
            if cut_sec >= bar_sec:
                cut_sec = math.floor((cut_sec + 1e-6) / bar_sec) * bar_sec

        frame = min(avail_frames, int(round(cut_sec * FRAME_RATE))) // 2 * 2
        if frame < 2:
            raise ValueError("External continuation prefix must retain at least 2 frames (0.08 s)")

        prefix_sec = frame / FRAME_RATE
        target_dur = (
            float(duration)
            if duration is not None
            else (
                float(base_opts["duration"])
                if base_opts.get("duration") is not None
                else prefix_sec + float(30.0 if extend_seconds is None else extend_seconds)
            )
        )
        target_dur = min(max(prefix_sec + 0.08, target_dur), float(contract.MAX_DURATION_SECONDS))

        merged_opts = {
            **base_opts,
            "caption": str(base_opts.get("caption") or caption).strip(),
            "lyrics": str(base_opts.get("lyrics") if base_opts.get("lyrics") is not None else lyrics),
            "bpm": eff_bpm,
            "keyscale": keyscale if keyscale is not None else base_opts.get("keyscale"),
            "timesignature": eff_ts,
            "duration": target_dur,
            "seed": seed if seed != -1 or "seed" not in base_opts else base_opts["seed"],
            "abc": bool(abc_score) if "abc" not in base_opts else bool(base_opts["abc"]),
        }
        if abc_score:
            merged_opts["score"] = abc_score
        validated = validate_options(merged_opts)
        if base_opts.get("reference_tokens") is not None:
            validated["reference_tokens"] = base_opts["reference_tokens"]

        branch = cls(root, validated, key=key)
        branch.timeline.latent = lat_np[:frame].astype(np.float32, copy=True)
        branch.timeline.committed = frame * SAMPLES_PER_FRAME
        branch.timeline.pending = pcm_2d[
            branch.timeline.committed : branch.timeline.committed + CONTEXT * SAMPLES_PER_FRAME
        ].astype(np.float32, copy=True)
        branch.timeline.retake = True
        branch.append(0, pcm_2d[: branch.timeline.committed], retained=True)

        plan_bpm = validated["bpm"] if validated["bpm"] is not None else 120
        plan_bpm_str = str(int(plan_bpm) if isinstance(plan_bpm, float) and plan_bpm.is_integer() else plan_bpm)
        plan_key = validated["keyscale"] or "C major"
        plan_ts = str(validated["timesignature"] or "4")
        plan_lang = "zxx" if contract.is_instrumental_lyric(validated["lyrics"]) else str(language or "en")
        plan_dur = validated["duration"] or target_dur
        plan = (
            f"<think>\nbpm: {plan_bpm_str}\ncaption: {validated['caption']}\nduration: {plan_dur:.15g}\n"
            f"keyscale: {plan_key}\nlanguage: {plan_lang}\ntimesignature: {plan_ts}\n</think>"
        )
        meta = contract.parse_cot_metadata(plan)
        condition = {
            "caption": validated["caption"],
            "lyrics": validated["lyrics"],
            "duration_seconds": float(plan_dur),
            "bpm": meta.get("bpm"),
            "timesignature": meta.get("timesignature"),
            "keyscale": meta.get("keyscale"),
            "vocal_language": meta.get("language"),
            "caption_source": "user_input",
        }

        from .lm.stages import format_reference_field

        user = contract.prepare_user_prompt(validated["caption"], validated["lyrics"])
        ref_field = format_reference_field(validated.get("reference_tokens"))
        chat = contract.build_chat_prompt(user + f"\n\n# Reference\n{ref_field}\nuse_abc: {str(validated['abc']).lower()}")
        suffix = f"\n<abc>\n{validated['score']}\n</abc>\n\n" if validated.get("score") else "\n\n"
        prefix_text = chat + plan + suffix

        if tokenizer is None:
            try:
                from transformers import AutoTokenizer
                from .studio.paths import models_root, resolve_lm_dir

                lm_tok_dir = resolve_lm_dir() or (models_root() / "lm")
                if (lm_tok_dir / "tokenizer.json").is_file():
                    tokenizer = AutoTokenizer.from_pretrained(str(lm_tok_dir), local_files_only=True)
                    m0 = tokenizer.convert_tokens_to_ids("<|00000|>")
                    if isinstance(m0, int) and m0 > 0:
                        music_id_offset = m0
            except Exception:
                tokenizer = None

        first = int(music_id_offset)
        last = first + contract.MUSIC_TOKEN_VOCAB - 1
        kept_tokens = tok_list[:frame]
        kept_ids = [first + t for t in kept_tokens]
        encoded_prefix = tokenizer.encode(prefix_text, add_special_tokens=False) if tokenizer is not None else []

        branch.state = {
            "stage": "music",
            "prefix": encoded_prefix,
            "ids": kept_ids,
            "music_tokens": kept_tokens,
            "music_id_range": [first, last],
            "music_limit": contract.code_generation_budget(float(plan_dur)),
            "plan": plan,
            "metadata": meta,
            "condition": condition,
        }
        if tokenizer is None:
            branch.state["prefix_text"] = prefix_text

        branch.status = "paused"
        branch.emit("plan", text=plan)
        branch.emit("metadata", metadata=meta, condition=condition)
        branch.emit(
            "fork",
            source=str(audio_path or "external"),
            cut_frame=frame,
            seconds=frame / FRAME_RATE,
            seed=branch.options["seed"],
            external=True,
        )
        branch.save()
        return branch
