"""Ensure resumed versions keep real token IDs and immutable PCM."""

from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
from queue import Queue
from tempfile import TemporaryDirectory
from time import perf_counter
import unittest
from unittest.mock import Mock, patch

import numpy as np

from acemusic.lm.stages import Controls, completed_abc_prefix, completed_metadata
from acemusic.options import validate_options
from acemusic.pipeline import Pipeline, forward_cancel
from acemusic.process import Worker
from acemusic.session import Session
from acemusic.timeline import CONTEXT, SAMPLES_PER_FRAME


class SessionTests(unittest.TestCase):
    def test_metadata_preview_holds_the_unfinished_field(self):
        parsed = completed_metadata("<think>\nbpm: 90\ncaption: A", lambda text: {"parsed": text.strip()})
        self.assertEqual(parsed, {"parsed": "bpm: 90"})

    def test_saved_metadata_keeps_inputs(self):
        """The import of older songs reads their options from state.npz without loading arrays."""
        with TemporaryDirectory() as path:
            root = Path(path)
            session = Session(root, validate_options({"caption": "Piano", "lyrics": "Night Train", "seed": 27}))
            session.status = "complete"
            session.save()
            saved = Session.saved_metadata(session.directory / "state.npz")
            self.assertEqual((saved["options"]["seed"], saved["options"]["lyrics"]), (27, "Night Train"))

    def test_budget_limited_abc_retains_only_complete_measures(self):
        score = 'X:1\nK:C\n"C|F"C D|E F|G % decorative |\nA B'
        self.assertEqual(completed_abc_prefix(score), 'X:1\nK:C\n"C|F"C D|E F|')
        self.assertEqual(completed_abc_prefix('X:1\nK:C\n"C|F"C D'), "")

    def test_song_duration_respects_the_effective_limit(self):
        for duration, maximum, expected in (
            (481, None, (481, None)),
            (600, None, (600, None)),
            (601, None, (600, None)),
            ("601", "700", (600, 600)),
            (481, 300, (300, 300)),
            (None, 120, (None, 120)),
        ):
            with self.subTest(duration=duration, maximum=maximum):
                options = validate_options(
                    {
                        "caption": "piano",
                        "duration": duration,
                        "max_duration": maximum,
                    }
                )
                self.assertEqual((options["duration"], options["max_duration"]), expected)

    def test_dit_sampling_controls(self):
        options = validate_options({"caption": "piano"})
        self.assertEqual((options["sampler"], options["steps"], options["cfg_scale"]), ("midpoint", 16, 1.0))
        options = validate_options({"caption": "piano", "sampler": "euler", "steps": "23", "cfg_scale": "2.5"})
        self.assertEqual((options["steps"], options["cfg_scale"]), (23, 2.5))
        with self.assertRaises(ValueError):
            validate_options({"caption": "piano", "steps": "3.5"})

    def test_restore_and_fork(self):
        with TemporaryDirectory() as path:
            root = Path(path)
            parent = Session(root, validate_options({"caption": "drums", "seed": 1}))
            # The executor records the actual model depth after request validation.
            parent.options["loop_depth"] = 3
            parent.options["lora"] = {"name": "Jazz", "scale": 0.8, "sha256": "abc"}
            parent.started -= 60
            frames = 300
            pcm = np.arange(frames * SAMPLES_PER_FRAME * 2, dtype=np.float32).reshape(-1, 2)
            parent.timeline.latent = np.ones((frames, 128), np.float32)
            parent.timeline.committed = len(pcm)
            parent.append(0, pcm)
            parent.state = {
                "stage": "music",
                "prefix": [2],
                "ids": [3, *range(2000, 2300)],
                "music_tokens": list(range(frames)),
                "condition": {},
                "music_id_range": [2000, 34767],
                "lm_complete": True,
            }
            parent.status = "complete"
            parent.save()
            saved = Session.restore(root, parent.id)
            saved.emit("status", status="running")
            self.assertGreaterEqual(saved.events[-1]["elapsed"], parent.events[-1]["elapsed"])
            branch = saved.fork(root, 7, 8)
            self.assertEqual(Session.restore(root, branch.id).options["loop_depth"], 3)
            self.assertEqual(branch.options["lora"], parent.options["lora"])
            self.assertEqual(branch.timeline.committed, 200 * SAMPLES_PER_FRAME)
            self.assertEqual(branch.options["seed"], 7)
            self.assertEqual(branch.state["ids"], [3, *range(2000, 2200)])
            self.assertNotIn("lm_complete", branch.state)
            self.assertEqual(branch.pcm.read_bytes(), parent.pcm.read_bytes()[: 200 * SAMPLES_PER_FRAME * 8])
            self.assertEqual(len(saved.state["music_tokens"]), frames)

    def test_retake_maps_the_source_and_does_not_pin_it_after_return(self):
        with TemporaryDirectory() as path:
            root = Path(path)
            song = Session(root, validate_options({"caption": "piano"}))
            frames = CONTEXT + 60
            song.state = {
                "stage": "music",
                "ids": [2001] * frames,
                "music_tokens": [1] * frames,
                "music_id_range": [2000, 34767],
            }
            song.timeline.latent = np.zeros((frames, 128), np.float32)
            empty = song.fork(root, 2, 0)
            self.assertEqual(empty.timeline.pending.shape, (0, 2))
            self.assertFalse(any(e["event"] == "audio" for e in empty.events))

            # Also exercise a non-contiguous input to the PCM writer.
            samples = frames * SAMPLES_PER_FRAME
            pcm = np.arange(samples * 4, dtype=np.float32).reshape(-1, 4)[:, ::2]
            song.append(0, pcm)
            song.timeline.committed = samples
            with patch("acemusic.session.np.fromfile", side_effect=AssertionError("full recording read")):
                branch = song.fork(root, 3, 2)
            song.pcm.rename(song.directory / "old.f32")
            cut = 50 * SAMPLES_PER_FRAME
            self.assertEqual(branch.pcm.read_bytes(), pcm[:cut].astype("<f4").tobytes())
            restored = Session.restore(root, branch.id)
            np.testing.assert_array_equal(restored.timeline.pending, pcm[cut : cut + CONTEXT * SAMPLES_PER_FRAME])
            self.assertFalse(branch.first_pcm)
            audio = [e for e in branch.events if e["event"] == "audio"]
            self.assertEqual([(e["start"], e["end"], e["retained"]) for e in audio], [(0, cut, True)])

    def test_retake_rejects_truncated_source(self):
        with TemporaryDirectory() as path:
            root = Path(path)
            song = Session(root, validate_options({"caption": "piano"}))
            song.state = {"stage": "music"}
            song.timeline.committed = 1
            with self.assertRaisesRegex(ValueError, "PCM length"):
                song.fork(root, 2, 0)
            self.assertEqual(list(root.iterdir()), [song.directory])

    def test_final_tail_is_published_under_the_retake_lock(self):
        with TemporaryDirectory() as path:
            root = Path(path)
            song = Session(root, validate_options({"caption": "piano"}))
            song.state = {"condition": {"caption": "piano"}, "music_tokens": [1, 2]}
            song.timeline.latent = np.zeros((2, 128), np.float32)
            song.timeline.pending = np.ones((2 * SAMPLES_PER_FRAME, 2), np.float32)
            pipeline = Pipeline({}, root / "logs")
            append = song.append

            def can_snapshot():
                if not song.lock.acquire(blocking=False):
                    return False
                song.lock.release()
                return True

            def append_tail(*args):
                # The cursor has advanced, but the recording is still missing its tail.
                self.assertFalse(pool.submit(can_snapshot).result(timeout=2))
                append(*args)

            with ThreadPoolExecutor(1) as pool, patch.object(song, "append", append_tail):
                pipeline.render_ready(song, closed=True)
            self.assertEqual(song.pcm.stat().st_size, song.timeline.committed * 8)

    def test_score_retake_keeps_token_cursor(self):
        with TemporaryDirectory() as path:
            root = Path(path)
            parent = Session(root, validate_options({"caption": "piano", "seed": 1}))
            parent.options["loop_depth"] = 1
            parent.options["lora"] = {"name": "Jazz", "scale": 0.8, "sha256": "abc"}
            parent.state = {
                "stage": "music",
                "condition": {"caption": "piano"},
                "plan": "a plan",
                "metadata": {},
                "abc": "X:1\nK:C\nC|D|",
                "abc_prompt_ids": [1, 2],
                "abc_tokens": [3, 4, 5],
                "music_tokens": [11, 12],
                "lm_complete": True,
            }
            branch = parent.fork_score(root, 2, "X:1\nK:C\nC|")
            self.assertEqual(branch.options["loop_depth"], 1)
            self.assertEqual(branch.options["lora"], parent.options["lora"])
            self.assertEqual(branch.state["stage"], "abc")
            self.assertEqual(branch.state["prefix"], [1, 2])
            self.assertEqual(branch.state["abc_cut"], "X:1\nK:C\nC|")
            self.assertFalse(branch.state["music_tokens"])
            self.assertNotIn("lm_complete", branch.state)

    def test_pause_after_first_spectral_piece_resumes_without_duplicate_pcm(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            session = Session(root, validate_options({"caption": "piano", "fixed_window": True}))
            length = 160
            session.state = {
                "stage": "music",
                "music_tokens": [1] * length,
                "ids": [2001] * length,
                "music_id_range": [2000, 34767],
                "condition": {"caption": "piano"},
            }
            latent = np.arange(length * 128, dtype=np.float32).reshape(length, 128)
            pcm = np.ones((length * SAMPLES_PER_FRAME, 2), dtype=np.float32)
            piece = 112 * SAMPLES_PER_FRAME
            backend = Pipeline({}, root / "logs")
            dit, decoder = Mock(), Mock()
            backend.workers = {"dit": dit, "decoder": decoder}

            def generate(request):
                np.save(request["out"], latent)
                return {}

            def decode(request):
                start = request.get("pcm_start", 0)
                values = pcm[:piece] if request.get("first_piece") else pcm[start:]
                np.save(request["out"], values)
                if decoder.call.call_count == 2:
                    session.request_cancel()
                return {"pcm_start": start, "codec_tail": 0, "seconds": 0.01}

            dit.call.side_effect = generate
            decoder.call.side_effect = decode
            backend.render_ready(session, closed=True)
            self.assertEqual(session.timeline.committed, piece)
            # Both a live click and a click after restoring the snapshot must see
            # the edit data that produced the already published two seconds.
            session.save()
            restored = Session.restore(root, session.id)
            for source in (session, restored):
                branch = source.fork(root, 2, 2.0)
                np.testing.assert_array_equal(branch.timeline.latent, latent[:50])
                self.assertEqual(branch.pcm.read_bytes(), pcm[: 50 * SAMPLES_PER_FRAME].tobytes())

            # Older paused sessions have only the worker's first-window file.
            checkpoint_path = restored.directory / "state.npz"
            with np.load(checkpoint_path, allow_pickle=False) as saved:
                legacy = {key: saved[key] for key in saved.files if key != "first_packet_latent"}
            np.savez(checkpoint_path, **legacy)
            session = Session.restore(root, restored.id)
            branch = session.fork(root, 2, 2.0)
            np.testing.assert_array_equal(branch.timeline.latent, latent[:50])

            session.cancelled.clear()
            backend.render_ready(session, closed=True)
            self.assertEqual(session.pcm.read_bytes(), pcm.tobytes())
            self.assertEqual(session.timeline.committed, len(pcm))
            self.assertEqual(sum(e["event"] == "first_pcm" for e in session.events), 1)

    def test_retake_at_zero_blends_old_pcm_from_the_first_sample(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            source = Session(root, validate_options({"caption": "piano", "fixed_window": True}))
            length = 300
            source.state = {
                "stage": "music",
                "music_tokens": [1] * length,
                "ids": [2001] * length,
                "music_id_range": [2000, 34767],
                "condition": {"caption": "piano"},
            }
            latent = np.zeros((length, 128), np.float32)
            old = np.ones((length * SAMPLES_PER_FRAME, 2), np.float32)
            source.timeline.latent = latent
            source.timeline.committed = len(old)
            source.append(0, old)
            branch = source.fork(root, 2, 0)
            branch.state["music_tokens"] = [1] * length

            pipeline = Pipeline({}, root / "logs")
            dit, decoder = Mock(), Mock()
            pipeline.workers = {"dit": dit, "decoder": decoder}

            def generate(request):
                np.save(request["out"], latent)
                return {}

            def decode(request):
                self.assertNotIn("first_piece", request)
                self.assertEqual(request["pcm_start"], 0)
                np.save(request["out"], np.zeros_like(old))
                return {"seconds": 0, "pcm_start": 0, "codec_tail": 0}

            dit.call.side_effect = generate
            decoder.call.side_effect = decode
            pipeline.render_ready(branch, closed=True)
            expected = np.zeros_like(old)
            fade = CONTEXT * SAMPLES_PER_FRAME
            expected[:fade] = 1 - np.linspace(0, 1, fade, dtype=np.float32)[:, None]
            self.assertEqual(branch.pcm.read_bytes(), expected.tobytes())

    def test_language_model_pauses_while_any_window_renders_in_low_vram_mode(self):
        for low_vram, closed in ((True, False), (True, True), (False, False)):
            with (
                TemporaryDirectory() as folder,
                patch.dict(os.environ, {"ACEMUSIC_LOW_VRAM": "1" if low_vram else "0"}),
            ):
                root = Path(folder)
                session = Session(root, validate_options({"caption": "piano", "fixed_window": True}))
                length = 2000
                session.state = {
                    "stage": "music",
                    "music_tokens": [1] * length,
                    "ids": [2001] * length,
                    "music_id_range": [2000, 34767],
                    "condition": {"caption": "piano"},
                }
                pipeline = Pipeline({}, root / "logs")
                dit, decoder, lm = Mock(), Mock(), Mock()
                pipeline.workers = {"dit": dit, "decoder": decoder, "lm": lm}
                # The language model's hold, as its control messages leave it.
                controls = Controls()
                lm.send.side_effect = controls.apply
                paused = []

                def generate(request):
                    paused.append(controls.hold.is_set())
                    np.save(request["out"], np.zeros((len(request["music_tokens"]), 128), np.float32))
                    return {}

                def decode(request):
                    paused.append(controls.hold.is_set())
                    start = request.get("pcm_start", 0)
                    samples = len(np.load(request["latent"])) * SAMPLES_PER_FRAME - start
                    np.save(request["out"], np.zeros((samples, 2), np.float32))
                    return {"seconds": 0.0, "pcm_start": start, "codec_tail": 0}

                dit.call.side_effect = generate
                decoder.call.side_effect = decode
                pipeline.render_ready(session, closed=closed)
                # Later windows render too, not only the first packet's.
                self.assertGreater(dit.call.call_count, 1)
                # A large GPU (no low-VRAM mode) renders while the language model keeps decoding.
                self.assertEqual(set(paused), {low_vram and not closed})
                self.assertFalse(controls.hold.is_set())

    def test_control_messages_cancel_a_job_kept_in_memory(self):
        controls = Controls()
        with TemporaryDirectory() as folder:
            job = {"cancel": str(Path(folder) / "cancel"), "job_id": "a"}
            # A cancel that arrives before its job starts waits for it.
            controls.apply({"control": "cancel", "job_id": "a"})
            key, cancel = controls.register(job, touch=False)
            self.assertTrue(cancel.exists())
            controls.release(key)
            key, cancel = controls.register(dict(job, job_id="b"), touch=False)
            self.assertFalse(cancel.exists())
            controls.apply({"control": "cancel", "job_id": "b"})
            self.assertTrue(cancel.exists())
            # Only a runtime whose native program watches the file gets one.
            self.assertFalse(Path(job["cancel"]).exists())
            controls.release(key)
            key, cancel = controls.register(dict(job, job_id="c"), touch=True)
            controls.apply({"control": "cancel", "job_id": "c"})
            self.assertTrue(Path(job["cancel"]).exists())
            controls.apply({"control": "pause"})
            self.assertTrue(controls.hold.is_set())
            controls.apply({"control": "resume"})
            self.assertFalse(controls.hold.is_set())

    def test_a_session_cancel_is_forwarded_to_its_running_job(self):
        with TemporaryDirectory() as folder:
            session = Session(Path(folder), validate_options({"caption": "piano"}))
            sent = []
            lm = Mock()
            lm.send.side_effect = sent.append
            forward_cancel(lm, session, "job-1")
            session.request_cancel()
            session.request_cancel()
            self.assertTrue(session.cancelled.is_set())
            self.assertEqual(sent, [{"control": "cancel", "job_id": "job-1"}])
            self.assertFalse(session.cancel.exists())

    def test_pause_during_staged_audio_leaves_the_closed_lm_alone(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            session = Session(root, validate_options({"caption": "piano"}))
            pipeline = Pipeline({}, root / "logs", staged=True)
            lm = Mock()
            lm.process.poll.return_value = None
            packets = Queue()
            packets.put({"event": "result", "status": "complete"})
            lm.stream.return_value = packets, Mock()
            pipeline.workers["lm"] = lm

            # Pause at the point where the audio models have taken over the GPU.
            def pause_during_render(session, **kwargs):
                lm.close.assert_called_once()
                session.request_cancel()

            with patch.object(pipeline, "render_ready", side_effect=pause_during_render):
                pipeline.run(session)
            self.assertEqual(session.status, "paused")
            lm.send.assert_called_once()

    def test_lm_event_reader_drains_during_model_work(self):
        worker = Worker.__new__(Worker)
        rows = iter([{"event": "delta", "ids": [index]} for index in range(512)] + [{"event": "result"}])
        worker.read = lambda: next(rows)
        packets, reader = worker.stream()
        reader.join(timeout=2)
        self.assertFalse(reader.is_alive())
        self.assertEqual(packets.qsize(), 513)
        self.assertEqual(packets.get_nowait()["ids"], [0])

    def test_exited_worker_is_started_again(self):
        """A worker the system killed (exit -9) is replaced before the next song."""
        with TemporaryDirectory() as path:
            pipeline = Pipeline({}, Path(path))
        dead, alive = Mock(), Mock()
        dead.process.poll.return_value, alive.process.poll.return_value = -9, None
        pipeline.workers = {"lm": alive, "dit": dead, "decoder": dead}
        started = []
        pipeline.start = lambda *names: started.extend(names)
        pipeline.restart_exited()
        self.assertEqual((pipeline.workers, started), ({"lm": alive}, ["dit", "decoder"]))
        dead.detach.assert_called_once()

    def test_failed_prefetch_drains_the_language_model_and_keeps_the_audio_error(self):
        lm, dit = Mock(), Mock()
        lm.process.poll.return_value = dit.process.poll.return_value = None
        packets, reader = Queue(), Mock()
        packets.put({"event": "result", "status": "paused"})
        lm.stream.return_value = packets, reader
        dit.call.side_effect = RuntimeError("audio prefetch failed")
        pipeline = Pipeline.__new__(Pipeline)
        pipeline.workers = {"lm": lm, "dit": dit}

        with TemporaryDirectory() as path:
            session = Session(Path(path), validate_options({"caption": "piano"}))
            session.options["profile_timing"] = True
            pipeline.run(session)
            self.assertEqual(session.status, "failed")
            error = next(event for event in session.events if event["event"] == "error")
            self.assertEqual((error["stage"], error["message"]), ("audio", "audio prefetch failed"))
            self.assertTrue(packets.empty())
            reader.join.assert_called_once()

    def test_pause_drains_pending_condition_reply(self):
        condition = {"caption": "piano"}
        packets = Queue()
        packets.put({"event": "metadata", "condition": condition})
        packets.put({"event": "result", "status": "paused"})
        lm, dit = Mock(), Mock()
        lm.process.poll.return_value = dit.process.poll.return_value = None  # both workers alive
        lm.stream.return_value = packets, Mock()
        dit.receive.return_value = {"seconds": 0.0, "finished_at": perf_counter(), "cache_hits": {}}
        pipeline = Pipeline.__new__(Pipeline)
        pipeline.workers = {"lm": lm, "dit": dit}

        with TemporaryDirectory() as path:
            session = Session(Path(path), validate_options({"caption": "piano"}))
            pipeline.run(session)
            self.assertEqual(session.status, "paused")
            dit.send.assert_called_once_with({"prepare_condition": condition})
            dit.receive.assert_called_once_with()
            self.assertIn("dit_condition", [event["event"] for event in session.events])
