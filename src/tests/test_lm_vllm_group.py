"""Songs decoded together by the vLLM runtime: each song's requests go to one AsyncLLM from their
own thread. A fake engine stands in for vLLM, so no GPU or model is needed."""

import asyncio
from pathlib import Path
from threading import Barrier, Event, Lock, Thread
import unittest
from unittest.mock import Mock

from acemusic.backend.pytorch.lm import MAX_NUM_SEQS, AceMusicFlashLoopLM
from acemusic.lm.stages import Cancel, LMStages, Paused

FIRST, LAST, EOS = 1000, 1999, 7


class Output:
    def __init__(self, ids, finish_reason):
        self.token_ids, self.finish_reason, self.stop_reason = ids, finish_reason, None


class Reply:
    def __init__(self, request_id, ids, finished):
        self.request_id, self.finished, self.num_cached_tokens = request_id, finished, 0
        self.outputs = [Output(list(ids), "stop" if finished else None)]


class FakeAsyncLLM:
    """Yields one music token per step per request; records what ran at the same time."""

    def __init__(self, tokens=5, step=0.01):
        self.tokens, self.step = tokens, step
        self.active, self.peak, self.aborted, self.params = set(), 0, [], {}
        self.pauses = self.resumes = 0
        self.paused = Event()

    async def generate(self, prompt, sampling, request_id):
        self.params[request_id] = sampling
        self.active.add(request_id)
        self.peak = max(self.peak, len(self.active))
        try:
            ids = []
            for index in range(self.tokens):
                await asyncio.sleep(self.step)
                # Each request's tokens depend on its own seed only, as with vLLM's per-request generators.
                ids.append(FIRST + (sampling["seed"] * 10 + index) % (LAST - FIRST))
                yield Reply(request_id, ids, index == self.tokens - 1)
        finally:
            self.active.discard(request_id)

    async def abort(self, request_id):
        self.aborted.append(request_id)

    async def pause_generation(self, mode, clear_cache):
        self.pauses += 1
        self.paused.set()

    async def resume_generation(self):
        self.resumes += 1

    def shutdown(self):
        pass


class Tokenizer:
    eos_token_id = EOS

    def convert_tokens_to_ids(self, token):
        return {"<|im_end|>": 8}.get(token)


def runtime(engine):
    """The vLLM runtime with its engine replaced; everything else is the real class."""
    model = object.__new__(AceMusicFlashLoopLM)
    model.Sampling = dict
    model.tokenizer = Tokenizer()
    model.first, model.last = FIRST, LAST
    model.context, model.apc, model.split_vocab = 24576, False, False
    model.holding = Lock()
    model._draft_checkpoint = Mock()
    model.start_loop()
    model.engine = engine
    return model


def music_state():
    return {"stage": "music", "prefix": [1, 2, 3], "ids": [], "music_tokens": []}


class SyncCancellationTest(unittest.TestCase):
    def test_abort_receives_one_complete_request_id(self):
        # The synchronous vLLM fallback iterates the IDs it receives (#84).
        model = object.__new__(AceMusicFlashLoopLM)
        model.loop = None
        model.engine = Mock()
        model.engine.has_unfinished_requests.return_value = True
        cancel = Cancel(Path("unused"))
        cancel.set()

        with self.assertRaises(Paused):
            list(model.outputs("song-123", {}, {}, cancel))
        model.engine.step.assert_not_called()
        model.engine.abort_request.assert_called_once_with(["song-123"])


class VLLMGroupTest(unittest.TestCase):
    def setUp(self):
        self.engine = FakeAsyncLLM()
        self.model = runtime(self.engine)
        self.addCleanup(self.model.close)

    def sample(self, state, seed, cancel=None, events=None):
        cancel = cancel or Cancel(Path("unused"))
        emit = (lambda event, **values: events.append((event, values))) if events is not None else (lambda *a, **k: None)
        return self.model.sample(state, seed=seed, limit=100, cancel=cancel, emit=emit)

    def test_reports_a_batch_size_above_one(self):
        self.assertGreater(AceMusicFlashLoopLM.max_batch, 1)
        self.assertEqual(AceMusicFlashLoopLM.max_batch, MAX_NUM_SEQS)
        self.assertTrue(AceMusicFlashLoopLM.concurrent_rows)

    def test_songs_are_in_flight_together_and_keep_their_own_seed(self):
        states = [music_state() for _ in range(4)]
        results = [None] * 4
        threads = [
            Thread(target=lambda i=i: results.__setitem__(i, self.sample(states[i], seed=i + 1))) for i in range(4)
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual(self.engine.peak, 4)
        self.assertEqual(results, [("stop", None)] * 4)
        alone = music_state()
        self.sample(alone, seed=2)
        # The same seed gives the same tokens alone as in the group.
        self.assertEqual(alone["ids"], states[1]["ids"])
        self.assertEqual(alone["music_tokens"], states[1]["music_tokens"])
        seeds = sorted(params["seed"] for params in self.engine.params.values())
        self.assertEqual(seeds, [1, 2, 2, 3, 4])
        # Every request carries its own window-penalty settings.
        for params in self.engine.params.values():
            self.assertEqual(params["extra_args"]["ace_window"], 50)

    def test_resumed_stage_history_is_per_request(self):
        resumed = music_state()
        resumed["ids"] = [FIRST] * 3
        fresh = music_state()
        threads = [Thread(target=self.sample, args=(resumed, 1)), Thread(target=self.sample, args=(fresh, 2))]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        history = {params["seed"]: params["extra_args"]["ace_stage_history"] for params in self.engine.params.values()}
        self.assertEqual(history, {1: 3, 2: 0})

    def test_cancel_stops_only_its_own_song(self):
        self.engine.tokens = 40
        cancelled = Cancel(Path("unused"))
        other = music_state()
        events, errors = [], []

        def cancel_after_first_token(event, **values):
            if event == "delta":
                cancelled.set()

        def first():
            try:
                self.model.sample(music_state(), seed=1, limit=100, cancel=cancelled, emit=cancel_after_first_token)
            except Paused:
                errors.append("paused")

        threads = [Thread(target=first), Thread(target=self.sample, args=(other, 2, None, events))]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual(errors, ["paused"])
        self.assertEqual(len(other["ids"]), 40)
        # Both requests are aborted on exit (a no-op for the finished one); the paused one first.
        self.assertEqual(len(self.engine.aborted), 2)

    def test_a_pause_holds_the_engine_once_for_the_group(self):
        self.engine.tokens = 20
        self.model.paused_seconds = 0.0
        self.model.controls.hold.set()
        threads = [Thread(target=self.sample, args=(music_state(), seed), daemon=True) for seed in (1, 2, 3)]
        for thread in threads:
            thread.start()
        try:
            self.assertTrue(self.engine.paused.wait(timeout=5), "Engine did not pause within 5 seconds")
        finally:
            self.model.controls.hold.clear()
            for thread in threads:
                thread.join(timeout=5)
        self.assertFalse(any(thread.is_alive() for thread in threads), "Sampling threads did not finish")
        self.assertEqual((self.engine.pauses, self.engine.resumes), (1, 1))


class ConcurrentRunGroupTest(unittest.TestCase):
    def test_jobs_run_at_once_without_a_row_group(self):
        """With concurrent_rows every job runs ``run`` in its own thread, all at the same time."""
        meeting = Barrier(3, timeout=5)
        seen = Event()

        class Runtime(LMStages):
            concurrent_rows = True
            max_batch = 4

            def run(self, job, emit):
                self.rows.group and seen.set()
                meeting.wait()
                emit("delta", seed=job["options"]["seed"])
                return {"status": "complete"}

        events = []
        jobs = [{"options": {"seed": seed}} for seed in (1, 2, 3)]
        Runtime().run_group(jobs, lambda event, **values: events.append((event, values)))
        self.assertFalse(seen.is_set())
        self.assertEqual(sorted(v["job"] for e, v in events if e == "result"), [0, 1, 2])
        self.assertEqual(sorted((v["job"], v["seed"]) for e, v in events if e == "delta"), [(0, 1), (1, 2), (2, 3)])


if __name__ == "__main__":
    unittest.main()
