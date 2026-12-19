"""When vLLM's engine process dies, a waiting job ends with an error instead of waiting for
ever, and the language model worker exits so that its parent starts a new one (issue #187).
A fake engine stands in for vLLM, so no GPU or model is needed."""

import asyncio
import json
from pathlib import Path
import subprocess
import sys
from threading import Timer
import unittest
from unittest.mock import Mock, patch

from acemusic.backend.pytorch import lm
from acemusic.backend.pytorch.lm import AceMusicFlashLoopLM

ROOT = Path(__file__).resolve().parents[2]


class DyingEngine:
    """An engine whose utility calls never answer, as vLLM's do once its process has died."""

    def __init__(self):
        self.errored = False

    async def pause_generation(self, mode, clear_cache):
        await asyncio.Event().wait()

    async def slow(self, seconds):
        await asyncio.sleep(seconds)
        return "done"

    def shutdown(self):
        pass


def runtime(engine):
    model = object.__new__(AceMusicFlashLoopLM)
    model._draft_checkpoint = Mock()
    model.start_loop()
    model.engine = engine
    return model


@patch.object(lm, "ENGINE_CHECK_SECONDS", 0.02)
class EngineDeadTest(unittest.TestCase):
    def setUp(self):
        self.engine = DyingEngine()
        self.model = runtime(self.engine)
        self.addCleanup(self.model.close)

    def test_a_call_the_dead_engine_never_answers_ends_with_an_error(self):
        Timer(0.1, lambda: setattr(self.engine, "errored", True)).start()
        with self.assertRaisesRegex(RuntimeError, "engine stopped"):
            self.model.call(self.engine.pause_generation(mode="keep", clear_cache=False))
        self.assertTrue(self.model.dead)

    def test_a_slow_call_on_a_live_engine_still_waits_for_its_answer(self):
        self.assertEqual(self.model.call(self.engine.slow(0.2)), "done")
        self.assertFalse(self.model.dead)


WORKER = """
import sys
from acemusic.lm.stages import serve

class Model:
    weight_precision, max_batch, dead = "bf16", 1, False
    controls = None
    def run(self, request, emit):
        self.dead = True
        raise RuntimeError("EngineCore encountered an issue")
    def close(self):
        print("closed", file=sys.stderr)

serve(Model, "checkpoint", backend="vllm")
"""


class WorkerExitTest(unittest.TestCase):
    def test_the_worker_reports_the_error_and_exits_when_its_engine_died(self):
        jobs = json.dumps({"options": {}}) + "\n" + json.dumps({"options": {}}) + "\n"
        # The second job is never read: the worker has exited after the first.
        done = subprocess.run(
            [sys.executable, "-c", WORKER],
            input=jobs,
            capture_output=True,
            text=True,
            cwd=ROOT,
            timeout=60,
        )
        self.assertEqual(done.returncode, 1, done.stderr)
        events = [json.loads(line)["event"] for line in done.stdout.splitlines() if line.startswith("{")]
        self.assertEqual(events.count("error"), 1, done.stdout)
        self.assertIn("closed", done.stderr)


if __name__ == "__main__":
    unittest.main()
