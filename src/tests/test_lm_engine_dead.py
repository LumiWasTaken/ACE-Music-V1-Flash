# Notice of Modification: Modified from upstream ACE-Music/ACE-Music-V1-Flash for ACE-Music-Studio (2026).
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

    def test_startup_call_before_engine_attribute_exists_does_not_crash(self):
        model = object.__new__(AceMusicFlashLoopLM)
        model._draft_checkpoint = Mock()
        model.start_loop()
        self.addCleanup(lambda: model.loop.call_soon_threadsafe(model.loop.stop))

        async def slow_start():
            await asyncio.sleep(0.08)
            return self.engine

        model.engine = model.call(slow_start())
        self.assertIs(model.engine, self.engine)
        self.assertFalse(model.dead)

    def test_a_call_made_while_the_engine_is_still_starting_waits_for_it(self):
        # The engine is created through call() itself and takes longer than one check.
        self.model.engine = None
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

    def test_an_ordinary_shutdown_is_not_taken_for_a_dead_engine(self):
        # Closing vLLM's engine marks it as errored too; that alone must not fail the worker.
        worker = WORKER.replace(
            'self.dead = True\n        raise RuntimeError("EngineCore encountered an issue")',
            'emit("done")',
        ).replace('print("closed"', 'self.dead = True; print("closed"')
        done = subprocess.run(
            [sys.executable, "-c", worker],
            input=json.dumps({"options": {}}) + "\n",
            capture_output=True,
            text=True,
            cwd=ROOT,
            timeout=60,
        )
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIn("closed", done.stderr)
        self.assertNotIn("engine stopped", done.stderr)


if __name__ == "__main__":
    unittest.main()
