"""Songs generated at once: the language model's row gathering. (Grouping songs into one run is the
Rust service's queue, tested in src/tests/cli/http_parity.py.)"""

from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
import unittest
from unittest.mock import Mock, patch

from acemusic.lm.stages import LMStages, RowGroup
from acemusic.options import validate_options
from acemusic.pipeline import Pipeline
from acemusic.session import Session


class RowGroupTest(unittest.TestCase):
    def run_batch(self, results):
        class Runtime(LMStages):
            def run(self, job, emit):
                self.rows.group.decode({"stage": "music", "sampling": (), "row": job["row"]})
                return {"status": "complete"}

            def decode_rows(self, requests):
                return results

        events = []
        jobs = [{"options": {}, "row": row} for row in range(2)]
        worker = Thread(
            target=Runtime().run_group,
            args=(jobs, lambda event, **values: events.append((event, values))),
            daemon=True,
        )
        with patch("acemusic.lm.stages.traceback.print_exc"):
            worker.start()
            worker.join(timeout=3)
        self.assertFalse(worker.is_alive())
        return events

    def test_incomplete_batch_fails_without_stranding_waiters(self):
        events = self.run_batch(["only one result"])
        self.assertEqual(sorted((name, data["job"]) for name, data in events), [("error", 0), ("error", 1)])
        for _, data in events:
            self.assertIn("1 results for 2 requests", data["message"])

    def test_missing_row_does_not_block_its_peer(self):
        events = self.run_batch([None, "valid"])
        self.assertEqual(sorted(name for name, _ in events), ["error", "result"])
        self.assertEqual({data["job"] for _, data in events}, {0, 1})

    def test_group_end_without_a_result_fails_only_the_unfinished_song(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            pipeline = Pipeline({}, root / "logs")
            lm = Mock()
            lm.process.poll.return_value = None
            pipeline.workers["lm"] = lm
            lm.read.side_effect = [{"job": 0, "event": "result", "status": "paused"}, {"event": "group_end"}]
            songs = [Session(root, validate_options({"caption": "piano"})) for _ in range(2)]
            worker = Thread(target=pipeline.run_group, args=(songs,), daemon=True)
            worker.start()
            worker.join(timeout=3)
            self.assertFalse(worker.is_alive())
            self.assertEqual([song.status for song in songs], ["paused", "failed"])
            self.assertTrue(all(song.on_cancel is None for song in songs))
            error = next(e for e in songs[1].events if e["event"] == "error")
            self.assertIn("group", error["message"])
            self.assertEqual(lm.read.call_count, 2)

    def test_rows_of_one_stage_decode_together(self):
        """Three jobs ask for a stage; one batch takes the three, later stages come one by one."""
        group = RowGroup(3)
        answers = {}

        def job(index, stages):
            for stage in stages:
                answers.setdefault(index, []).append(group.decode({"stage": stage, "sampling": (1,), "job": index}))
            group.finish()

        threads = [
            Thread(target=job, args=(0, ["plan", "music"])),
            Thread(target=job, args=(1, ["plan", "abc", "music"])),
            Thread(target=job, args=(2, ["plan"])),
        ]
        for thread in threads:
            thread.start()
        batches = []
        while (batch := group.next_batch()) is not None:
            batches.append((batch[0]["stage"], sorted(r["job"] for r in batch)))
            group.deliver(batch, [f"{r['stage']}-{r['job']}" for r in batch])
        for thread in threads:
            thread.join()
        self.assertEqual(batches[0], ("plan", [0, 1, 2]))
        # Job 0 waits at the music stage while job 1 writes its score; then both decode music tokens together.
        self.assertEqual(batches[1:], [("abc", [1]), ("music", [0, 1])])
        self.assertEqual(answers[1], ["plan-1", "abc-1", "music-1"])

    def test_a_failed_decode_reaches_its_rows(self):
        group = RowGroup(1)
        failure = []
        thread = Thread(
            target=lambda: failure.append(
                self.assertRaises(RuntimeError, group.decode, {"stage": "music", "sampling": ()})
            )
        )
        thread.start()
        batch = group.next_batch()
        group.deliver(batch, [RuntimeError("out of memory")])
        thread.join()
        group.finish()
        self.assertIsNone(group.next_batch())


if __name__ == "__main__":
    unittest.main()
