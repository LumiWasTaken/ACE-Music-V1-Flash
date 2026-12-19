"""Native HTTP/state/lifecycle integration tests with a no-model executor.

Run after cargo build: python src/tests/cli/service.py
"""

from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
from pathlib import Path
import signal
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import tomllib
import unittest
import urllib.error
import urllib.request
import venv

ROOT = Path(__file__).resolve().parents[3]
BINARY = ROOT / "target/debug/acemusic"
FAKE = Path(__file__).with_name("fake_engine.py")


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


class ShutdownTest(unittest.TestCase):
    def test_stop_waits_for_a_draining_listener_without_requiring_model_info(self):
        # Acknowledgement can arrive before the executor has finished shutting
        # down. The listener can still be bound while HTTP is no longer served.
        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                self.rfile.read(int(self.headers["Content-Length"]))
                self.send_response(200 if self.path == "/api/shutdown" else 404)
                self.end_headers()
                self.wfile.write(b'{"shutting_down":true}')

        with HTTPServer(("127.0.0.1", 0), Handler) as server:
            host = f"http://127.0.0.1:{server.server_port}"
            server.timeout = 5
            child = subprocess.Popen(
                [str(BINARY), "service", "stop", "--json"],
                env=dict(os.environ, ACEMUSIC_HOST=host),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            self.addCleanup(child.kill)
            server.handle_request()
            # Exceed the old /api/info timeout. Do not accept any further requests.
            time.sleep(3.6)
            premature = child.poll()
        output, error = child.communicate(timeout=10)
        self.assertIsNone(premature, error.decode())
        self.assertEqual(child.returncode, 0, error.decode())
        self.assertFalse(json.loads(output)["running"])


class NativeService(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        fake = self.root / "python"
        fake.write_text(
            f'#!{sys.executable}\nimport runpy,sys\nsys.argv=sys.argv[2:]\nrunpy.run_path({str(FAKE)!r},run_name="__main__")\n'
        )
        fake.chmod(0o755)
        self.port = free_port()
        self.env = dict(
            os.environ,
            ACEMUSIC_PYTHON=str(fake),
            ACEMUSIC_RUNTIME_DIR=str(self.root / "managed-runtime"),
            # Interpreter discovery regressions must fail without downloading uv
            # or creating an environment outside this test's temporary directory.
            ACEMUSIC_UV=str(self.root / "no-real-uv"),
            XDG_CONFIG_HOME=str(self.root / "config"),
        )
        self.start()
        self.addCleanup(self.stop)

    def start(self, *launch_flags):
        self.log = (self.root / "service.log").open("ab")
        self.process = subprocess.Popen(
            [
                str(BINARY),
                "serve",
                "--out",
                str(self.root / "audio"),
                "--port",
                str(self.port),
                *launch_flags,
            ],
            env=self.env,
            stdout=self.log,
            stderr=self.log,
        )
        self.wait(lambda: self.call("/api/info")["readiness"] == "ready")

    def stop(self):
        if self.process.poll() is None:
            self.process.send_signal(signal.SIGTERM)
            try:
                self.process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
                self.fail("Service did not shut down")
        self.log.close()

    def call(self, path, data=None):
        request = urllib.request.Request(
            f"http://127.0.0.1:{self.port}{path}",
            data=None if data is None else json.dumps(data).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=3) as response:
            return json.load(response)

    def wait(self, predicate, timeout=8):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            try:
                if predicate():
                    return
            except (OSError, urllib.error.URLError):
                pass
            time.sleep(0.03)
        self.fail((self.root / "service.log").read_text())

    def test_installed_models_rescans_only_the_active_directory(self):
        self.stop()
        models = self.root / "models"
        for folder in ("lm", "dit", "decoder", "drafter"):
            (models / folder).mkdir(parents=True)
            (models / folder / "config.json").write_text("{}")
        self.start("--models", str(models))
        initial = self.call("/api/models/installed")
        self.assertTrue(initial["flash"])
        self.assertFalse(initial["yue2"])
        self.assertEqual(initial["step15"], [])
        (models / "decoder" / "config.json").unlink()
        self.assertFalse(self.call("/api/models/installed")["flash"])

    def test_failed_model_switch_restores_the_previous_executor(self):
        # Sparse placeholders satisfy the size-only preflight. The fake peer
        # accepts import probes but deliberately fails to warm up native YuE2.
        models = self.root / "models"
        inventory = json.loads((ROOT / "acemusic/data/addons.json").read_text())
        for component in inventory:
            if component["id"] == "yue2":
                for item in component["files"]:
                    path = models / component["directory"] / item["path"]
                    path.parent.mkdir(parents=True, exist_ok=True)
                    with path.open("wb") as stream:
                        stream.truncate(item["size"])
        fake = self.root / "python"
        fake.write_text(
            f"#!{sys.executable}\nimport runpy,sys\n"
            "if '-c' in sys.argv: sys.exit(0)\n"
            "sys.argv = sys.argv[2:]\n"
            f"runpy.run_path({str(FAKE)!r},run_name='__main__')\n"
        )
        (self.root / "fail-yue2").touch()
        audio = self.root / "audio"
        response = self.call("/api/settings", dict(models=str(models), audio=str(audio), launch={"model": "yue2"}))
        self.assertTrue(response["restarting"])
        starts = audio / "engine-starts.jsonl"
        self.wait(lambda: len(starts.read_text().splitlines()) >= 3, timeout=20)
        self.wait(lambda: self.call("/api/info")["readiness"] == "ready")
        restored = self.call("/api/launch")
        self.assertEqual(restored.get("model", "flash"), "flash")
        self.assertTrue(restored["model_restored"])
        saved = json.loads((self.root / "config/acemusic/settings.json").read_text())
        self.assertNotIn("pending_model", saved)
        self.assertNotIn("--yue2", json.loads((audio / "engine-args.json").read_text()))

    def test_lora_load_rollback_history_and_unload(self):
        models = self.root / "models"
        for folder in ("lm", "dit", "decoder"):
            (models / folder).mkdir(parents=True)
        settings = dict(models=str(models), audio=str(self.root / "audio"))
        adapter = self.root / "蓝 调.safetensors"
        broken = self.root / "broken.safetensors"
        for path in (adapter, broken):
            path.touch()

        def switch(path):
            launch = {"lora": str(path), "lora_scale": 0.75} if path else {"lora": None}
            self.assertTrue(self.call("/api/settings", dict(settings, launch=launch))["restarting"])

        def adapter_ready():
            # A poll can still reach the old listener during intentional shutdown.
            info = self.call("/api/info")
            self.assertIn(info["readiness"], ("warming", "ready"))
            if info["readiness"] == "ready":
                self.assertEqual(info["lora"]["scale"], 0.75)
                return True
            return False

        switch(adapter)
        self.wait(adapter_ready)
        self.assertEqual(self.call("/api/info")["lora"]["name"], adapter.stem)
        song = self.call("/api/sessions", {"caption": "Jazz", "duration": 0.1})
        self.assertNotIn(str(adapter), json.dumps(song, ensure_ascii=False))
        self.wait(lambda: self.call("/api/sessions")["sessions"][0]["status"] == "complete")
        switch(broken)
        self.wait(lambda: self.call("/api/launch").get("lora_error") == "Incompatible test adapter", timeout=20)
        self.assertNotIn("model_restored", self.call("/api/launch"))
        self.assertEqual(self.call("/api/info")["lora"]["name"], adapter.stem)
        adapter.unlink()
        switch(None)
        self.wait(lambda: "lora" not in self.call("/api/info"))
        self.assertEqual(
            self.call("/api/sessions?source=1")["sessions"][0]["source"]["lora"], {"name": adapter.stem, "scale": 0.75}
        )

    def test_cli_lora_strength_must_match_to_resume(self):
        adapter = self.root / "style.safetensors"
        adapter.touch()
        self.stop()
        self.start("--lora", str(adapter))
        self.assertEqual(self.call("/api/info")["lora"]["scale"], 1)
        job = self.call("/api/sessions", dict(caption="Jazz", duration=10))
        path = "/api/sessions/" + job["id"]
        self.wait(lambda: self.call(path)["status"] == "running")
        self.call(path + "/pause", {})
        self.wait(lambda: self.call(path)["status"] == "paused" and not self.call("/api/info")["busy"])

        self.stop()
        self.start("--lora", str(adapter), "--lora-scale", "0.5")
        with self.assertRaises(urllib.error.HTTPError) as error:
            self.call(path + "/resume", {})
        self.assertIn("original LoRA", error.exception.read().decode())
        self.stop()
        self.start("--lora", str(adapter), "--lora-scale", "1.0")
        self.call(path + "/resume", {})
        self.wait(lambda: self.call(path)["status"] == "running")

    def test_loop_depth_reaches_worker_on_restart_and_explicit_overrides_win(self):
        """Exercise the settings API, saved choices, CLI and worker environment together."""
        def applied(depth, source):
            self.assertEqual(self.call("/api/launch")["loop_depth"], depth)
            self.assertEqual(self.call("/api/launch")["loop_depth_source"], source)
            starts = (self.root / "audio/engine-starts.jsonl").read_text().splitlines()
            self.assertEqual(json.loads(starts[-1])["loop_depth"], str(depth))

        applied(2, "default")
        models = self.root / "models"
        for folder in ("lm", "dit", "decoder"):
            (models / folder).mkdir(parents=True)
        settings = dict(models=str(models), audio=str(self.root / "audio"))
        for invalid in (0, 4, "3", 1.5, True):
            with self.assertRaises(urllib.error.HTTPError) as error:
                self.call("/api/settings", dict(settings, launch={"mode": "auto", "loop_depth": invalid}))
            self.assertEqual(error.exception.code, 400)

        self.call("/api/settings", dict(settings, launch={"mode": "auto", "loop_depth": 3}))
        self.wait(lambda: self.call("/api/launch")["loop_depth"] == 3)
        applied(3, "settings")
        self.stop()
        self.env["ACEMUSIC_LOOP_DEPTH"] = "1"
        self.start()
        applied(1, "env")
        self.stop()
        self.start("--loop-depth", "2")
        applied(2, "cli")

    def test_applied_model_precision_is_saved_for_the_next_start(self):
        settings = self.root / "config/acemusic/settings.json"
        self.call("/api/desktop", {"close_to_tray": True})
        request = urllib.request.Request(
            f"http://127.0.0.1:{self.port}/api/model/initialize",
            data=json.dumps({"weight_bits": 16}).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=3) as response:
            self.assertEqual(response.status, 202)
        self.wait(lambda: json.loads(settings.read_text()).get("mlx_bits") == 16)
        self.assertEqual(self.call("/api/info")["flash_precision"], "BF16")
        # Other saved settings are kept.
        self.assertTrue(json.loads(settings.read_text())["close_to_tray"])

    def test_restart_preserves_queued_song_without_running_it_at_another_depth(self):
        jobs = self.call("/api/sessions", dict(caption="Same depth", duration=10, batch=2))
        running, waiting = jobs["batch"]
        self.wait(lambda: self.call("/api/info")["queued"] == [waiting])
        self.assertFalse(any(row.get("orphaned") for row in self.call("/api/sessions")["sessions"]))
        self.stop()
        self.env["FAKE_MISSING_SESSION"] = waiting
        self.start("--loop-depth", "1")
        # The library can identify a stranded song even though it cannot be opened.
        history = {row["id"]: row for row in self.call("/api/sessions")["sessions"]}
        self.assertEqual(history[waiting]["status"], "queued")
        self.assertTrue(history[waiting]["orphaned"])
        self.assertNotIn("orphaned", history[running])
        with self.assertRaises(urllib.error.HTTPError) as error:
            self.call("/api/sessions/" + waiting)
        self.assertEqual(error.exception.code, 404)
        self.assertEqual(self.call("/api/info")["queued"], [])
        self.assertFalse(self.call("/api/info")["busy"])
        self.assertEqual(self.call("/api/sessions/" + running)["status"], "paused")
        # It will never run, so it can be deleted (#39); a queued song in the queue cannot.
        self.call("/api/library", {"action": "delete_song", "id": waiting})
        self.assertNotIn(waiting, [song["id"] for song in self.call("/api/sessions")["sessions"]])

    def test_tunnel_reports_upstream_depth_and_keeps_settings_local(self):
        self.stop()
        self.start("--loop-depth", "3")
        upstream = self.port
        proxy_port = free_port()
        proxy = subprocess.Popen(
            [str(BINARY), "serve", "--port", str(proxy_port), "--upstream-port", str(upstream)],
            env=self.env, stdout=self.log, stderr=self.log,
        )
        try:
            self.port = proxy_port
            self.wait(lambda: self.call("/api/info")["loop_depth"] == 3)
            for path, body in (("/api/launch", None), ("/api/settings", {"launch": {"loop_depth": 1}})):
                with self.assertRaises(urllib.error.HTTPError) as error:
                    self.call(path, body)
                self.assertEqual(error.exception.code, 404)
        finally:
            self.port = upstream
            proxy.terminate()
            proxy.wait(timeout=5)
        self.assertEqual(self.call("/api/launch")["loop_depth"], 3)

    def test_loop_change_preserves_a_paused_song_and_refuses_an_active_song(self):
        models = self.root / "models"
        for folder in ("lm", "dit", "decoder"):
            (models / folder).mkdir(parents=True)
        settings = dict(models=str(models), audio=str(self.root / "audio"), launch={"loop_depth": 3})
        job = self.call("/api/sessions", dict(caption="Switch depth", duration=10))
        path = "/api/sessions/" + job["id"]
        self.wait(lambda: self.call(path)["status"] == "running")
        with self.assertRaises(urllib.error.HTTPError):
            self.call("/api/settings", settings)
        self.assertEqual(self.call("/api/launch")["loop_depth"], 2)
        self.call(path + "/pause", {})
        self.wait(lambda: self.call(path)["status"] == "paused" and not self.call("/api/info")["busy"])
        events = self.call(path + "/events")
        self.call("/api/settings", settings)
        self.wait(lambda: self.call("/api/info").get("loop_depth") == 3)
        self.assertEqual(self.call(path)["status"], "paused")
        self.assertEqual(self.call(path + "/events"), events)
        with self.assertRaises(urllib.error.HTTPError) as error:
            self.call(path + "/resume", {})
        self.assertIn("depth to 2", error.exception.read().decode())
        settings["launch"]["loop_depth"] = 2
        self.call("/api/settings", settings)
        self.wait(lambda: self.call("/api/info").get("loop_depth") == 2)
        self.call(path + "/resume", {})
        self.wait(lambda: self.call(path)["status"] == "running")

    def test_symlinked_installed_cli_finds_its_own_python(self):
        self.stop()
        # Use a real isolated interpreter. A script that always starts the fake
        # engine cannot answer the CLI's wheel version and module probes.
        environment = self.root / "environment"
        venv.create(environment, symlinks=True, with_pip=False)
        installed = environment / "bin"
        shutil.copy2(BINARY, installed / "acemusic")
        packages = Path(subprocess.check_output(
            [installed / "python", "-I", "-c", "import sysconfig; print(sysconfig.get_path('purelib'))"],
            text=True,
        ).strip())
        self.assertTrue(packages.resolve().is_relative_to(environment.resolve()))
        package = packages / "acemusic"
        package.mkdir()
        (package / "__init__.py").touch()
        shutil.copy2(FAKE, package / "engine.py")
        version = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
        metadata = packages / f"acemusic-{version}.dist-info"
        metadata.mkdir()
        (metadata / "METADATA").write_text(f"Metadata-Version: 2.1\nName: acemusic\nVersion: {version}\n")
        entry = self.root / "acemusic"
        entry.symlink_to(installed / "acemusic")
        env = dict(self.env)
        env.pop("ACEMUSIC_PYTHON", None)
        env.pop("VIRTUAL_ENV", None)
        self.log = (self.root / "service.log").open("ab")
        self.process = subprocess.Popen(
            [
                str(entry),
                "serve",
                "--out",
                str(self.root / "audio"),
                "--port",
                str(self.port),
            ],
            env=env,
            cwd=self.root,
            stdout=self.log,
            stderr=self.log,
        )
        self.wait(lambda: self.call("/api/info")["readiness"] == "ready")

    def test_queue_capacity_pause_confirmation_resume_and_stop(self):
        batch = self.call("/api/sessions", dict(caption="test", batch=4, concurrency=2, duration=2))
        ids = batch["batch"]
        self.wait(lambda: len(self.call("/api/info")["running"]) == 2)
        info = self.call("/api/info")
        self.assertEqual(len(info["queued"]), 2)
        self.assertTrue((self.root / "audio/versions" / ids[0] / "session.json").is_file())
        self.assertFalse((self.root / "audio/service.sqlite3").exists())
        self.call(f"/api/sessions/{ids[0]}/pause", {})
        self.wait(lambda: self.call(f"/api/sessions/{ids[0]}")["status"] == "paused")
        self.assertEqual(self.call(f"/api/sessions/{ids[1]}")["status"], "running")
        self.call(f"/api/sessions/{ids[2]}/stop", {})
        self.assertEqual(self.call(f"/api/sessions/{ids[2]}")["status"], "queued")
        self.wait(lambda: not self.call("/api/info")["running"])
        self.call(f"/api/sessions/{ids[0]}/resume", {})
        self.wait(
            lambda: all(self.call(f"/api/sessions/{key}")["status"] in ("complete", "stopped") for key in ids),
            10,
        )
        events = self.call(f"/api/sessions/{ids[0]}/events")["events"]
        self.assertEqual([e["seq"] for e in events], list(range(1, len(events) + 1)))
        statuses = [e["status"] for e in events if e["event"] == "status"]
        self.assertLess(statuses.index("pausing"), statuses.index("paused"))

    def test_delete_song_removes_files_and_memberships_across_restart(self):
        key, other = self.call("/api/sessions", dict(caption="Take", batch=2, duration=0.1))["batch"]
        self.wait(lambda: self.call(f"/api/sessions/{other}")["status"] == "complete")
        for name in ("Mix", "Favourites"):
            library = self.call("/api/library", dict(action="create_playlist", name=name))
            playlist = library["playlists"][-1]["id"]
            for song in (key, other):
                self.call("/api/library", dict(action="add_song", id=playlist, song=song))
        folder = self.root / "audio/versions" / key
        (folder / "audio.f32").write_bytes(b"audio")
        source = self.root / "audio/cover-sources" / key
        source.mkdir(parents=True)
        (source / "song.flac").write_bytes(b"transcription source")
        self.call("/api/library", dict(action="remove_song", id=playlist, song=key))
        self.assertTrue(folder.is_dir())
        self.call("/api/library", dict(action="add_song", id=playlist, song=key))

        library = self.call("/api/library", dict(action="delete_song", id=key))
        self.assertEqual([p["songs"] for p in library["playlists"]], [[other], [other]])
        self.assertFalse(folder.exists())
        self.assertFalse(source.exists())
        with self.assertRaises(urllib.error.HTTPError) as missing:
            self.call(f"/api/sessions/{key}")
        with missing.exception as response:
            self.assertEqual(response.code, 404)
        self.stop()
        self.start()
        self.assertEqual(self.call("/api/library"), library)
        self.assertEqual([s["id"] for s in self.call("/api/sessions")["sessions"]], [other])

    def test_delete_song_rejects_active_queued_and_unknown_songs(self):
        keys = self.call("/api/sessions", dict(caption="Busy", batch=2, duration=5))["batch"]
        self.wait(lambda: len(self.call("/api/info")["running"]) == 1)
        for key in [*keys, "../versions", "0" * 32]:
            with self.assertRaises(urllib.error.HTTPError) as error:
                self.call("/api/library", dict(action="delete_song", id=key))
            with error.exception as response:
                self.assertEqual(response.code, 400)
        self.assertCountEqual([s["id"] for s in self.call("/api/sessions")["sessions"]], keys)

    def test_live_progress_is_opt_in_and_not_replayed(self):
        key = self.call("/api/sessions", dict(caption="progress", duration=1))["id"]
        path = f"/api/sessions/{key}/events"
        self.wait(lambda: self.call(path + "?since=0&progress=1")["progress"])
        plain = self.call(path)
        self.assertNotIn("progress", plain)
        self.assertEqual([event["event"] for event in plain["events"]], ["status"])
        snapshot = self.call(path + "?since=1&progress=1")
        self.assertEqual(snapshot["events"], [])
        self.assertEqual(snapshot["progress"]["current"], 128)
        self.wait(lambda: self.call(path)["status"] == "complete")
        self.assertIsNone(self.call(path + "?progress=1")["progress"])

    def test_persistence_collections_prompts_and_restart(self):
        song = self.call("/api/sessions", dict(caption="Morning", duration=0.1))
        key = song["id"]
        self.wait(lambda: self.call(f"/api/sessions/{key}")["status"] == "complete")
        library = self.call("/api/library", dict(action="create_workspace", name="New"))
        workspace = library["workspaces"][-1]["id"]
        self.call(
            f"/api/sessions/{key}/song",
            dict(title="海边", rating=1, workspace=workspace),
        )
        prompt = self.call("/api/prompts", dict(action="save", caption="Morning", lyrics="Words"))
        self.assertEqual(
            self.call("/api/prompts", dict(action="save", caption="Morning", lyrics="Words")),
            prompt,
        )
        before = self.call(f"/api/sessions/{key}/events")
        self.stop()
        self.start()
        self.assertEqual(self.call(f"/api/sessions/{key}/events"), before)
        history = self.call("/api/sessions?q=%E6%B5%B7")["sessions"][0]
        self.assertEqual(history["title"], "海边")
        self.assertNotIn("source", history)
        sourced = self.call("/api/sessions?q=%E6%B5%B7&source=1")["sessions"][0]
        self.assertEqual(sourced.pop("source"), {"model": "flash"})
        self.assertEqual(sourced, history)
        self.assertEqual(len(self.call("/api/prompts")["prompts"]), 1)
        self.call("/api/library", dict(action="delete_workspace", id=workspace))
        self.assertEqual(self.call(f"/api/sessions/{key}")["song"]["workspace"], "default")

    def test_duplicate_library_and_listener_do_not_start_executor(self):
        for port in (self.port, free_port()):
            result = subprocess.run(
                [
                    str(BINARY),
                    "serve",
                    "--out",
                    str(self.root / "audio"),
                    "--port",
                    str(port),
                ],
                env=self.env,
                capture_output=True,
                timeout=3,
            )
            self.assertNotEqual(result.returncode, 0)
        self.assertEqual(self.call("/api/info")["readiness"], "ready")

    def test_engine_crash_fails_inflight_without_retry(self):
        song = self.call("/api/sessions", dict(caption="crash"))
        self.wait(lambda: self.call("/api/info")["readiness"] == "failed")
        self.assertEqual(self.call(f"/api/sessions/{song['id']}")["status"], "failed")
        self.stop()
        self.start()
        self.assertFalse(self.call("/api/info")["running"])
        self.assertEqual(self.call(f"/api/sessions/{song['id']}")["status"], "failed")

    def test_shutdown_reaps_executor_and_saves_pause(self):
        song = self.call("/api/sessions", dict(caption="long", duration=20))
        self.wait(lambda: bool(self.call("/api/info")["running"]))
        pid = int((self.root / "audio/engine.pid").read_text())
        self.stop()
        with self.assertRaises(ProcessLookupError):
            os.kill(pid, 0)
        self.start()
        self.assertEqual(self.call(f"/api/sessions/{song['id']}")["status"], "paused")

    def test_cli_shutdown_waits_for_exit_and_does_not_start_an_absent_service(self):
        env = dict(
            self.env,
            ACEMUSIC_HOST=f"http://127.0.0.1:{self.port}",
            NO_PROXY="127.0.0.1,localhost",
            no_proxy="127.0.0.1,localhost",
        )
        pid = int((self.root / "audio/engine.pid").read_text())
        result = subprocess.run(
            [str(BINARY), "service", "stop", "--json", "--quiet"], env=env, capture_output=True, timeout=10
        )
        self.assertEqual(result.returncode, 0, result.stderr.decode())
        self.assertEqual(json.loads(result.stdout), {"running": False, "host": env["ACEMUSIC_HOST"]})
        self.assertEqual(result.stderr, b"")
        self.assertEqual(self.process.wait(timeout=5), 0)
        with self.assertRaises(ProcessLookupError):
            os.kill(pid, 0)
        # Even an unusable model interpreter must not matter to shutdown while
        # the service is absent. A repeated shutdown is a successful no-op.
        env["ACEMUSIC_PYTHON"] = str(self.root / "missing-python")
        again = subprocess.run([str(BINARY), "service", "stop", "--json"], env=env, capture_output=True, timeout=5)
        self.assertEqual(again.returncode, 0, again.stderr.decode())
        self.assertEqual(json.loads(again.stdout)["running"], False)

    def cli(self, *arguments, env=None, timeout=12):
        return subprocess.run(
            [str(BINARY), *arguments],
            env=env or self.client_env(),
            capture_output=True,
            text=True,
            timeout=timeout,
        )

    def client_env(self):
        return dict(
            self.env,
            ACEMUSIC_HOST=f"http://127.0.0.1:{self.port}",
            NO_PROXY="127.0.0.1,localhost",
            no_proxy="127.0.0.1,localhost",
        )

    def background_setup(self):
        # Every detached service gets a cleanup even when an assertion fails.
        self.stop()
        self.addCleanup(lambda: self.cli("service", "stop", "--quiet"))
        return ["service", "start", "--out", str(self.root / "audio"), "--port", str(self.port), "--json", "--quiet"]

    def test_service_start_reuses_and_rejects_config_conflicts(self):
        pid = (self.root / "audio/engine.pid").read_text()
        for arguments in [[], ["--out", str(self.root / "audio"), "--bits", "4"]]:
            result = self.cli("service", "start", "--json", *arguments)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(
                json.loads(result.stdout),
                {
                    "running": True,
                    "readiness": "ready",
                    "host": f"http://127.0.0.1:{self.port}",
                },
            )
        conflict = self.cli("service", "start", "--bits", "8")
        self.assertEqual(conflict.returncode, 1)
        self.assertIn("service stop", conflict.stderr)
        self.assertEqual((self.root / "audio/engine.pid").read_text(), pid)
        self.assertEqual(self.cli("shutdown").returncode, 2)

    def test_background_start_forwards_options(self):
        arguments = self.background_setup()
        options = {
            "models": str(self.root / "models with spaces"),
            "bits": "8",
            "backend": "mlx",
            "lm-backend": "mlx",
            "audio-device": "cpu",
            "target": str(self.root / "target"),
            "drafter": str(self.root / "drafter"),
            "dit": str(self.root / "dit"),
            "decoder": str(self.root / "decoder"),
            "ar-python": str(self.root / "ar python"),
            "audio-python": str(self.root / "audio python"),
            "commands": str(self.root / "commands.json"),
            "kv-cache-memory-bytes": "1024",
            "gpu-memory-utilization": "0.5",
        }
        for name, value in options.items():
            arguments.extend(["--" + name, value])
        arguments.extend(["--staged", "--fixed-window"])
        # --port must win even when the client's default host points elsewhere.
        env = dict(self.client_env(), ACEMUSIC_HOST="http://127.0.0.1:1")
        result = self.cli(*arguments, env=env)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue(json.loads(result.stdout)["running"])
        self.assertEqual(result.stderr, "")
        forwarded = json.loads((self.root / "audio/engine-args.json").read_text())
        for name, value in options.items():
            self.assertEqual(forwarded[forwarded.index("--" + name) + 1], value)
        self.assertIn("--staged", forwarded)
        engine_pid = int((self.root / "audio/engine.pid").read_text())
        self.assertEqual(self.cli("service", "stop").returncode, 0)
        with self.assertRaises(ProcessLookupError):
            os.kill(engine_pid, 0)

    def test_background_service_names_its_log_for_the_page(self):
        # A foreground service writes wherever its caller sent stderr; it names no file.
        self.assertNotIn("log", self.call("/api/launch"))
        result = self.cli(*self.background_setup())
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.call("/api/launch")["log"], str(self.root / "config/acemusic/service.log"))

    def test_start_creates_output_under_symlinked_parent(self):
        arguments = self.background_setup()
        alias = self.root / "alias"
        alias.symlink_to(self.root, target_is_directory=True)
        output = alias / "new songs"
        arguments[arguments.index("--out") + 1] = str(output)
        result = self.cli(*arguments)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue((output / "engine.pid").exists())
        self.assertEqual(self.cli(*arguments).returncode, 0)
        self.assertEqual(len((output / "engine-starts.jsonl").read_text().splitlines()), 1)

    def test_start_waits_for_ready_and_ctrl_c_leaves_background_service(self):
        arguments = self.background_setup()
        gate = self.root / "warmup gate"
        env = dict(self.client_env(), FAKE_WARMUP_GATE=str(gate))
        process = subprocess.Popen([str(BINARY), *arguments], env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        self.addCleanup(lambda: process.poll() is None and process.kill())
        self.wait(lambda: self.call("/api/info")["readiness"] == "warming")
        self.assertIsNone(process.poll())
        process.send_signal(signal.SIGINT)
        process.communicate(timeout=5)
        self.assertEqual(process.returncode, 130)
        self.assertEqual(self.call("/api/info")["readiness"], "warming")
        gate.touch()
        result = self.cli("service", "start", "--json")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)["readiness"], "ready")

    def test_service_stop_during_warmup(self):
        arguments = self.background_setup()
        env = dict(self.client_env(), FAKE_WARMUP_GATE=str(self.root / "never-ready"))
        process = subprocess.Popen([str(BINARY), *arguments], env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        self.addCleanup(lambda: process.poll() is None and process.kill())
        self.wait(lambda: self.call("/api/info")["readiness"] == "warming")
        result = self.cli("service", "stop", "--json")
        self.assertEqual(result.returncode, 0, result.stderr)
        process.communicate(timeout=5)
        self.assertEqual(process.returncode, 1)

    def test_start_reports_warmup_failure(self):
        arguments = self.background_setup()
        gate = self.root / "failed-gate"
        env = dict(self.client_env(), FAKE_WARMUP_GATE=str(gate), FAKE_WARMUP_FAIL="1")
        process = subprocess.Popen([str(BINARY), *arguments], env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        self.addCleanup(lambda: process.poll() is None and process.kill())
        self.wait(lambda: self.call("/api/info")["readiness"] == "warming")
        gate.touch()
        stdout, stderr = process.communicate(timeout=5)
        self.assertEqual(process.returncode, 1)
        self.assertEqual(stdout, b"")
        self.assertIn(b"could not load", stderr)

    def test_start_reports_each_model_and_keeps_json_clean(self):
        arguments = self.background_setup()
        arguments.remove("--quiet")
        gate = self.root / "startup-gate"
        env = dict(self.client_env(), FAKE_WARMUP_GATE=str(gate), FAKE_STARTUP_PROGRESS="1")
        process = subprocess.Popen([str(BINARY), *arguments], env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        self.addCleanup(lambda: process.poll() is None and process.kill())
        self.wait(lambda: self.call("/api/info")["readiness"] == "warming")
        gate.touch()
        stdout, stderr = process.communicate(timeout=8)
        self.assertEqual(process.returncode, 0, stderr.decode())
        self.assertEqual(json.loads(stdout)["readiness"], "ready")
        log = stderr.decode()
        service_log = (self.root / "config/acemusic/service.log").read_text()
        models = [
            ("Language model", "1.25"),
            ("DSpark drafter", "0.75"),
            ("DiT", "2.50"),
            ("Audio decoder", "0.50"),
        ]
        for name, seconds in models:
            line = f"Loaded {name} [fixture] in {seconds} s"
            self.assertIn(name, log)
            self.assertIn(f"{seconds}s", log)
            self.assertIn(line, service_log)
        self.assertIn("✓ Ready · Startup", log)
        self.assertIn("warmup 4.20s", log)
        self.assertIn("warmup shared with LM", log)
        self.assertIn("Fixture GPU", log)
        self.assertIn("48.0 GiB total · 20.0 GiB available (est.)", log)
        self.assertNotIn("\x1b", log)
        self.assertNotIn("/fixture/Language model", log)
        self.assertEqual(len(self.call("/api/startup")["models"]), 4)

    def test_foreground_ctrl_c_closes_service(self):
        pid = int((self.root / "audio/engine.pid").read_text())
        self.process.send_signal(signal.SIGINT)
        self.assertEqual(self.process.wait(timeout=10), 0)
        with self.assertRaises(ProcessLookupError):
            os.kill(pid, 0)

    def test_http_shutdown_checkpoints_active_song(self):
        song = self.call("/api/sessions", dict(caption="long", duration=20))
        self.wait(lambda: bool(self.call("/api/info")["running"]))
        request = urllib.request.Request(
            f"http://127.0.0.1:{self.port}/api/shutdown", data=b"{}", headers={"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(request, timeout=3) as response:
            self.assertEqual(response.status, 202)
            self.assertEqual(json.load(response), {"shutting_down": True})
        self.assertEqual(self.process.wait(timeout=10), 0)
        # Reopen the saved library to check the same checkpoint behavior as Ctrl-C.
        self.log.close()
        self.start()
        self.assertEqual(self.call(f"/api/sessions/{song['id']}")["status"], "paused")

    def test_pause_and_stop_do_not_start_an_absent_service(self):
        self.stop()
        env = dict(
            self.env,
            ACEMUSIC_HOST=f"http://127.0.0.1:{self.port}",
            ACEMUSIC_PYTHON=str(self.root / "missing-python"),
            NO_PROXY="127.0.0.1,localhost",
            no_proxy="127.0.0.1,localhost",
        )
        for command in ("pause", "stop"):
            with self.subTest(command=command):
                result = subprocess.run([str(BINARY), command], env=env, capture_output=True, timeout=5)
                self.assertEqual(result.returncode, 1)
                self.assertIn(b"no song was changed", result.stderr)
                self.assertEqual(result.stdout, b"")

    @unittest.skipUnless(
        os.environ.get("ACEMUSIC_TEST_PYTHON"),
        "Set ACEMUSIC_TEST_PYTHON for real executor supervision without models",
    )
    def test_killed_supervisor_reaps_real_executor_and_worker_group(self):
        self.stop()
        commands = self.root / "workers.json"
        sleeper = [
            os.environ["ACEMUSIC_TEST_PYTHON"],
            "-c",
            "import time; time.sleep(120)",
        ]
        commands.write_text(json.dumps({"lm": sleeper, "audio": sleeper}))
        self.env["ACEMUSIC_PYTHON"] = os.environ["ACEMUSIC_TEST_PYTHON"]
        self.log = (self.root / "service.log").open("ab")
        self.process = subprocess.Popen(
            [
                str(BINARY),
                "serve",
                "--out",
                str(self.root / "orphan"),
                "--port",
                str(self.port),
                "--commands",
                str(commands),
            ],
            env=self.env,
            stdout=self.log,
            stderr=self.log,
        )
        self.wait(lambda: self.call("/api/info")["readiness"] == "warming")
        rows = subprocess.check_output(["ps", "-axo", "pid,ppid"], text=True).splitlines()[1:]
        pairs = [tuple(map(int, row.split())) for row in rows]
        children = [pid for pid, parent in pairs if parent == self.process.pid]
        self.assertEqual(len(children), 1)
        descendants = children + [pid for pid, parent in pairs if parent in children]
        self.assertGreaterEqual(len(descendants), 3)
        self.process.kill()
        self.process.wait()

        def gone():
            for pid in descendants:
                try:
                    os.kill(pid, 0)
                    return False
                except ProcessLookupError:
                    pass
            return True

        self.wait(gone)

    def test_errors_limits_static_and_invalid_metrics(self):
        with self.assertRaises(urllib.error.HTTPError) as error:
            self.call("/api/sessions", dict(caption="test", batch=-1))
        self.assertEqual(error.exception.code, 400)
        with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/") as response:
            self.assertIn(b"<html", response.read())
        with self.assertRaises(urllib.error.HTTPError):
            self.call("/api/sessions?offset=-1")
        with self.assertRaises(urllib.error.HTTPError):
            self.call("/api/sessions", {})


if __name__ == "__main__":
    unittest.main(verbosity=2)
