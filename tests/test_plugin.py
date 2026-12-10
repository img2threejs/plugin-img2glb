import base64
import io
import json
import os
import runpy
import struct
import subprocess
import sys
import tempfile
import time
import unittest
import zlib
from contextlib import redirect_stderr, redirect_stdout
from http.client import RemoteDisconnected
from pathlib import Path
from urllib.error import HTTPError
from unittest.mock import patch

PLUGIN_DIR = Path(__file__).resolve().parent.parent
HARNESS = Path(os.environ.get("IMG2_HARNESS_PATH", PLUGIN_DIR.parent / "img2-harness")).resolve()
TOOL = PLUGIN_DIR / "tools" / "img2glb.py"
GATE = PLUGIN_DIR / "tools" / "gate_glb_artifact.py"


def write_png(path):
    def chunk(tag, body):
        return struct.pack(">I", len(body)) + tag + body + struct.pack(">I", zlib.crc32(tag + body) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", 32, 32, 8, 2, 0, 0, 0)
    idat = zlib.compress((b"\x00" + b"\xff\x00\x00" * 32) * 32)
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", idat) + chunk(b"IEND", b""))


def write_minimal_glb(path, declared_length=None):
    body = b"\x00" * 8
    total = 12 + len(body)
    path.parent.mkdir(parents=True, exist_ok=True)
    declared = total if declared_length is None else declared_length
    path.write_bytes(b"glTF" + struct.pack("<II", 2, declared) + body)


class PluginCase(unittest.TestCase):
    def setUp(self):
        if not HARNESS.is_dir():
            raise AssertionError(
                "harness checkout not found at %s; set IMG2_HARNESS_PATH" % HARNESS
            )
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        base = Path(tmp.name)
        self.home = base / "img2home"
        self.home.mkdir()
        (self.home / "harness").symlink_to(HARNESS)
        self.workspace = base / "ws"
        self.workspace.mkdir()
        self.image = self.workspace / "photo.png"
        write_png(self.image)
        self.env = dict(
            os.environ,
            IMG2_HOME=str(self.home),
            PYTHONPATH=str(self.home / "harness"),
        )
        self.env.pop("IMG2THREEJS_HOME", None)

    def run_py(self, *argv):
        return subprocess.run(
            [sys.executable, *map(str, argv)],
            env=self.env,
            cwd=self.workspace,
            capture_output=True,
            text=True,
        )

    def glb_artifact(self):
        return self.workspace / ".img2" / "artifacts" / "img2glb" / "photo.glb"

    def write_generate_state(self, stem="photo"):
        state_dir = self.workspace / ".img2"
        state_dir.mkdir(parents=True, exist_ok=True)
        (state_dir / "state.json").write_text(json.dumps({
            "version": 1,
            "workspace": str(self.workspace.resolve()),
            "plugins": {"img2glb": {"lastGenerate": {"stem": stem}}},
        }) + "\n", encoding="utf-8")


class ProbeTests(PluginCase):
    def test_probe_valid_image_emits_plan(self):
        proc = self.run_py(TOOL, "--probe", "--image", self.image, "--workspace", self.workspace)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        doc = json.loads(proc.stdout)
        self.assertEqual(doc["kind"], "img2.probe")
        self.assertEqual(doc["version"], 1)
        self.assertEqual(doc["plugin"], "img2glb")
        self.assertEqual(doc["input"], str(self.image.resolve()))
        self.assertEqual(doc["wouldEmit"], [
            ".img2/artifacts/img2glb/photo.glb",
            ".img2/artifacts/img2glb/photo.report.json",
        ])

    def test_probe_records_state_in_own_subtree(self):
        proc = self.run_py(TOOL, "--probe", "--image", self.image, "--workspace", self.workspace)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        doc = json.loads((self.workspace / ".img2" / "state.json").read_text(encoding="utf-8"))
        self.assertEqual(doc["version"], 1)
        self.assertEqual(doc["plugins"]["img2glb"]["lastProbe"]["stem"], "photo")

    def test_probe_writes_no_artifacts(self):
        self.run_py(TOOL, "--probe", "--image", self.image, "--workspace", self.workspace)
        self.assertFalse((self.workspace / ".img2" / "artifacts").exists())

    def test_probe_missing_image_exits_2(self):
        proc = self.run_py(TOOL, "--probe", "--image", self.workspace / "nope.png",
                           "--workspace", self.workspace)
        self.assertEqual(proc.returncode, 2)
        self.assertIn("not found", proc.stderr)

    def test_probe_empty_image_exits_2(self):
        empty = self.workspace / "empty.png"
        empty.write_bytes(b"")
        proc = self.run_py(TOOL, "--probe", "--image", empty, "--workspace", self.workspace)
        self.assertEqual(proc.returncode, 2)
        self.assertIn("empty", proc.stderr)


class MeshyTests(PluginCase):
    def run_meshy(self, responses=(), *, key="mock-key", consent=True, extra=(), clock=None):
        stdout = io.StringIO()
        stderr = io.StringIO()
        with (patch.dict(os.environ, {"IMG2_HOME": str(self.home), "MESHY_API_KEY": key}),
              patch.object(sys, "path", sys.path.copy()),
              patch("urllib.request.urlopen", side_effect=responses) as http,
              patch("time.sleep") as wait,
              patch("time.monotonic", wraps=time.monotonic, side_effect=clock),
              redirect_stderr(stderr), redirect_stdout(stdout)):
            tool = runpy.run_path(str(TOOL))
            args = ["--image", str(self.image), "--workspace", str(self.workspace)]
            self.assertEqual(tool["parse_args"](args).provider, "trellis")
            if consent:
                args.append("--accept-meshy-upload")
            result = tool["main"]([*args, "--provider", "meshy", *extra])
        self.meshy_stdout = stdout.getvalue()
        return result, stderr.getvalue(), http, wait

    def download_response(self, glb, content_length=None):
        response = io.BytesIO(glb)
        response.headers = {} if content_length is None else {"Content-Length": str(content_length)}
        return response

    def task_response(self, body, retry_after=None):
        response = io.BytesIO(json.dumps(body).encode("utf-8"))
        response.headers = {} if retry_after is None else {"Retry-After": retry_after}
        return response

    def glb_bytes(self, gltf, chunks=b""):
        gltf += b" " * (-len(gltf) % 4)
        return (b"glTF" + struct.pack("<IIII", 2, 20 + len(gltf) + len(chunks), len(gltf), 0x4E4F534A)
                + gltf + chunks)

    def finished_task(self, url="https://assets.example/reference.glb"):
        return self.task_response({"id": "mesh-task", "status": "SUCCEEDED",
                                   "output": {"model_urls": {"glb": url}}})

    def test_meshy_generates_and_records_glb(self):
        glb = self.glb_bytes(b'{"meshes":[{}],"buffers":[{"byteLength":4}]}',
                             struct.pack("<II4s", 4, 0x004E4942, b"mesh"))
        url = "https://assets.example/reference.glb?signature=mock"
        result, stderr, http, wait = self.run_meshy([
            self.task_response({"id": "mesh-task", "status": "PENDING"}, "2"),
            self.task_response({"status": "IN_PROGRESS"}),
            self.task_response({"status": "SUCCEEDED", "output": {"model_urls": {"glb": url}}}),
            self.download_response(glb, len(glb)),
        ])
        self.assertEqual(result, 0, stderr)
        create, first_poll, second_poll, download = [call.args[0] for call in http.call_args_list]
        self.assertEqual(create.get_method(), "POST")
        self.assertEqual(create.full_url, "https://api.meshy.ai/openapi/v2/image-to-3d")
        self.assertEqual(json.loads(create.data), {
            "image_url": "data:image/png;base64," + base64.b64encode(self.image.read_bytes()).decode(),
            "ai_model": "latest", "should_texture": False, "target_formats": ["glb"],
        })
        for poll in (first_poll, second_poll):
            self.assertEqual(poll.get_method(), "GET")
            self.assertEqual(poll.full_url, "https://api.meshy.ai/openapi/v2/tasks/mesh-task")
        for request in (create, first_poll, second_poll):
            self.assertEqual(request.get_header("Authorization"), "Bearer mock-key")
            self.assertTrue(request.get_header("User-agent").startswith("img2threejs/"))
        self.assertEqual([call.args[0] for call in wait.call_args_list], [2, 5])
        self.assertEqual(download.full_url, url)
        self.assertIsNone(download.get_header("Authorization"))
        self.assertEqual(self.glb_artifact().read_bytes(), glb)
        report = json.loads(self.glb_artifact().with_suffix(".report.json").read_text())
        self.assertEqual(report["meshes"], 1)
        state = json.loads((self.workspace / ".img2" / "state.json").read_text())
        generation = state["plugins"]["img2glb"]["lastGenerate"]
        self.assertEqual(generation["provider"], "meshy")
        self.assertEqual(generation["taskId"], "mesh-task")
        self.assertFalse(self.glb_artifact().with_suffix(".meshy-task.json").exists())

    def test_meshy_failed_task_does_not_download(self):
        result, stderr, http, _ = self.run_meshy([
            self.task_response({"id": "mesh-task", "status": "PENDING"}, "0"),
            self.task_response({"status": "FAILED", "task_error": {"code": "generation_failed"}}),
        ], extra=("--meshy-model", "meshy-7.5"))
        self.assertEqual(result, 1)
        self.assertIn("mesh-task ended with status FAILED: generation_failed", stderr)
        self.assertEqual(http.call_count, 2)
        self.assertEqual(json.loads(http.call_args_list[0].args[0].data)["ai_model"], "meshy-7.5")
        self.assertFalse(self.glb_artifact().exists())

    def test_meshy_requires_key_before_network(self):
        result, stderr, http, _ = self.run_meshy(key="")
        self.assertEqual(result, 1)
        self.assertIn("set MESHY_API_KEY", stderr)
        http.assert_not_called()

    def test_meshy_requires_per_run_upload_consent_even_with_key(self):
        result, stderr, http, _ = self.run_meshy(consent=False)
        self.assertEqual(result, 1)
        self.assertIn("--accept-meshy-upload", stderr)
        http.assert_not_called()
        self.assertFalse(self.glb_artifact().parent.exists())

    def test_meshy_probe_needs_no_key_or_network(self):
        result, stderr, http, _ = self.run_meshy(key="", consent=False, extra=("--probe",))
        self.assertEqual(result, 0, stderr)
        http.assert_not_called()
        self.assertFalse(self.glb_artifact().exists())

    def test_meshy_malformed_key_is_never_logged(self):
        key = "dummy-malformed-key\r\nInjected"
        result, stderr, http, _ = self.run_meshy(key=key)
        self.assertEqual(result, 1)
        self.assertEqual(stderr, "img2glb: MESHY_API_KEY has an invalid format\n")
        self.assertNotIn("dummy-malformed-key", stderr + self.meshy_stdout)
        self.assertFalse(self.glb_artifact().with_suffix(".report.json").exists())
        http.assert_not_called()

    def test_meshy_does_not_retry_submit_or_log_transport_detail(self):
        result, stderr, http, _ = self.run_meshy([RemoteDisconnected("mock-key from transport")])
        self.assertEqual(result, 1)
        self.assertNotIn("mock-key", stderr + self.meshy_stdout)
        http.assert_called_once()
        self.assertEqual(http.call_args.args[0].get_method(), "POST")
        result, stderr, http, _ = self.run_meshy()
        self.assertEqual(result, 1)
        self.assertIn("already recorded", stderr)
        http.assert_not_called()

    def test_meshy_invalid_download_leaves_previous_artifact_report_and_state(self):
        glb = self.glb_artifact()
        report = glb.with_suffix(".report.json")
        original = self.glb_bytes(b'{"asset":{"version":"2.0"}}')
        glb.parent.mkdir(parents=True)
        glb.write_bytes(original)
        report.write_bytes(b'{"previous":true}\n')
        self.write_generate_state()
        state = self.workspace / ".img2" / "state.json"
        state_before = state.read_bytes()

        with_binary = self.glb_bytes(b'{"buffers":[{"byteLength":4}]}',
                                     struct.pack("<II4s", 4, 0x004E4942, b"mesh"))
        malformed_chunk = self.glb_bytes(b"{}", struct.pack("<II", 4, 0x004E4942))
        for body, length, diagnostic in (
            (original, len(original) + 4, "Content-Length"),
            (with_binary[:-12], None, "complete GLB v2"),
            (malformed_chunk, None, "invalid chunk length"),
            (self.glb_bytes(b"{not-json"), None, "invalid JSON"),
            (self.glb_bytes(b'{"buffers":[{"byteLength":4}]}'), None, "missing its declared binary data"),
        ):
            with self.subTest(diagnostic=diagnostic):
                first = not glb.with_suffix(".meshy-task.json").exists()
                result, stderr, _, _ = self.run_meshy([
                    self.finished_task(), self.download_response(body, length),
                ], consent=first, extra=() if first else ("--resume-meshy",))
                self.assertEqual(result, 1)
                self.assertIn(diagnostic, stderr)
                self.assertEqual(glb.read_bytes(), original)
                self.assertEqual(report.read_bytes(), b'{"previous":true}\n')
                self.assertEqual(state.read_bytes(), state_before)

    def test_meshy_timed_out_job_is_resumed_without_another_create(self):
        result, stderr, before, _ = self.run_meshy([
            self.task_response({"id": "mesh-task", "status": "PENDING"}, "2"),
            self.task_response({"status": "IN_PROGRESS"}),
        ], extra=("--meshy-model", "meshy-7.5"), clock=[0, 601, 3596])
        self.assertEqual(result, 1)
        self.assertIn("timed out", stderr)
        saved = json.loads(self.glb_artifact().with_suffix(".meshy-task.json").read_text())
        self.assertEqual(saved["taskId"], "mesh-task")

        result, stderr, after, wait = self.run_meshy([
            HTTPError("https://api.meshy.ai", 429, "limited", {"Retry-After": "9"}, None),
            HTTPError("https://api.meshy.ai", 502, "gateway", {}, None),
            RemoteDisconnected(),
            self.finished_task(), self.download_response(self.glb_bytes(b"{}")),
        ], consent=False, extra=("--resume-meshy",))
        self.assertEqual(result, 0, stderr)
        self.assertEqual([call.args[0] for call in wait.call_args_list], [9, 4, 8])
        requests = [call.args[0] for call in before.call_args_list + after.call_args_list]
        self.assertEqual([r.get_method() for r in requests], ["POST", *["GET"] * 6])
        self.assertTrue(all(r.full_url.endswith("/tasks/mesh-task") for r in requests[1:-1]))
        state = json.loads((self.workspace / ".img2" / "state.json").read_text())
        self.assertEqual(state["plugins"]["img2glb"]["lastGenerate"]["model"], "meshy-7.5")

    def test_meshy_resume_without_record_does_not_create(self):
        result, stderr, http, _ = self.run_meshy(consent=False, extra=("--resume-meshy",))
        self.assertEqual(result, 1)
        self.assertIn("no saved Meshy task", stderr)
        http.assert_not_called()


class GateTests(PluginCase):
    def test_gate_passes_on_valid_glb(self):
        write_minimal_glb(self.glb_artifact())
        proc = self.run_py(GATE, "--workspace", self.workspace, "--input", "photo.png")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        doc = json.loads(proc.stdout)
        self.assertEqual(doc["kind"], "img2.gate-verdict")
        self.assertEqual(doc["version"], 1)
        self.assertEqual(doc["gate"], "glb-artifact")
        self.assertEqual(doc["plugin"], "img2glb")
        self.assertEqual(doc["status"], "pass")
        self.assertEqual(doc["reasons"], [])
        self.assertEqual(doc["evidence"]["bytes"], 20)
        self.assertEqual(doc["evidence"]["declaredLength"], 20)

    def test_gate_fails_when_artifact_missing(self):
        proc = self.run_py(GATE, "--workspace", self.workspace, "--input", "photo.png")
        self.assertEqual(proc.returncode, 1)
        doc = json.loads(proc.stdout)
        self.assertEqual(doc["status"], "fail")
        self.assertTrue(doc["reasons"])

    def test_gate_fails_on_bad_magic(self):
        target = self.glb_artifact()
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"NOPE" + struct.pack("<II", 2, 20) + b"\x00" * 8)
        proc = self.run_py(GATE, "--workspace", self.workspace, "--input", "photo.png")
        self.assertEqual(proc.returncode, 1)
        self.assertEqual(json.loads(proc.stdout)["status"], "fail")

    def test_gate_fails_on_declared_length_not_over_header(self):
        write_minimal_glb(self.glb_artifact(), declared_length=12)
        proc = self.run_py(GATE, "--workspace", self.workspace, "--input", "photo.png")
        self.assertEqual(proc.returncode, 1)
        self.assertEqual(json.loads(proc.stdout)["status"], "fail")

    def test_gate_resolves_input_from_state(self):
        write_minimal_glb(self.glb_artifact())
        self.write_generate_state()
        proc = self.run_py(GATE, "--workspace", self.workspace)
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertEqual(json.loads(proc.stdout)["status"], "pass")


class GateRunnerTests(PluginCase):
    def run_gate_runner(self):
        return self.run_py("-m", "img2_core.gate_runner",
                           "--plugin-dir", PLUGIN_DIR, "--workspace", self.workspace)

    def test_runner_aggregates_pass(self):
        write_minimal_glb(self.glb_artifact())
        self.write_generate_state()
        proc = self.run_gate_runner()
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        doc = json.loads(proc.stdout)
        self.assertEqual(doc["kind"], "img2.gate-run")
        self.assertFalse(doc["stopped"])
        (result,) = doc["results"]
        self.assertEqual(result["gate"], "glb-artifact")
        self.assertEqual(result["status"], "pass")
        self.assertEqual(result["envelope"]["kind"], "img2.gate-verdict")
        self.assertEqual(result["envelope"]["plugin"], "img2glb")

    def test_runner_stops_on_blocking_fail(self):
        proc = self.run_gate_runner()
        self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
        doc = json.loads(proc.stdout)
        self.assertTrue(doc["stopped"])
        (result,) = doc["results"]
        self.assertEqual(result["status"], "fail")
        self.assertTrue(result["reasons"])


if __name__ == "__main__":
    unittest.main()
