#!/usr/bin/env python3
import os, sys
root = os.environ.get("IMG2_HOME")
if root: sys.path.insert(0, os.path.join(root, "harness"))
else:
    try: import _img2_local; sys.path.insert(0, _img2_local.CORE)
    except ImportError: sys.exit("img2: core not linked - run `img2 sync`")
from img2_core import require_core_api
require_core_api(1)

import argparse
import base64
import hashlib
import json
import re
import shutil
import struct
import tempfile
import time
from datetime import datetime, timezone
from http.client import HTTPException
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import quote, urlsplit
from urllib.request import Request, urlopen

from img2_core import paths, state

PLUGIN = "img2glb"
PROBE_KIND = "img2.probe"
PROBE_VERSION = 1
DEFAULT_SPACE = "trellis-community/TRELLIS"
MESHY_API = "https://api.meshy.ai/openapi/v2"
MESHY_POLL_TIMEOUT = 60 * 60
MESHY_IMAGE_TYPES = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png",
                     ".webp": "image/webp"}


class MeshyError(Exception):
    pass


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        prog="img2glb",
        description="Turn an image into a GLB 3D mesh via hosted TRELLIS or Meshy.",
    )
    p.add_argument("--image", required=True, type=Path)
    p.add_argument("--workspace", default=None)
    p.add_argument("--probe", action="store_true",
                   help="validate the input and print the emission plan; no network, stdlib only")
    p.add_argument("--provider", choices=("trellis", "meshy"), default="trellis",
                   help="generation provider (default: trellis)")
    p.add_argument("--meshy-model", default="latest",
                   help="Meshy geometry model (default: latest; only with --provider meshy)")
    meshy = p.add_mutually_exclusive_group()
    meshy.add_argument("--accept-meshy-upload", action="store_true",
                       help="allow uploading this image to Meshy for one paid generation")
    meshy.add_argument("--resume-meshy", action="store_true",
                       help="retrieve the saved Meshy task for this image without uploading or paying again")
    p.add_argument("--space", default=DEFAULT_SPACE)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--mesh-simplify", type=float, default=0.95,
                   help="TRELLIS simplify ratio, demo range 0.9-0.98; in the reference demo this is "
                        "the fraction of triangles REMOVED, so verify against the reported count")
    p.add_argument("--texture-size", type=int, default=512,
                   help="kept small on purpose: geometry is what is being scored")
    p.add_argument("--hf-token", default=None)
    args = p.parse_args(argv)
    if args.provider != "meshy" and (args.accept_meshy_upload or args.resume_meshy):
        p.error("--accept-meshy-upload and --resume-meshy require --provider meshy")
    return args


def artifacts_dir(workspace):
    return Path(workspace) / ".img2" / "artifacts" / PLUGIN


def artifact_plan(image):
    stem = Path(image).stem
    return stem, [
        ".img2/artifacts/%s/%s.glb" % (PLUGIN, stem),
        ".img2/artifacts/%s/%s.report.json" % (PLUGIN, stem),
    ]


def input_problems(image):
    path = Path(image)
    if not path.is_file():
        return ["input image not found: %s" % path]
    try:
        with open(path, "rb") as fh:
            first = fh.read(1)
    except OSError as err:
        return ["input image not readable: %s" % err]
    if not first:
        return ["input image is empty: %s" % path]
    return []


def now_utc():
    return datetime.now(timezone.utc).isoformat()


def record(workspace, key, payload):
    def apply(entry):
        entry[key] = payload

    state.update_plugin_state(workspace, PLUGIN, apply)


def probe(args, workspace):
    problems = input_problems(args.image)
    if problems:
        for problem in problems:
            print("img2glb: %s" % problem, file=sys.stderr)
        return 2
    stem, would_emit = artifact_plan(args.image)
    resolved = str(Path(args.image).resolve())
    record(workspace, "lastProbe", {
        "input": resolved,
        "stem": stem,
        "wouldEmit": would_emit,
        "at": now_utc(),
    })
    print(json.dumps({
        "kind": PROBE_KIND,
        "version": PROBE_VERSION,
        "plugin": PLUGIN,
        "input": resolved,
        "wouldEmit": would_emit,
    }, indent=2))
    return 0


def generate(args, glb_path):
    try:
        from gradio_client import Client, handle_file
        from huggingface_hub import get_token
    except ImportError as err:
        sys.exit(
            "img2glb: the live TRELLIS call needs the third-party packages gradio_client and "
            "huggingface_hub (%s); install them for this interpreter, or run --probe, which "
            "validates without them" % err
        )

    # gradio_client names the argument `token`, not `hf_token`, and rejects the other spelling;
    # falling back to the stored `hf auth login` token keeps ZeroGPU quota from silently running
    # anonymous.
    token = args.hf_token or get_token()
    client = Client(args.space, token=token, verbose=False)
    print("auth       : %s" % ("token" if token else "anonymous"), file=sys.stderr)
    print("space      : %s" % args.space, file=sys.stderr)

    # TRELLIS creates its per-session scratch directory in a `demo.load` handler, which fires for
    # browsers but not API clients; skipping /start_session makes every later step fail with a bare
    # server-side FileNotFoundError. The session hash is per-Client, so it must run on this instance.
    client.predict(api_name="/start_session")
    result = client.predict(
        image=handle_file(str(args.image)),
        multiimages=[],
        seed=args.seed,
        ss_guidance_strength=7.5,
        ss_sampling_steps=12,
        slat_guidance_strength=3.0,
        slat_sampling_steps=12,
        multiimage_algo="stochastic",
        mesh_simplify=args.mesh_simplify,
        texture_size=args.texture_size,
        api_name="/generate_and_extract_glb",
    )
    glb_source = None
    for item in result:
        candidate = item.get("video") if isinstance(item, dict) else item
        if isinstance(candidate, str) and candidate.lower().endswith(".glb"):
            glb_source = candidate
    if glb_source is None:
        sys.exit("img2glb: no .glb in TRELLIS response: %r" % (result,))
    glb_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(glb_source, glb_path)


def meshy_request(path, key, user_agent, payload=None):
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    request = Request(MESHY_API + path, data=data, headers={"User-Agent": user_agent})
    request.add_unredirected_header("Authorization", "Bearer " + key)
    if data is not None:
        request.add_header("Content-Type", "application/json")
    with urlopen(request, timeout=30) as response:
        retry_after = response.headers.get("Retry-After", "")
        task = json.load(response)
        if not isinstance(task, dict):
            raise MeshyError("Meshy did not return a task object")
        return task, retry_seconds(retry_after, 5)


def retry_seconds(value, default):
    return int(value) if value.isascii() and value.isdecimal() else default


def poll_meshy(task_id, key, user_agent, delay):
    deadline = time.monotonic() + MESHY_POLL_TIMEOUT
    path = "/tasks/" + quote(task_id, safe="")
    backoff = 2
    while time.monotonic() + delay < deadline:
        if delay:
            time.sleep(delay)
        retry_after = 0
        try:
            task, delay = meshy_request(path, key, user_agent)
        except HTTPError as err:
            if err.code != 429 and not 500 <= err.code < 600:
                raise
            if err.headers:
                retry_after = retry_seconds(err.headers.get("Retry-After", ""), 0)
        except (OSError, HTTPException):
            pass
        else:
            if task.get("status") not in ("PENDING", "IN_PROGRESS"):
                return task
            backoff = 2
            continue
        delay = max(backoff, retry_after)
        backoff = min(2 * backoff, 30)
    raise MeshyError("Meshy task %s timed out while polling; use --resume-meshy" % task_id)


def save_meshy_task(path, task):
    with tempfile.TemporaryDirectory(dir=path.parent) as staging:
        saved = Path(staging) / path.name
        saved.write_text(json.dumps(task) + "\n", encoding="utf-8")
        saved.replace(path)


def generate_meshy(args, glb_path, task_path):
    key = os.environ.get("MESHY_API_KEY")
    if not key:
        raise MeshyError("set MESHY_API_KEY to use the Meshy provider")
    if not re.fullmatch(r"[A-Za-z0-9._~+/-]+=*", key):
        raise MeshyError("MESHY_API_KEY has an invalid format")
    mime = MESHY_IMAGE_TYPES.get(args.image.suffix.lower())
    if mime is None:
        raise MeshyError("Meshy needs a JPG, PNG, or WebP image of at most 20 MB")
    with args.image.open("rb") as source:
        image = source.read(20_000_001)
    if not image or len(image) > 20_000_000:
        raise MeshyError("Meshy needs a JPG, PNG, or WebP image of at most 20 MB")
    image_hash = hashlib.sha256(image).hexdigest()
    manifest = Path(__file__).resolve().parents[1] / "plugin.json"
    version = json.loads(manifest.read_text(encoding="utf-8"))["version"]
    user_agent = "img2threejs/%s" % version
    if args.resume_meshy:
        if not task_path.is_file():
            raise MeshyError("no saved Meshy task for this image")
        saved = json.loads(task_path.read_text(encoding="utf-8"))
        if not isinstance(saved, dict) or saved.get("imageSha256") != image_hash:
            raise MeshyError("saved Meshy task does not match this image")
        if not isinstance(saved.get("model"), str):
            raise MeshyError("saved Meshy task has no model")
        task_id = saved.get("taskId")
        if not valid_task_id(task_id, key):
            raise MeshyError("no Meshy task ID was recorded; check your Meshy tasks before submitting again")
        task = poll_meshy(task_id, key, user_agent, 0)
    else:
        saved = {"imageSha256": image_hash, "model": args.meshy_model}
        task_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            with task_path.open("x", encoding="utf-8") as pending:
                json.dump(saved, pending)
        except FileExistsError:
            raise MeshyError("a Meshy submission is already recorded; use --resume-meshy") from None
        try:
            task, delay = meshy_request("/image-to-3d", key, user_agent, {
                "image_url": "data:%s;base64,%s" % (mime, base64.b64encode(image).decode("ascii")),
                "ai_model": args.meshy_model,
                "should_texture": False,
                "target_formats": ["glb"],
            })
        except HTTPError as err:
            if 400 <= err.code < 500 and err.code != 408:
                task_path.unlink()
            raise
        task_id = task.get("id")
        if not valid_task_id(task_id, key):
            raise MeshyError("Meshy did not return a task ID; check your Meshy tasks before submitting again")
        saved["taskId"] = task_id
        save_meshy_task(task_path, saved)
        print("Meshy task : %s" % task_id, file=sys.stderr)
        if task.get("status") in ("PENDING", "IN_PROGRESS"):
            task = poll_meshy(task_id, key, user_agent, delay)

    status = task.get("status")
    if status in ("FAILED", "CANCELED"):
        task_path.unlink()
        task_error = task.get("task_error")
        code = task_error.get("code") if isinstance(task_error, dict) else None
        error = code if isinstance(code, str) and re.fullmatch(r"[a-z0-9_]+", code) and key not in code else ""
        raise MeshyError("Meshy task %s ended with status %s%s" %
                         (task_id, status, ": " + error if error else ""))
    if status != "SUCCEEDED":
        raise MeshyError("Meshy returned an unknown task status")
    output = task.get("output")
    urls = output.get("model_urls") if isinstance(output, dict) else None
    url = urls.get("glb") if isinstance(urls, dict) else None
    if not isinstance(url, str) or urlsplit(url).scheme != "https":
        raise MeshyError("Meshy task %s did not return an HTTPS GLB URL" % task_id)

    with tempfile.TemporaryDirectory(dir=glb_path.parent) as staging:
        download = Path(staging) / glb_path.name
        request = Request(url, headers={"User-Agent": user_agent})
        with urlopen(request, timeout=60) as response, download.open("wb") as target:
            expected = response.headers.get("Content-Length")
            shutil.copyfileobj(response, target)
        if expected is not None and download.stat().st_size != retry_seconds(expected.strip(), -1):
            raise MeshyError("Meshy GLB download does not match Content-Length")
        info = inspect_meshy_glb(download)
        download.replace(glb_path)
    return info, {"provider": "meshy", "model": saved["model"], "taskId": task_id}


def valid_task_id(task_id, key):
    return isinstance(task_id, str) and re.fullmatch(r"[A-Za-z0-9_-]+", task_id) and key not in task_id


def inspect_meshy_glb(path):
    size = path.stat().st_size
    with path.open("rb") as stream:
        if not 20 <= size <= 0xFFFFFFFF or stream.read(12) != struct.pack("<4sII", b"glTF", 2, size):
            raise MeshyError("Meshy download is not a complete GLB v2")
        gltf = None
        binary_size = None
        chunk = 0
        while stream.tell() < size:
            header = stream.read(8)
            if len(header) != 8:
                raise MeshyError("Meshy GLB has a truncated chunk header")
            length, kind = struct.unpack("<II", header)
            if length % 4 or stream.tell() + length > size:
                raise MeshyError("Meshy GLB has an invalid chunk length")
            if gltf is None:
                if kind != 0x4E4F534A:
                    raise MeshyError("Meshy GLB does not start with a JSON chunk")
                try:
                    gltf = json.loads(stream.read(length).decode("utf-8"))
                except (ValueError, RecursionError):
                    raise MeshyError("Meshy GLB contains invalid JSON") from None
                if not isinstance(gltf, dict):
                    raise MeshyError("Meshy GLB JSON is not an object")
            else:
                if kind == 0x4E4F534A or (kind == 0x004E4942 and chunk != 1):
                    raise MeshyError("Meshy GLB chunks are out of order")
                if kind == 0x004E4942:
                    binary_size = length
                stream.seek(length, os.SEEK_CUR)
            chunk += 1
    buffers = gltf.get("buffers", [])
    if isinstance(buffers, list) and buffers and isinstance(buffers[0], dict) and "uri" not in buffers[0]:
        declared = buffers[0].get("byteLength")
        if (type(declared) is not int or declared < 0 or binary_size is None
                or not 0 <= binary_size - declared <= 3):
            raise MeshyError("Meshy GLB is missing its declared binary data")
    try:
        return gltf_info(gltf)
    except (AttributeError, TypeError):
        raise MeshyError("Meshy GLB JSON contains invalid inspection fields") from None


def inspect_glb(glb_path):
    data = Path(glb_path).read_bytes()
    if len(data) < 20:
        sys.exit("img2glb: %s is shorter than a GLB header plus one chunk header" % glb_path)
    magic, _version, _length = struct.unpack_from("<III", data, 0)
    if magic != 0x46546C67:
        sys.exit("img2glb: %s is not a GLB (bad magic)" % glb_path)
    chunk_length, chunk_type = struct.unpack_from("<II", data, 12)
    if chunk_type != 0x4E4F534A:
        sys.exit("img2glb: first GLB chunk in %s is not JSON" % glb_path)
    gltf = json.loads(data[20:20 + chunk_length])
    return gltf_info(gltf)


def gltf_info(gltf):
    required = gltf.get("extensionsRequired", [])
    return {
        "extensionsRequired": required,
        "compressed": any("draco" in e.lower() or "meshopt" in e.lower() for e in required),
        "meshes": len(gltf.get("meshes", [])),
        "materials": len(gltf.get("materials", [])),
    }


def run_live(args, workspace):
    if args.provider == "meshy" and not (args.accept_meshy_upload or args.resume_meshy):
        print("img2glb: use --accept-meshy-upload to send this image to Meshy "
              "for one paid generation, or --resume-meshy to retrieve an existing task",
              file=sys.stderr)
        return 1
    problems = input_problems(args.image)
    if problems:
        for problem in problems:
            print("img2glb: %s" % problem, file=sys.stderr)
        return 2
    stem, emitted = artifact_plan(args.image)
    out_dir = artifacts_dir(workspace)
    glb_path = out_dir / (stem + ".glb")
    if args.provider == "meshy":
        task_path = out_dir / (stem + ".meshy-task.json")
        try:
            info, generation = generate_meshy(args, glb_path, task_path)
        except HTTPError as err:
            print("img2glb: Meshy request failed (HTTP %s)" % err.code, file=sys.stderr)
            return 1
        except MeshyError as err:
            print("img2glb: %s" % err, file=sys.stderr)
            return 1
        except (HTTPException, OSError, ValueError, RecursionError):
            print("img2glb: could not complete the Meshy request or read its response", file=sys.stderr)
            return 1
    else:
        generate(args, glb_path)
        generation = {"space": args.space, "seed": args.seed}
        info = inspect_glb(glb_path)
    resolved = str(Path(args.image).resolve())
    report = {
        "plugin": PLUGIN,
        "input": resolved,
        "glb": str(glb_path),
        **info,
    }
    (out_dir / (stem + ".report.json")).write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    record(workspace, "lastGenerate", {
        "input": resolved,
        "stem": stem,
        "artifacts": emitted,
        **generation,
        "at": now_utc(),
    })
    if args.provider == "meshy":
        task_path.unlink(missing_ok=True)
    print(json.dumps(report, indent=2))
    if info["compressed"]:
        print("WARNING: GLB declares compression in extensionsRequired; Three.js needs DRACOLoader "
              "and pure-Python consumers cannot read it.", file=sys.stderr)
    print("NOTE: this mesh is a generative PROXY, not ground truth. Score it against the original "
          "reference image before trusting it as a scoring reference.", file=sys.stderr)
    return 0


def main(argv=None):
    args = parse_args(argv)
    try:
        workspace = paths.resolve_workspace(args.workspace)
    except ValueError as err:
        print("img2glb: %s" % err, file=sys.stderr)
        return 2
    if args.probe:
        return probe(args, workspace)
    return run_live(args, workspace)


if __name__ == "__main__":
    sys.exit(main())
