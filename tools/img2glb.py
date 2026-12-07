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
import json
import shutil
import struct
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlsplit
from urllib.request import Request, urlopen

from img2_core import paths, state

PLUGIN = "img2glb"
PROBE_KIND = "img2.probe"
PROBE_VERSION = 1
DEFAULT_SPACE = "trellis-community/TRELLIS"
MESHY_API = "https://api.meshy.ai/openapi/v2"
MESHY_IMAGE_TYPES = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png",
                     ".webp": "image/webp"}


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
    p.add_argument("--space", default=DEFAULT_SPACE)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--mesh-simplify", type=float, default=0.95,
                   help="TRELLIS simplify ratio, demo range 0.9-0.98; in the reference demo this is "
                        "the fraction of triangles REMOVED, so verify against the reported count")
    p.add_argument("--texture-size", type=int, default=512,
                   help="kept small on purpose: geometry is what is being scored")
    p.add_argument("--hf-token", default=None)
    return p.parse_args(argv)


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
        delay = int(retry_after) if retry_after.isdecimal() else 5
        return json.load(response), delay


def generate_meshy(args, glb_path):
    key = os.environ.get("MESHY_API_KEY")
    if not key:
        raise ValueError("set MESHY_API_KEY to use the Meshy provider")
    mime = MESHY_IMAGE_TYPES.get(args.image.suffix.lower())
    if mime is None or args.image.stat().st_size > 20_000_000:
        raise ValueError("Meshy needs a JPG, PNG, or WebP image of at most 20 MB")
    image = base64.b64encode(args.image.read_bytes()).decode("ascii")
    manifest = Path(__file__).resolve().parents[1] / "plugin.json"
    version = json.loads(manifest.read_text(encoding="utf-8"))["version"]
    user_agent = "img2threejs/%s" % version
    task, delay = meshy_request("/image-to-3d", key, user_agent, {
        "image_url": "data:%s;base64,%s" % (mime, image),
        "ai_model": args.meshy_model,
        "should_texture": False,
        "target_formats": ["glb"],
    })
    task_id = task.get("id")
    if not isinstance(task_id, str) or not task_id:
        raise ValueError("Meshy did not return a task ID")
    print("Meshy task : %s" % task_id, file=sys.stderr)
    deadline = time.monotonic() + 600
    while task.get("status") in ("PENDING", "IN_PROGRESS"):
        if time.monotonic() + delay >= deadline:
            raise ValueError("Meshy task %s timed out while polling" % task_id)
        time.sleep(delay)
        task, delay = meshy_request("/tasks/" + quote(task_id, safe=""), key, user_agent)

    status = task.get("status")
    if status != "SUCCEEDED":
        error = (task.get("task_error") or {}).get("code")
        raise ValueError("Meshy task %s ended with status %s%s" %
                         (task_id, status, ": " + error if error else ""))
    url = ((task.get("output") or {}).get("model_urls") or {}).get("glb")
    if not isinstance(url, str) or urlsplit(url).scheme != "https":
        raise ValueError("Meshy task %s did not return an HTTPS GLB URL" % task_id)

    glb_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=glb_path.parent) as staging:
        download = Path(staging) / glb_path.name
        request = Request(url, headers={"User-Agent": user_agent})
        with urlopen(request, timeout=60) as response, download.open("wb") as target:
            shutil.copyfileobj(response, target)
        download.replace(glb_path)
    return task_id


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
    required = gltf.get("extensionsRequired", [])
    return {
        "extensionsRequired": required,
        "compressed": any("draco" in e.lower() or "meshopt" in e.lower() for e in required),
        "meshes": len(gltf.get("meshes", [])),
        "materials": len(gltf.get("materials", [])),
    }


def run_live(args, workspace):
    problems = input_problems(args.image)
    if problems:
        for problem in problems:
            print("img2glb: %s" % problem, file=sys.stderr)
        return 2
    stem, emitted = artifact_plan(args.image)
    out_dir = artifacts_dir(workspace)
    glb_path = out_dir / (stem + ".glb")
    if args.provider == "meshy":
        try:
            task_id = generate_meshy(args, glb_path)
        except HTTPError as err:
            print("img2glb: Meshy request failed (HTTP %s)" % err.code, file=sys.stderr)
            return 1
        except (URLError, TimeoutError):
            print("img2glb: could not connect to Meshy or download the GLB", file=sys.stderr)
            return 1
        except ValueError as err:
            print("img2glb: %s" % err, file=sys.stderr)
            return 1
        generation = {"provider": "meshy", "model": args.meshy_model, "taskId": task_id}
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
