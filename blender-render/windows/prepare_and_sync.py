"""Windows Surface Studio prep & Google Drive sync utility for Blender Cycles -> Colab.

Pure Python 3 standard library (no pip dependencies required).

What it does:
1. Locates local Blender (Windows default install dirs or PATH) and Google Drive for Desktop.
2. Packs external textures/assets into a compressed *copy* of your .blend file without
   modifying your original working file (or validates an already-packed file with --skip-pack).
3. Verifies Blender version parity (4.2 LTS through 5.x) and checks for missing external files
   or unembedded physics/VDB caches.
4. Writes ``render_job.json`` and syncs the packed scene + Colab helper scripts into
   ``G:\\My Drive\\BlenderRender\\`` so Google Drive for Desktop uploads them automatically.
5. Prints a ready-to-paste MCP prompt for Gemini CLI / Antigravity to run the render via colab-mcp.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

SCRIPT_DIR = Path(__file__).resolve().parent
COLAB_SCRIPTS_DIR = SCRIPT_DIR.parent / "colab"

# Allow importing blend_version from sibling colab/ directory for header verification
if str(COLAB_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(COLAB_SCRIPTS_DIR))

from blend_version import detect_blend_version  # noqa: E402

COLAB_SYNC_FILES: tuple[str, ...] = (
    "blend_version.py",
    "blender_installer.py",
    "cycles_gpu_config.py",
    "render_runner.py",
    "blender_cycles_colab.ipynb",
)

# Inline Blender script run headlessly on Windows to pack a copy & collect metadata safely.
_BLENDER_PACK_SCRIPT = r'''
import json
import os
import sys
import bpy

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
out_blend = argv[0]

missing_before = []
for img in bpy.data.images:
    if img.source in {"FILE", "SEQUENCE", "MOVIE"} and img.packed_file is None and img.filepath:
        resolved = bpy.path.abspath(img.filepath)
        if not os.path.exists(resolved):
            missing_before.append(f"Image '{img.name}': {img.filepath}")

pack_warnings = []
try:
    bpy.ops.file.pack_all()
except Exception as exc:
    pack_warnings.append(f"pack_all warning: {exc}")

missing_after = []
for img in bpy.data.images:
    if img.source in {"FILE", "SEQUENCE", "MOVIE"} and img.packed_file is None and img.filepath:
        missing_after.append(f"Unpacked image '{img.name}': {img.filepath}")

external_caches = []
for obj in bpy.data.objects:
    if getattr(obj, "type", None) == "VOLUME" and getattr(obj.data, "filepath", ""):
        external_caches.append(f"Volume VDB '{obj.name}': {obj.data.filepath}")
    for mod in getattr(obj, "modifiers", []):
        if mod.type == "FLUID" and getattr(mod, "domain_settings", None):
            cache_dir = getattr(mod.domain_settings, "cache_directory", "")
            if cache_dir:
                external_caches.append(f"Fluid cache '{obj.name}': {cache_dir}")
        elif mod.type == "MESH_SEQUENCE_CACHE" and getattr(mod, "cache_file", None):
            external_caches.append(f"Alembic/USD cache '{obj.name}': {mod.cache_file.filepath}")

bpy.ops.wm.save_as_mainfile(filepath=out_blend, copy=True, compress=True)

scene = bpy.context.scene
render = scene.render
report = {
    "blender_version": ".".join(str(v) for v in bpy.app.version),
    "scene_name": scene.name,
    "engine": render.engine,
    "camera": scene.camera.name if scene.camera else None,
    "frame_start": int(scene.frame_start),
    "frame_end": int(scene.frame_end),
    "frame_step": int(scene.frame_step),
    "fps": int(render.fps),
    "resolution_x": int(render.resolution_x),
    "resolution_y": int(render.resolution_y),
    "resolution_percentage": int(render.resolution_percentage),
    "samples": int(scene.cycles.samples) if hasattr(scene, "cycles") else 128,
    "file_format": render.image_settings.file_format,
    "total_images": len(bpy.data.images),
    "packed_images": sum(1 for img in bpy.data.images if img.packed_file is not None),
    "missing_before_pack": missing_before,
    "missing_after_pack": missing_after,
    "external_caches": external_caches,
    "pack_warnings": pack_warnings,
}
print("SURFACE_PACK_REPORT_JSON=" + json.dumps(report))
'''


def discover_blender_exe(preferred_major_minor: str | None = None) -> Path | None:
    """Auto-discover blender executable on Windows (or Linux/macOS for testing)."""
    in_path = shutil.which("blender")
    if in_path:
        return Path(in_path)

    candidates: list[tuple[tuple[int, int], Path]] = []
    search_roots = [
        Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "Blender Foundation",
        Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Blender Foundation",
    ]
    for root in search_roots:
        if not root.is_dir():
            continue
        for subdir in root.iterdir():
            exe = subdir / "blender.exe"
            if exe.is_file():
                m = re.search(r"(\d+)\.(\d+)", subdir.name)
                ver = (int(m.group(1)), int(m.group(2))) if m else (0, 0)
                candidates.append((ver, exe))

    if not candidates:
        return None

    if preferred_major_minor:
        parts = preferred_major_minor.split(".")
        if len(parts) == 2 and all(p.isdigit() for p in parts):
            target = (int(parts[0]), int(parts[1]))
            for ver, exe in candidates:
                if ver == target:
                    return exe

    candidates.sort(key=lambda item: item[0], reverse=True)
    return candidates[0][1]


def discover_drive_root(explicit_root: str | None = None) -> Path:
    """Locate Google Drive for Desktop BlenderRender folder on Windows."""
    if explicit_root:
        return Path(explicit_root)

    env_override = os.environ.get("BLENDER_COLAB_DRIVE_ROOT")
    if env_override:
        return Path(env_override)

    # Probe common Google Drive for Desktop drive letters on Windows
    for letter in ("G", "H", "I", "D", "E", "F"):
        my_drive = Path(f"{letter}:\\My Drive")
        if my_drive.is_dir():
            return my_drive / "BlenderRender"

    # Fallback inside user's home directory if Drive is not mounted at a letter
    return Path.home() / "Google Drive" / "My Drive" / "BlenderRender"


def compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def sanitize_job_name(raw_name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", raw_name.strip()).strip("._-")
    return cleaned or "blender_job"


def sync_colab_scripts(drive_root: Path, *, dry_run: bool = False) -> list[Path]:
    """Mirror Colab helper scripts into <drive_root>/_scripts/ when changed."""
    target_dir = drive_root / "_scripts"
    synced: list[Path] = []
    if not COLAB_SCRIPTS_DIR.is_dir():
        return synced

    if not dry_run:
        target_dir.mkdir(parents=True, exist_ok=True)

    for filename in COLAB_SYNC_FILES:
        src = COLAB_SCRIPTS_DIR / filename
        if not src.is_file():
            continue
        dst = target_dir / filename
        needs_copy = True
        if dst.is_file() and dst.stat().st_size == src.stat().st_size:
            if compute_sha256(dst) == compute_sha256(src):
                needs_copy = False
        if needs_copy:
            if not dry_run:
                tmp = dst.with_name(f".{dst.name}.tmp")
                shutil.copy2(src, tmp)
                os.replace(tmp, dst)
            synced.append(dst)
    return synced


def pack_blend_with_local_blender(
    blender_exe: Path,
    source_blend: Path,
    packed_dest: Path,
) -> dict:
    """Run local Blender headlessly to pack resources into packed_dest (copy) & inspect metadata."""
    packed_dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", suffix="_pack.py", encoding="utf-8", delete=False
    ) as tf:
        tf.write(_BLENDER_PACK_SCRIPT)
        script_path = Path(tf.name)

    try:
        cmd = [
            str(blender_exe),
            "-b",
            str(source_blend),
            "--factory-startup",
            "--python-exit-code",
            "1",
            "--python",
            str(script_path),
            "--",
            str(packed_dest),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(
                f"Local Blender pack failed (rc={proc.returncode}):\n"
                f"{proc.stdout[-1500:]}\n{proc.stderr[-1500:]}"
            )
        prefix = "SURFACE_PACK_REPORT_JSON="
        for line in proc.stdout.splitlines():
            if line.startswith(prefix):
                return json.loads(line[len(prefix) :])
        raise RuntimeError(
            "Local Blender did not emit SURFACE_PACK_REPORT_JSON.\n"
            f"Output tail:\n{proc.stdout[-1500:]}"
        )
    finally:
        script_path.unlink(missing_ok=True)


def build_mcp_prompt(
    job_name: str,
    manifest: dict,
    *,
    mode: str = "ANIMATION",
    max_cu_budget: float = 15.0,
    auto_disconnect: bool = True,
) -> str:
    """Generate a concise, copy-pasteable prompt for Gemini CLI / Antigravity with colab-mcp."""
    ver = manifest.get("blender_version", "auto")
    f_start = manifest.get("frame_start", 1)
    f_end = manifest.get("frame_end", f_start)
    samples = manifest.get("samples", 128)
    frame_desc = (
        f"frame {f_start} only (single-frame hero shot)"
        if mode == "SINGLE_FRAME" or f_start == f_end
        else f"frames {f_start}..{f_end} (resumable animation, skip completed frames)"
    )
    disconnect_clause = (
        "When the batch finishes, flush Google Drive and call runtime.unassign() immediately so no idle GPU compute units are burned."
        if auto_disconnect
        else "Leave the runtime connected after finishing and remind me to disconnect manually."
    )
    return (
        f"Connect to Google Colab via colab-mcp and render my Blender job '{job_name}' "
        f"from /content/drive/MyDrive/BlenderRender/jobs/{job_name}/ using the helper modules in "
        f"/content/drive/MyDrive/BlenderRender/_scripts/.\n"
        f"1. Mount Google Drive and run check_gpu(require_gpu=True) (verify nvidia-smi shows a GPU, ideally L4 or T4).\n"
        f"2. Run ensure_blender(blend_path=...) to install/cache Linux Blender matching version {ver}.\n"
        f"3. Run a 1-frame low-sample sanity check (16 samples, 50% res) via run_sanity_check(...) and report the timing + estimated CU cost.\n"
        f"4. If the sanity check succeeds with no missing textures and stays under {max_cu_budget} CU, "
        f"run run_batch_render(...) for {frame_desc} at {samples} samples with skip_existing=True, "
        f"chunk_size=5, and max_cu_budget={max_cu_budget}.\n"
        f"5. {disconnect_clause}"
    )


def prepare_and_sync_job(
    source_blend: Path,
    *,
    drive_root: Path,
    job_name: str | None = None,
    blender_exe: Path | None = None,
    skip_pack: bool = False,
    mode: str = "ANIMATION",
    samples_override: int | None = None,
    frame_start_override: int | None = None,
    frame_end_override: int | None = None,
    max_cu_budget: float = 15.0,
    auto_disconnect: bool = True,
    dry_run: bool = False,
) -> dict:
    """Pack (or copy) a .blend file, write render_job.json, and sync to Google Drive."""
    src = source_blend.resolve()
    if not src.is_file():
        raise FileNotFoundError(f"Source .blend not found: {src}")

    # Read binary header before packing so we know version even if --skip-pack is used
    header_info = detect_blend_version(src)
    resolved_job_name = sanitize_job_name(job_name or src.stem)
    job_dir = drive_root / "jobs" / resolved_job_name
    packed_filename = f"{src.stem}_packed.blend" if not skip_pack else src.name
    dest_blend = job_dir / packed_filename

    pack_report: dict = {}
    if not dry_run:
        job_dir.mkdir(parents=True, exist_ok=True)
        (job_dir / "output").mkdir(parents=True, exist_ok=True)

        if skip_pack:
            tmp_blend = job_dir / f".{packed_filename}.tmp"
            shutil.copy2(src, tmp_blend)
            os.replace(tmp_blend, dest_blend)
        else:
            exe = blender_exe or discover_blender_exe(header_info.major_minor)
            if exe is None:
                raise RuntimeError(
                    "Could not find local blender.exe to pack external assets. "
                    "Pass --blender-exe <path> or pack manually in Blender (File -> External Data -> Pack Resources) "
                    "and re-run with --skip-pack."
                )
            print(f"[PACK] Packing resources via {exe} (source file remains untouched)...")
            tmp_blend = job_dir / f".{packed_filename}.tmp"
            pack_report = pack_blend_with_local_blender(exe, src, tmp_blend)
            os.replace(tmp_blend, dest_blend)

    blender_ver = pack_report.get("blender_version") or header_info.exact_version or header_info.major_minor
    manifest = {
        "schema_version": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "job_name": resolved_job_name,
        "source_filename": src.name,
        "blend_filename": packed_filename,
        "blender_version": blender_ver,
        "blend_header_major_minor": header_info.major_minor,
        "blend_header_format": header_info.header_format,
        "scene_name": pack_report.get("scene_name"),
        "camera": pack_report.get("camera"),
        "render_mode": mode,
        "frame_start": frame_start_override or pack_report.get("frame_start") or 1,
        "frame_end": frame_end_override or pack_report.get("frame_end") or (frame_start_override or 1),
        "frame_step": pack_report.get("frame_step") or 1,
        "fps": pack_report.get("fps") or 24,
        "resolution_x": pack_report.get("resolution_x"),
        "resolution_y": pack_report.get("resolution_y"),
        "resolution_percentage": pack_report.get("resolution_percentage") or 100,
        "samples": samples_override or pack_report.get("samples"),
        "file_format": pack_report.get("file_format") or "PNG",
        "max_cu_budget": max_cu_budget,
        "auto_disconnect": auto_disconnect,
        "sha256": compute_sha256(dest_blend) if (not dry_run and dest_blend.is_file()) else None,
        "warnings": (
            pack_report.get("missing_after_pack", [])
            + pack_report.get("external_caches", [])
            + pack_report.get("pack_warnings", [])
        ),
    }

    if not dry_run:
        manifest_path = job_dir / "render_job.json"
        tmp_manifest = job_dir / ".render_job.json.tmp"
        tmp_manifest.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        os.replace(tmp_manifest, manifest_path)

    synced_scripts = sync_colab_scripts(drive_root, dry_run=dry_run)
    prompt = build_mcp_prompt(
        resolved_job_name,
        manifest,
        mode=mode,
        max_cu_budget=max_cu_budget,
        auto_disconnect=auto_disconnect,
    )

    print(f"[SYNC READY] Job folder : {job_dir}")
    print(f"[SYNC READY] Blend file : {dest_blend}")
    print(f"[SYNC READY] Blender ver: {blender_ver} (header={header_info.major_minor}, {header_info.header_format})")
    if synced_scripts:
        print(f"[SCRIPTS] Updated {len(synced_scripts)} helper file(s) in {drive_root / '_scripts'}")
    if manifest["warnings"]:
        print("[WARNINGS] Review before rendering on Colab:")
        for w in manifest["warnings"]:
            print(f"  - {w}")

    print("\n--- Copy-paste this prompt into Gemini CLI or Antigravity (with colab-mcp) ---")
    print(prompt)
    print("-------------------------------------------------------------------------------")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Pack a local Blender scene and sync it to Google Drive for Colab Cycles rendering."
    )
    parser.add_argument("blend_file", help="Path to local .blend file on your Surface Studio.")
    parser.add_argument(
        "--drive-root",
        default=None,
        help=r"Google Drive sync root (default: auto-detects G:\My Drive\BlenderRender).",
    )
    parser.add_argument("--job-name", default=None, help="Job folder name (default: .blend filename stem).")
    parser.add_argument("--blender-exe", default=None, help="Explicit path to local blender.exe.")
    parser.add_argument(
        "--skip-pack",
        action="store_true",
        help="Copy .blend as-is without launching local Blender to pack external resources.",
    )
    parser.add_argument(
        "--mode",
        choices=["ANIMATION", "SINGLE_FRAME"],
        default="ANIMATION",
        help="Default render mode written to render_job.json and MCP prompt.",
    )
    parser.add_argument("--samples", type=int, default=None, help="Optional Cycles sample count override.")
    parser.add_argument("--frame-start", type=int, default=None, help="Optional start frame override.")
    parser.add_argument("--frame-end", type=int, default=None, help="Optional end frame override.")
    parser.add_argument(
        "--max-cu-budget",
        type=float,
        default=15.0,
        help="Compute Unit guardrail cap written into render_job.json (default: 15.0 CU).",
    )
    parser.add_argument(
        "--keep-runtime-alive",
        action="store_true",
        help="Do not instruct Colab to auto-disconnect after the render finishes.",
    )
    parser.add_argument("--dry-run", action="store_true", help="Inspect only; do not write files.")
    args = parser.parse_args()

    drive_root = discover_drive_root(args.drive_root)
    prepare_and_sync_job(
        Path(args.blend_file),
        drive_root=drive_root,
        job_name=args.job_name,
        blender_exe=Path(args.blender_exe) if args.blender_exe else None,
        skip_pack=args.skip_pack,
        mode=args.mode,
        samples_override=args.samples,
        frame_start_override=args.frame_start,
        frame_end_override=args.frame_end,
        max_cu_budget=args.max_cu_budget,
        auto_disconnect=not args.keep_runtime_alive,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
