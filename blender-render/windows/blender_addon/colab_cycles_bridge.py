"""Colab Cycles Bridge — lightweight Blender add-on (Blender 4.2 LTS through 5.x).

Adds a 'Colab GPU' sidebar tab in the 3D Viewport (press N) on your Windows Surface Studio:
- Packs external textures into a compressed copy of your scene (without altering your working file)
- Checks for missing textures & external VDB/fluid caches
- Writes ``render_job.json`` with exact Blender version parity to Google Drive for Desktop
- Mirrors the Colab helper scripts to ``_scripts/`` (optional)
- Copies a ready-to-paste MCP prompt to the Windows clipboard for Gemini CLI / Antigravity
- Opens the synced Drive output folder in Windows Explorer
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

import bpy  # type: ignore[import-not-found]
from bpy.props import (  # type: ignore[import-not-found]
    BoolProperty,
    EnumProperty,
    FloatProperty,
    PointerProperty,
    StringProperty,
)
from bpy.types import Operator, Panel, PropertyGroup  # type: ignore[import-not-found]

bl_info = {
    "name": "Colab Cycles Bridge (colab-mcp)",
    "author": "pary87/colab-mcp",
    "version": (1, 0, 0),
    "blender": (4, 2, 0),
    "location": "View3D > Sidebar (N) > Colab GPU",
    "description": "Pack scenes, sync to Google Drive for Desktop, and copy MCP prompts for Google Colab Cycles GPU rendering.",
    "category": "Render",
}

COLAB_SYNC_FILES = (
    "blend_version.py",
    "blender_installer.py",
    "cycles_gpu_config.py",
    "render_runner.py",
    "blender_cycles_colab.ipynb",
)


def _default_drive_root() -> str:
    for letter in ("G", "H", "I", "D", "E", "F"):
        candidate = Path(f"{letter}:\\My Drive")
        if candidate.is_dir():
            return str(candidate / "BlenderRender")
    return r"G:\My Drive\BlenderRender"


def _sanitize_job_name(raw_name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", raw_name.strip()).strip("._-")
    return cleaned or "blender_job"


def _compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _build_mcp_prompt(job_name: str, manifest: dict) -> str:
    ver = manifest.get("blender_version", "auto")
    f_start = manifest.get("frame_start", 1)
    f_end = manifest.get("frame_end", f_start)
    samples = manifest.get("samples", 128)
    mode = manifest.get("render_mode", "ANIMATION")
    max_cu = manifest.get("max_cu_budget", 15.0)
    auto_disconnect = manifest.get("auto_disconnect", True)

    frame_desc = (
        f"frame {f_start} only (single-frame still)"
        if mode == "SINGLE_FRAME" or f_start == f_end
        else f"frames {f_start}..{f_end} (resumable animation, skip completed frames)"
    )
    disconnect_clause = (
        "When finished, flush Google Drive and call runtime.unassign() immediately so no idle GPU compute units are burned."
        if auto_disconnect
        else "Keep the Colab runtime connected after finishing and remind me to disconnect manually."
    )
    return (
        f"Connect to Google Colab via colab-mcp and render my Blender job '{job_name}' "
        f"from /content/drive/MyDrive/BlenderRender/jobs/{job_name}/ using the helper scripts in "
        f"/content/drive/MyDrive/BlenderRender/_scripts/.\n"
        f"1. Mount Google Drive and run check_gpu(require_gpu=True) to verify an NVIDIA GPU (L4/T4/A100).\n"
        f"2. Run ensure_blender(blend_path=...) to install/cache Linux Blender {ver}.\n"
        f"3. Run a 1-frame low-sample sanity check (16 samples, 50% res) via run_sanity_check(...) and report timing + estimated CU cost.\n"
        f"4. If the sanity check looks clean and stays under {max_cu} CU, run run_batch_render(...) for {frame_desc} "
        f"at {samples} samples with skip_existing=True, chunk_size=5, and max_cu_budget={max_cu}.\n"
        f"5. {disconnect_clause}"
    )


class ColabCyclesSettings(PropertyGroup):
    drive_root: StringProperty(
        name="Drive Sync Root",
        description="Local Google Drive for Desktop folder (e.g. G:\\My Drive\\BlenderRender)",
        default=_default_drive_root(),
        subtype="DIR_PATH",
    )
    scripts_source_dir: StringProperty(
        name="Colab Scripts Dir",
        description="Optional path to colab-mcp\\blender-render\\colab to auto-sync _scripts/ to Drive",
        default="",
        subtype="DIR_PATH",
    )
    job_name: StringProperty(
        name="Job Name",
        description="Subfolder under BlenderRender/jobs/ (leave blank to use .blend filename)",
        default="",
    )
    render_mode: EnumProperty(
        name="Mode",
        items=[
            ("ANIMATION", "Animation (Resumable)", "Render frame_start..frame_end with skip-existing resume"),
            ("SINGLE_FRAME", "Single Frame", "Render current frame only"),
        ],
        default="ANIMATION",
    )
    max_cu_budget: FloatProperty(
        name="Max CU Budget",
        description="Safety guardrail in Colab Compute Units before stopping gracefully between chunks",
        default=15.0,
        min=0.5,
        max=200.0,
    )
    auto_disconnect: BoolProperty(
        name="Auto-Disconnect GPU",
        description="Flush Drive and call runtime.unassign() when render finishes to prevent idle CU burn",
        default=True,
    )
    last_status: StringProperty(
        name="Last Status",
        default="Ready to pack & sync.",
    )


class COLABCYCLES_OT_pack_and_push(Operator):
    """Pack external textures into a compressed copy on Google Drive and copy the MCP render prompt."""

    bl_idname = "colab_cycles.pack_and_push"
    bl_label = "Pack & Push to Drive"
    bl_options = {"REGISTER"}

    def execute(self, context):
        scene = context.scene
        props = scene.colab_cycles
        drive_root = Path(bpy.path.abspath(props.drive_root)).expanduser()

        blend_stem = Path(bpy.data.filepath).stem if bpy.data.filepath else "untitled_scene"
        job_name = _sanitize_job_name(props.job_name or blend_stem)
        job_dir = drive_root / "jobs" / job_name
        output_dir = job_dir / "output"
        job_dir.mkdir(parents=True, exist_ok=True)
        output_dir.mkdir(parents=True, exist_ok=True)

        warnings: list[str] = []
        try:
            bpy.ops.file.pack_all()
        except Exception as exc:  # noqa: BLE001
            warnings.append(f"pack_all warning: {exc}")

        for img in bpy.data.images:
            if img.source in {"FILE", "SEQUENCE", "MOVIE"} and img.packed_file is None and img.filepath:
                warnings.append(f"Unpacked image '{img.name}': {img.filepath}")

        for obj in bpy.data.objects:
            if getattr(obj, "type", None) == "VOLUME" and getattr(obj.data, "filepath", ""):
                warnings.append(f"External VDB volume '{obj.name}': {obj.data.filepath}")

        packed_filename = f"{blend_stem}_packed.blend"
        tmp_blend = job_dir / f".{packed_filename}.tmp"
        dest_blend = job_dir / packed_filename

        # Save compressed copy without changing the user's currently open working .blend path
        bpy.ops.wm.save_as_mainfile(filepath=str(tmp_blend), copy=True, compress=True)
        os.replace(tmp_blend, dest_blend)

        f_start = int(scene.frame_current if props.render_mode == "SINGLE_FRAME" else scene.frame_start)
        f_end = int(scene.frame_current if props.render_mode == "SINGLE_FRAME" else scene.frame_end)
        render = scene.render
        blender_ver = ".".join(str(v) for v in bpy.app.version)

        manifest = {
            "schema_version": 1,
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "job_name": job_name,
            "source_filename": Path(bpy.data.filepath).name if bpy.data.filepath else f"{blend_stem}.blend",
            "blend_filename": packed_filename,
            "blender_version": blender_ver,
            "scene_name": scene.name,
            "camera": scene.camera.name if scene.camera else None,
            "render_mode": props.render_mode,
            "frame_start": f_start,
            "frame_end": f_end,
            "frame_step": int(scene.frame_step),
            "fps": int(render.fps),
            "resolution_x": int(render.resolution_x),
            "resolution_y": int(render.resolution_y),
            "resolution_percentage": int(render.resolution_percentage),
            "samples": int(scene.cycles.samples) if hasattr(scene, "cycles") else 128,
            "file_format": render.image_settings.file_format,
            "max_cu_budget": float(props.max_cu_budget),
            "auto_disconnect": bool(props.auto_disconnect),
            "sha256": _compute_sha256(dest_blend),
            "warnings": warnings,
        }

        manifest_path = job_dir / "render_job.json"
        tmp_manifest = job_dir / ".render_job.json.tmp"
        tmp_manifest.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        os.replace(tmp_manifest, manifest_path)

        # Optionally mirror Colab helper scripts into <drive_root>/_scripts/
        if props.scripts_source_dir.strip():
            src_scripts = Path(bpy.path.abspath(props.scripts_source_dir))
            if src_scripts.is_dir():
                dst_scripts = drive_root / "_scripts"
                dst_scripts.mkdir(parents=True, exist_ok=True)
                for fname in COLAB_SYNC_FILES:
                    src_f = src_scripts / fname
                    if src_f.is_file():
                        shutil.copy2(src_f, dst_scripts / fname)

        prompt = _build_mcp_prompt(job_name, manifest)
        context.window_manager.clipboard = prompt

        if warnings:
            props.last_status = f"Synced '{job_name}' ({len(warnings)} warning(s)). Prompt copied!"
            self.report({"WARNING"}, f"Synced '{job_name}' with {len(warnings)} warning(s). MCP prompt copied to clipboard.")
        else:
            props.last_status = f"Synced '{job_name}' (Blender {blender_ver}). Prompt copied!"
            self.report({"INFO"}, f"Synced '{job_name}' to Drive. Paste MCP prompt into Gemini CLI / Antigravity!")
        return {"FINISHED"}


class COLABCYCLES_OT_copy_prompt(Operator):
    """Copy the MCP render prompt for the current job to the clipboard."""

    bl_idname = "colab_cycles.copy_prompt"
    bl_label = "Copy MCP Prompt"

    def execute(self, context):
        scene = context.scene
        props = scene.colab_cycles
        blend_stem = Path(bpy.data.filepath).stem if bpy.data.filepath else "untitled_scene"
        job_name = _sanitize_job_name(props.job_name or blend_stem)
        f_start = int(scene.frame_current if props.render_mode == "SINGLE_FRAME" else scene.frame_start)
        f_end = int(scene.frame_current if props.render_mode == "SINGLE_FRAME" else scene.frame_end)
        manifest = {
            "blender_version": ".".join(str(v) for v in bpy.app.version),
            "render_mode": props.render_mode,
            "frame_start": f_start,
            "frame_end": f_end,
            "samples": int(scene.cycles.samples) if hasattr(scene, "cycles") else 128,
            "max_cu_budget": float(props.max_cu_budget),
            "auto_disconnect": bool(props.auto_disconnect),
        }
        context.window_manager.clipboard = _build_mcp_prompt(job_name, manifest)
        self.report({"INFO"}, f"Copied MCP render prompt for '{job_name}' to clipboard.")
        return {"FINISHED"}


class COLABCYCLES_OT_open_output(Operator):
    """Open the synced Google Drive output folder for this job."""

    bl_idname = "colab_cycles.open_output"
    bl_label = "Open Synced Output Folder"

    def execute(self, context):
        props = context.scene.colab_cycles
        drive_root = Path(bpy.path.abspath(props.drive_root)).expanduser()
        blend_stem = Path(bpy.data.filepath).stem if bpy.data.filepath else "untitled_scene"
        job_name = _sanitize_job_name(props.job_name or blend_stem)
        output_dir = drive_root / "jobs" / job_name / "output"
        output_dir.mkdir(parents=True, exist_ok=True)

        if sys.platform.startswith("win"):
            os.startfile(str(output_dir))  # type: ignore[attr-defined]
        elif sys.platform == "darwin":
            subprocess.Popen(["open", str(output_dir)])
        else:
            subprocess.Popen(["xdg-open", str(output_dir)])
        return {"FINISHED"}


class COLABCYCLES_PT_panel(Panel):
    bl_label = "Colab Cycles GPU"
    bl_idname = "COLABCYCLES_PT_panel"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Colab GPU"

    def draw(self, context):
        layout = self.layout
        props = context.scene.colab_cycles
        scene = context.scene

        col = layout.column(align=True)
        col.prop(props, "drive_root")
        col.prop(props, "scripts_source_dir")
        col.prop(props, "job_name")

        box = layout.box()
        box.label(text=f"Blender {'.'.join(map(str, bpy.app.version))} | Samples: {scene.cycles.samples if hasattr(scene, 'cycles') else 'N/A'}")
        box.prop(props, "render_mode")
        box.prop(props, "max_cu_budget")
        box.prop(props, "auto_disconnect")

        layout.separator()
        row = layout.row(align=True)
        row.scale_y = 1.4
        row.operator("colab_cycles.pack_and_push", icon="EXPORT")

        row2 = layout.row(align=True)
        row2.operator("colab_cycles.copy_prompt", icon="COPYDOWN")
        row2.operator("colab_cycles.open_output", icon="FILE_FOLDER")

        layout.label(text=props.last_status, icon="INFO")


CLASSES = (
    ColabCyclesSettings,
    COLABCYCLES_OT_pack_and_push,
    COLABCYCLES_OT_copy_prompt,
    COLABCYCLES_OT_open_output,
    COLABCYCLES_PT_panel,
)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.colab_cycles = PointerProperty(type=ColabCyclesSettings)


def unregister():
    del bpy.types.Scene.colab_cycles
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)


if __name__ == "__main__":
    register()
