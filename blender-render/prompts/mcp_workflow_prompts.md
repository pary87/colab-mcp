# MCP Workflow Prompts (`colab-mcp` + Gemini CLI / Antigravity)

Use these prompts in **Gemini CLI** or **Antigravity** on your Windows Surface Studio once `colab-mcp` is configured and your `.blend` job has been synced to `G:\My Drive\BlenderRender\jobs\<JOB_NAME>\`.

---

## 1. Full Guided Workflow (Sanity Check -> Approve -> Resumable Render -> Auto-Disconnect)

Replace `<JOB_NAME>` with your job folder name (or omit to auto-pick the latest job):

```text
Connect to Google Colab using colab-mcp. Once connected, wait for me to confirm a GPU runtime (L4 or T4) is selected, then run this Blender Cycles workflow for job '<JOB_NAME>':

1. Mount Google Drive at /content/drive, run !nvidia-smi, add /content/drive/MyDrive/BlenderRender/_scripts to sys.path, and call check_gpu(require_gpu=True).
2. Load /content/drive/MyDrive/BlenderRender/jobs/<JOB_NAME>/render_job.json and call ensure_blender(blend_path=..., drive_cache_dir="/content/drive/MyDrive/BlenderRender/_cache/blender") to install/cache the matching headless Linux Blender version.
3. Run a 1-frame low-sample sanity check (16 samples, 50% res) using run_sanity_check(..., fail_on_missing_textures=True).
4. Stop and report: GPU model, Blender version installed, sanity render time, any missing asset warnings, and estimated full-batch time + Compute Unit cost. Wait for my approval before starting the full render.
```

After inspecting the sanity frame in `G:\My Drive\BlenderRender\jobs\<JOB_NAME>\output\_sanity\`, follow up with:

```text
Sanity check looks good! Run run_batch_render(...) for the full frame range in render_job.json with skip_existing=True, chunk_size=5, max_cu_budget=15.0, make_mp4=True. When finished (or if it stops on a guardrail), immediately call safe_shutdown_colab(flush_drive=True, unassign=True, grace_seconds=5) so no idle GPU Compute Units are burned.
```

---

## 2. Single-Frame Hero Still (Fast Lookdev / Final Still)

```text
Connect to Google Colab via colab-mcp and render a single hero frame for my latest job in /content/drive/MyDrive/BlenderRender/jobs/:

1. Mount Google Drive, verify GPU with check_gpu(require_gpu=True), and install/cache matching Linux Blender with ensure_blender(...).
2. Run a quick 1-frame sanity check at 16 samples, 50% resolution via run_sanity_check(...).
3. If there are no missing textures and the sanity render completes in under 30 seconds, immediately render frame 1 at full resolution (100%) and 256 samples using run_batch_render(..., frame_start=1, frame_end=1, samples=256, res_percent=100, skip_existing=False).
4. Flush Drive and disconnect the Colab GPU runtime with safe_shutdown_colab(flush_drive=True, unassign=True, grace_seconds=5).
```

---

## 3. Resume an Interrupted Animation Batch

Use this if a previous Colab session timed out, disconnected, or hit your `max_cu_budget` halfway through an animation:

```text
Connect to Google Colab via colab-mcp and resume my interrupted Blender render job '<JOB_NAME>' in /content/drive/MyDrive/BlenderRender/jobs/<JOB_NAME>/:

1. Mount Google Drive, verify GPU with check_gpu(require_gpu=True), and restore cached Linux Blender with ensure_blender(...).
2. Skip the sanity check and call run_batch_render(...) with skip_existing=True, chunk_size=5, max_cu_budget=20.0, make_mp4=True so only missing or incomplete frames are rendered.
3. Report how many frames were skipped vs newly rendered, total estimated CU used, and then call safe_shutdown_colab(flush_drive=True, unassign=True, grace_seconds=5).
```

---

## 4. Emergency CU Hygiene Cleanup (Flush & Disconnect Immediately)

```text
Flush Google Drive and immediately unassign the active Colab GPU runtime using safe_shutdown_colab(flush_drive=True, unassign=True, grace_seconds=0) so I stop burning Compute Units. Confirm once disconnected.
```
