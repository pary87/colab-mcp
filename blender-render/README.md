# Blender Cycles GPU Offloading (Windows Surface Studio -> Google Colab via `colab-mcp`)

Author scenes interactively in **Blender (4.2 LTS through 5.x)** on your **Windows Surface Studio**, while offloading heavy **Cycles OptiX/CUDA** rendering to NVIDIA GPUs (**T4, L4, or A100**) included with your **Google AI Pro** plan (200 monthly Colab Compute Units).

## Architecture

```mermaid
flowchart LR
    A["Windows Surface Studio<br/>Blender 4.2–5.x (Local Authoring)"] -->|"Pack & Sync<br/>(CLI or Blender Add-on)"| B["Google Drive for Desktop<br/>G:\My Drive\BlenderRender\jobs\<job>"]
    B <-->|"Auto Cloud Sync"| C["Google Colab GPU Runtime<br/>T4 / L4 / A100 + Headless Linux Blender"]
    D["Local MCP Client<br/>Gemini CLI / Antigravity"] <-->|"WebSocket Bridge<br/>pary87/colab-mcp"| C
    C -->|"Atomic Frame Sync<br/>(.tmp -> rename) + optional MP4"| B
    B -->|"Instant Local Access"| A
```

### Folder Layout on Google Drive (`G:\My Drive\BlenderRender`)

```text
BlenderRender/
├── _cache/
│   └── blender/                 # Cached official Linux blender-X.Y.Z-linux-x64.tar.xz
├── _scripts/                    # Auto-mirrored helper modules (blend_version, installer, runner)
└── jobs/
    └── <job_name>/
        ├── <scene>_packed.blend # Compressed copy with packed textures (your original stays untouched)
        ├── render_job.json      # Exact Blender version, frame range, samples, CU guardrails
        └── output/
            ├── _sanity/         # 1-frame low-sample sanity check preview
            ├── frame_0001.png   # Resumable, atomically synced frames
            ├── preview.mp4      # Optional H.264 preview assembled by ffmpeg
            └── render_summary.json
```

---

## 1. One-Time Setup on Your Windows Surface Studio

### Step 1.1 — Install `uv` (and Git)

`colab-mcp` requires Python 3.13+, and `uv` automatically fetches and manages the right Python version in isolation—no manual Python upgrades required.

Open **PowerShell** on your Surface Studio:

```powershell
winget install --id astral-sh.uv -e
winget install --id Git.Git -e
```

Close and reopen PowerShell, then verify:

```powershell
uv --version
uvx --version
```

### Step 1.2 — Clone `pary87/colab-mcp` (Recommended for Local Prep Scripts & Add-on)

```powershell
git clone -b feat/blender-cycles-workflow https://github.com/pary87/colab-mcp.git C:\dev\colab-mcp
```

### Step 1.3 — Verify Google Drive for Desktop

1. Install and sign into [Google Drive for Desktop](https://www.google.com/drive/download/) with the same Google Account that holds your **Google AI Pro** plan.
2. Confirm your mounted Drive path exists (typically `G:\My Drive`).
3. Create the workspace root folder:

```powershell
New-Item -ItemType Directory -Force "G:\My Drive\BlenderRender"
```

### Step 1.4 — Configure `colab-mcp` in Your Local MCP Clients

> **Important:** `colab-mcp` runs locally on your Surface Studio, opens Google Colab in your default Windows browser, and dynamically exposes Colab notebook tools via `notifications/tools/list_changed`.

#### Option A: Gemini CLI (`%USERPROFILE%\.gemini\settings.json`)

Edit `%USERPROFILE%\.gemini\settings.json` (or `.gemini\settings.json` inside a project folder) and merge the `mcpServers` entry from `windows/mcp_configs/gemini-cli-settings.json`:

```json
{
  "mcpServers": {
    "colab-mcp": {
      "command": "uvx",
      "args": [
        "--from",
        "git+https://github.com/pary87/colab-mcp",
        "colab-mcp"
      ],
      "timeout": 60000
    }
  }
}
```

*(Prefer running from your local clone? Replace `"command": "uvx"` and `"args"` with `"command": "uv"` and `"args": ["--directory", "C:\\dev\\colab-mcp", "run", "colab-mcp]`.)*

#### Option B: Antigravity (`%USERPROFILE%\.gemini\config\mcp_config.json`)

Edit `%USERPROFILE%\.gemini\config\mcp_config.json` (or in the Antigravity App, switch to **Software Engineering** layout under **Settings > General > Interface Layout**, then open **Plugins > Installed > MCP Servers > Copy Config File Path**) and merge the entry from `windows/mcp_configs/antigravity-mcp-config.json`:

```json
{
  "mcpServers": {
    "colab-mcp": {
      "command": "uvx",
      "args": [
        "--from",
        "git+https://github.com/pary87/colab-mcp",
        "colab-mcp"
      ]
    }
  }
}
```

Verify in Antigravity CLI with `/mcp` (or inspect **Plugins > Installed > MCP Servers** in the Antigravity App).

### Step 1.5 — (Optional) Install the Blender Add-on (`Colab Cycles Bridge`)

Compatible with **Blender 4.2 LTS through 5.x**:

1. Open Blender on your Surface Studio.
2. Go to **Edit > Preferences > Add-ons**.
3. Click the top-right **∨** dropdown menu > **Install from Disk...**.
4. Select `C:\dev\colab-mcp\blender-render\windows\blender_addon\colab_cycles_bridge.py`.
5. Enable **Render: Colab Cycles Bridge (colab-mcp)**.
6. In the 3D Viewport, press **N** and open the **Colab GPU** tab:
   - Set **Drive Sync Root** to `G:\My Drive\BlenderRender`.
   - Set **Colab Scripts Dir** to `C:\dev\colab-mcp\blender-render\colab` (keeps Drive `_scripts/` automatically updated).

---

## 2. Day-to-Day Rendering Workflow

### Step 2.1 — Pack & Push Your Scene from the Surface Studio

**Using the Blender Add-on (fastest):**
1. Open the **Colab GPU** tab in the 3D Viewport sidebar (`N`).
2. Pick **Mode** (`Animation (Resumable)` or `Single Frame`), set your **Max CU Budget** (default `15.0`), and keep **Auto-Disconnect GPU** checked.
3. Click **Pack & Push to Drive**.
   - Saves a compressed copy with packed textures to `G:\My Drive\BlenderRender\jobs\<job>\` and writes `render_job.json` with your exact Blender `major.minor.patch` version.
   - Automatically copies a tailored **MCP render prompt** to your Windows clipboard!
   - *(Note: `Pack & Push` packs external images into memory before writing the Drive copy; your working `.blend` on disk is untouched unless you press Ctrl+S afterward.)*

**Or using the CLI script (leaves your open Blender session untouched):**

```powershell
uv run python C:\dev\colab-mcp\blender-render\windows\prepare_and_sync.py "C:\Projects\my_scene.blend" --mode ANIMATION --max-cu-budget 15
```

Useful CLI flags:
- `--mode SINGLE_FRAME --frame-start 42 --samples 256` — hero still shot
- `--skip-pack` — if you already ran `File -> External Data -> Pack Resources` in Blender
- `--blender-exe "C:\Program Files\Blender Foundation\Blender 5.0\blender.exe"` — force a specific local Blender build
- `--dry-run` — verify version header & target paths without writing files

Wait a few seconds for the Google Drive for Desktop tray icon to show the packed `.blend` upload is complete.

### Step 2.2 — Trigger the Colab GPU Render via `colab-mcp`

1. Paste the copied prompt into **Gemini CLI** or **Antigravity** (or pick a template from [`prompts/mcp_workflow_prompts.md`](prompts/mcp_workflow_prompts.md)).
2. The agent calls `open_colab_browser_connection`, which opens a Google Colab tab in your Windows browser connected back to your local MCP client.
3. **Important (First Time per Session):** In the Colab browser tab, choose **Runtime > Change runtime type** and select **L4** (recommended) or **T4** / **A100**, then click **Save** so the notebook is attached to a GPU before running cells.
4. Approve the Google Drive mount prompt in the browser tab when Cell 1 runs.
5. The agent will:
   - Verify `nvidia-smi` (refusing to silently fall back to slow CPU).
   - Auto-detect your `.blend` version (supports both classic 12-byte Blender 4.x headers and Blender 5.0+ 17-byte headers, raw/gzip/zstd) and restore the matching Linux Blender tarball from Drive cache (or download + verify SHA-256 once).
   - Run a **1-frame low-sample sanity check** (16 samples, 50% res), check for missing textures, and report estimated full-batch time + Compute Unit cost.
   - Execute the **resumable full render** in persistent-VRAM chunks (`chunk_size=5`), validating each frame's size + image magic bytes and copying atomically (`.tmp` -> rename) into Drive.
   - Flush Drive (`drive.flush_and_unmount()`) and release the GPU (`runtime.unassign()`) automatically when finished!

*(Prefer running manually without an MCP agent? Upload or open `colab/blender_cycles_colab.ipynb` in Google Colab and run Cells 1–6 using the built-in form fields.)*

### Step 2.3 — Review Synced Renders Locally

Rendered frames appear automatically in Windows Explorer under:

```text
G:\My Drive\BlenderRender\jobs\<job_name>\output\
```

In the Blender add-on, click **Open Synced Output Folder** to jump straight there.

---

## 3. Compute Unit (CU) Hygiene & 200 CU/Month Budgeting

Google does not publish fixed CU/hr rates (they vary by demand), so treat these community-measured figures as planning guardrails:

| Colab GPU | VRAM | Approx. CU / hr | Est. Hours per 200 CU | Best Cycles Use Case |
| :--- | :---: | :---: | :---: | :--- |
| **T4** | 16 GB | ~1.1 – 1.2 | ~165 – 180 hrs | Sanity checks, lookdev stills, light/medium scenes |
| **L4** *(Recommended)* | 24 GB | ~1.5 – 1.7 | ~115 – 130 hrs | **Best price/performance** for Cycles OptiX animations |
| **A100 (40 GB)** | 40 GB | ~5.3 – 5.4 | ~37 hrs | Very heavy geometry/textures, tight deadlines |
| **A100 (80 GB)** | 80 GB | ~6.8 – 7.5 | ~27 – 29 hrs | Massive volumes / 8K UDIM scenes exceeding 24 GB VRAM |

### Built-in Safety Guardrails
1. **Always Sanity-Check First:** `run_sanity_check()` renders 1 frame at 16 samples / 50% res, catches missing unpacked textures before you burn a single CU on pink frames, and projects total batch CU cost.
2. **Hard Runtime & CU Caps:** `max_cu_budget` and `max_runtime_minutes` stop cleanly between chunks so a runaway scene never drains your 200 monthly CUs overnight.
3. **Zero-Waste Resume:** If Colab disconnects or hits your budget cap, re-running `run_batch_render(..., skip_existing=True)` checks file size + image magic bytes (PNG/JPEG/EXR/TIFF) and only renders missing/incomplete frames.
4. **Never Leave a GPU Idle:** Always keep `AUTO_DISCONNECT_AFTER_RENDER = True` (or ask your MCP agent to call `safe_shutdown_colab(flush_drive=True, unassign=True)`). Flushing Drive *before* `runtime.unassign()` guarantees your final frames finish syncing before the VM terminates.

---

## 4. Troubleshooting

- **Pink textures in sanity frame:** You had relative/unpacked textures or external UDIMs. Re-run `prepare_and_sync.py` (without `--skip-pack`) or check `warnings` in `render_job.json`.
- **External VDB / Fluid / Alembic caches:** Blender's `pack_all()` cannot embed external `.vdb` / `.abc` / fluid cache folders inside a `.blend` file. Copy the cache folder into `G:\My Drive\BlenderRender\jobs\<job>\caches\` and use relative paths (`//caches/...`) in Blender before syncing.
- **OptiX fails on an older GPU:** Set `DEVICE_BACKEND = "AUTO"` (default)—`cycles_gpu_config.py` automatically falls back from `OPTIX` to `CUDA` while keeping CPU disabled so Colab's 2-core Xeon never bottlenecks the GPU.
- **Out of VRAM on T4 (16 GB):** Switch to an **L4 (24 GB)** runtime or pass `--no-persistent-data` (`persistent_data=False`) to trade a small amount of scene-reload time for lower VRAM usage.
- **`colab-mcp` connection timed out (60s):** Make sure your default Windows browser opened the Colab URL, you are signed into your Google account in that browser profile, and your MCP client supports `notifications/tools/list_changed` (Gemini CLI, Antigravity, Claude Code, Windsurf).
