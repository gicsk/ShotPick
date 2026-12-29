# ShotPick

[中文](README.md) | **English**

A non-destructive CLI photo culling tool: group bursts and near-duplicates locally, score sharpness, exposure, and aesthetics, optionally delegate selection to a multimodal AI or coding agent, and confirm the final picks side-by-side in your browser. Kept JPGs stay where they are and their RAW files move to `keep/`; rejected JPGs and RAW files go to `review/` together, ready for you to delete. **ShotPick never deletes a photo**, and sidecars (`.xmp`, `.aae`, `.dop`, `.pp3`) follow the file they belong to.

> Note: CLI output and the browser review interface are currently in Chinese.

![Review page: similar shots side by side, with local and AI picks](docs/review.jpg)

```bash
shotpick analyze <folder> --keep 1    # 1. group and score locally; nothing leaves your machine
shotpick judge   <folder>             # 2. judge each group via a multimodal API,
                                      #    or delegate to a coding agent (see .claude/skills/shotpick)
shotpick review  <folder>             # 3. confirm in the browser (side-by-side, synchronized 100% zoom)
shotpick apply   <folder>             # 4. move files (--action report previews, --action copy copies picks to keep/, rejects to review/)
shotpick undo    <folder>             #    restore files from the latest apply
```

- **Installation:** Requires Python 3.11+. Install in an isolated environment with `uv tool install "shotpick[all] @ git+https://github.com/gicsk/ShotPick"`, or clone and run `python -m pip install -e "./ShotPick[all]"` in an existing environment. `uv` installs the CUDA build of PyTorch on Windows and Linux; pass `--no-sources` for the smaller CPU build. Run `shotpick models` once to download model weights (~660 MB). Optional extras: `iqa` (aesthetic & technical quality models), `heic` (`pillow-heif`), `clip` (CLIP semantic grouping), and `all` (`iqa` + `heic`).
- **Workflow options:** Step 2 is optional—skip it to review local picks directly. Pass `--subfolders` to process first-level date subdirectories independently. Use `shotpick sample <folder>` to generate a 40-photo contact sheet beforehand, or `shotpick pending <folder>` when delegating step 2 to a coding agent such as Claude Code (see [`.claude/skills/shotpick/SKILL.md`](.claude/skills/shotpick/SKILL.md)).
- **AI providers:** Built-in support for Gemini, Claude, and OpenAI-compatible APIs (OpenAI, Qwen, GLM, Kimi, OpenRouter, or local Ollama). Provide keys via environment variables (e.g., `GEMINI_API_KEY`) or `config.local.yaml` (next to `config.yaml` for local/editable installs, or in the user config directory: `%APPDATA%\shotpick`, `~/Library/Application Support/shotpick`, `~/.config/shotpick`).
- **Privacy:** `analyze`, `review`, and `apply` run entirely locally (`127.0.0.1` with a random URL token). Only `judge` (and one-shot mode with AI enabled) transmits data: downscaled copies (1024 px long edge; 3×3 grids for single-shot review) stripped of EXIF/GPS metadata, along with file names, sent to the configured provider.
- **Browser review:** Side-by-side comparison with synchronized 100% zoom and pan, exposure metadata (shutter, aperture, ISO, focal length), clickable cross-references to groups mentioned in AI reasoning, undo (`Ctrl+Z`), and auto-saved drafts that persist across browser restarts. Changed your mind after `apply`? Run `review` and `apply` again; files are re-sorted to match. `apply` also clears the thumbnails in `cull_report/` (rebuilt on demand; set `output.clean_after_apply: false` to keep them), and `analyze` skips folders that were already applied unless you pass `--redo`.
- **Formats & limitations:** Supports JPG, PNG, WebP, HEIC (via `pillow-heif`), and RAW-only directories (scored using embedded previews). Tested with Nikon NEF, Panasonic RW2, and Olympus ORF (Canon CR3 falls back to file mtime and portrait previews may appear unrotated; Nikon HE/HE* compressed NEF is untested). Not suited for botanical documentation shoots where different views of the same plant may be grouped together.
- **Status & development:** Developed and tested in production on Windows with an NVIDIA GPU; macOS and Linux are verified via the automated test suite (`python -m pip install -e ".[test]" && python -m pytest`), with models running on CPU on macOS. Screenshot sample images are from [scikit-image](https://scikit-image.org) (CC0).
- **License:** MIT for this repository (see [`LICENSE`](LICENSE)). Optional scoring models and third-party dependencies are governed by their own licenses—notably, **`pyiqa` (the `iqa` extra, including TOPIQ models) is licensed under PolyForm Noncommercial 1.0.0 (noncommercial use only)**. Omit `iqa` or disable `use_aesthetic_model` and `use_tech_model` for commercial use. Other dependencies: PyTorch, NumPy, ImageHash (BSD); OpenCV, requests (Apache-2.0); Pillow (MIT-CMU / HPND); `pillow-heif` (BSD-3-Clause; bundled `libheif` is LGPL-3.0).
