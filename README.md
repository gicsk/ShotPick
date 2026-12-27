# ShotPick

A command-line tool that helps you cull a folder of photos: it groups bursts and near-identical shots, scores them
locally (sharpness, exposure, aesthetics), lets an AI pick the best of each group, and leaves the final word to you in a
review page in your browser. **It never deletes anything**: kept photos go to `keep/`, the others to `review/`, and RAW
files and `.xmp`/`.aae` sidecars of the same name move along.

![Review page: similar shots side by side, with local and AI picks](docs/review.jpg)

中文说明见 [README.zh-CN.md](README.zh-CN.md) (the command-line output and the review page are in Chinese for now).

```
shotpick analyze <folder> --keep 1    # 1. group and score locally; nothing leaves your computer
shotpick judge   <folder>             # 2. let a multimodal API judge each group,
                                        #    or let a coding agent do it (see .claude/skills/shotpick)
shotpick review  <folder>             # 3. confirm in the browser (side by side, synchronized 100 % zoom)
shotpick apply   <folder>             # 4. move the photos; --action report only previews
shotpick undo    <folder>             #    changed your mind: put everything back
```

- **Install:** Python 3.11+. `uv tool install "shotpick[all] @ git+https://github.com/gicsk/ShotPick"`, or clone the
  repository and run `pip install -e "./ShotPick[all]"` in an environment you already have. uv installs the CUDA build of PyTorch on Windows and Linux; add `--no-sources` for the
  smaller CPU build. Then `shotpick models` downloads the model weights (about 660 MB).
- **AI providers:** Gemini, Claude, or any OpenAI-compatible API (OpenAI, Qwen, GLM, Kimi, OpenRouter, a local Ollama).
  Put the key in an environment variable such as `GEMINI_API_KEY`, or in `config.local.yaml`: next to `config.yaml` when
  you run from this folder, else in the user config folder (`%APPDATA%\shotpick`, `~/.config/shotpick`,
  `~/Library/Application Support/shotpick`). Step 2 is optional.
- **Privacy:** only `judge` (and the one-shot mode with AI on) uploads anything: downscaled copies without EXIF/GPS,
  together with the file names, to the provider you chose.
- **Review page:** side-by-side comparison with synchronized zoom, shutter/aperture/ISO/focal length, groups mentioned by
  the AI open next to the current one, undo (Ctrl+Z), and drafts that survive closing the browser.
- **Formats:** JPG, PNG, WebP, HEIC (with `pillow-heif`), and folders that only contain RAW files (scored from the embedded
  preview). Tested with Nikon NEF, Panasonic RW2 and Olympus ORF; other brands may work.
- **Status:** developed and used on Windows with an NVIDIA GPU. macOS and Linux run the automated tests only; on a Mac the
  models run on the CPU.

Sample photos in the screenshots come from [scikit-image](https://scikit-image.org) (CC0).

License: MIT for this project. The optional scoring models have their own terms; in particular **pyiqa is licensed for
noncommercial use only** (PolyForm Noncommercial 1.0.0). See the last section of README.zh-CN.md.
