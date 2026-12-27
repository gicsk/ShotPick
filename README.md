# ShotPick

**中文** | [English](#english)

给一个照片文件夹做初筛的命令行工具：

1. 按拍摄时间和画面相似度，把连拍和几乎一样的照片分成一组；
2. 本地打分（清晰度、曝光、美学）；
3. 交给 AI 逐组挑选：可以用 Claude Code 等 agent，也可以用多模态 API；这一步可以跳过；
4. 你在浏览器里最后确认，再移动照片。

选中的照片移进 `keep/`，落选的移进 `review/`，**不会删除任何文件**。同名的 RAW 和修图记录（`.xmp`、`.aae` 等）跟着照片一起移动。

![审阅页：相似照片并排，标出本地推荐和 AI 推荐](docs/review.jpg)

## 安装

需要 Python 3.11 或更高版本。命令名是 `shotpick`。

### 已有 Python 环境：可编辑安装

```bash
git clone https://github.com/gicsk/ShotPick
python -m pip install -e "./ShotPick[all]"
```

改了源码立刻生效，配置用仓库文件夹里的 `config.yaml`。环境里已经装好依赖的，可以去掉 `[all]`。

### 新电脑：用 uv（推荐）

```bash
uv tool install "shotpick[all] @ git+https://github.com/gicsk/ShotPick"
```

uv 会建一个独立环境，在 Windows/Linux 上从 PyTorch 官方源安装 CUDA 版 torch。没有 NVIDIA 显卡的电脑也会装 CUDA 版：能用，程序会自动改用 CPU，只是多下载约 2 GB、多占约 4 GB 磁盘。想省下这些空间，就忽略 `pyproject.toml` 里写死的 CUDA 源：

```bash
uv tool install --no-sources "shotpick[all] @ git+https://github.com/gicsk/ShotPick"
```

不用 uv 时，先建一个虚拟环境，再运行：

```bash
pip install "shotpick[all] @ git+https://github.com/gicsk/ShotPick" --extra-index-url https://download.pytorch.org/whl/cu128
```

### 可选组件

| 组件 | 作用 |
|---|---|
| `iqa` | 美学和技术质量模型。不装也能用，但相似组只按清晰度和曝光排序 |
| `heic` | 读取 iPhone 的 HEIC 照片 |
| `clip` | CLIP 语义分组（`grouping.use_clip`，一般不用） |
| `all` | 等于 `iqa` + `heic` |

### 首次使用前下载模型

```bash
shotpick models
```

约 660 MB。

- 国内连不上 Hugging Face 时，可以在 `config.local.yaml` 里把 `models.hf_endpoint` 设成镜像，例如 `https://hf-mirror.com`。镜像由第三方维护，而 pyiqa 的权重文件在加载时能执行代码，请自行判断是否信任。
- 也可以在能下载的电脑上加 `--dir <文件夹>` 下好，再拷到下面的“个人配置目录”里，命名为 `models`。之后程序直接用这些权重，不再联网。

## 用法

| 命令 | 作用 |
|---|---|
| `shotpick analyze <文件夹> --keep 1` | 第 1 步：本地分组评分，每组推荐保留 1 张 |
| `shotpick judge <文件夹>` | 第 2 步（用 API）：让多模态模型逐组评判，可以中断后续跑 |
| `shotpick pending <文件夹>` | 第 2 步（用 agent）：列出下一批待评判的组 |
| `shotpick review <文件夹>` | 第 3 步：在浏览器里确认，点“保存最终决定” |
| `shotpick apply <文件夹>` | 第 4 步：按最终决定移动照片。`--action report` 只预览，`--action copy` 只复制 |
| `shotpick undo <文件夹>` | 撤销最近一次 `apply` 的移动，照片和 RAW 都放回原处 |
| `shotpick models` | 检查和下载模型权重 |
| `shotpick sample <文件夹>` | 均匀抽 40 张拼成一张图，先看看这个文件夹里有什么 |

- 不用 AI 时跳过第 2 步，审阅页里就是本地推荐。
- 文件夹按天分了子文件夹时，加 `--subfolders`，每个子文件夹各自处理。
- 根目录里没有同名 JPG 的 RAW 会直接参与评选，用 RAW 内嵌的预览图打分。放在 `RAW/` 子文件夹里、又没有对应 JPG 的 RAW 不会动。
- 每个子命令都可以加 `-h` 查看全部参数。不安装也能直接运行：`python shotpick.py <子命令> ...`。
- 不写子命令就是一步到位模式，不经人工确认：`shotpick <文件夹> --ai off --action move`。

### 审阅页

![和 AI 理由里提到的组并排对比](docs/compare.jpg)

- 点照片切换保留或落选；点 🔍 放大，几张照片的缩放和平移同步，上方显示快门、光圈、ISO 和焦距。
- AI 理由里提到的别的组（如“与组 27 重复”）可以点开，和本组放在一起对比。
- 每次点选都会自动存成草稿。中途退出后重新运行 `review` 会接着用，并能跳到上次看到的那一组。
- 点“保存最终决定”后本页锁定；用 `apply` 移动照片之前，随时可以重新运行 `review` 再改。已经移动了就先 `undo`。

| 按键 | 作用（看图层里） |
|---|---|
| 空格 | 鼠标停在照片上时打开看图层；再按关闭（或 Esc） |
| ← / → | 上一张 / 下一张；并排时是上一组 / 下一组 |
| ↑ / ↓ | 上一组 / 下一组 |
| 1–9 | 切换对应编号的保留或落选 |
| K | 切换当前照片 |
| Ctrl+Z | 撤销上一步改动（在审阅页也能用） |
| Enter | 原图 100% / 适应窗口；滚轮缩放，拖动平移 |
| C | 单张 / 并排 |
| R | 只看本组 / 和提到的组对比 |

### 用 Claude Code 等 agent 评判

流程写在 `.claude/skills/shotpick/SKILL.md`。在仓库文件夹里打开 Claude Code，说“帮我筛一下 `<文件夹>`”即可。想在任何位置使用，就把 `.claude/skills/shotpick` 文件夹复制到 `~/.claude/skills/`。agent 只写评判结论，不移动照片。

## 配置

程序按下面的顺序找 `config.yaml`，每次运行开头会显示用的是哪一份：

1. `--config` 指定的文件；
2. 程序旁边的（源码目录或可编辑安装时，就是仓库文件夹）；
3. 个人配置目录：Windows 是 `%APPDATA%\shotpick\`，macOS 是 `~/Library/Application Support/shotpick/`，Linux 是 `~/.config/shotpick/`；
4. 随程序安装的默认配置。升级时会被覆盖，要修改请先复制到个人配置目录。

API key 不要写进 `config.yaml`。设置环境变量（如 `GEMINI_API_KEY`），或者写进 `config.local.yaml`：

- 源码目录或可编辑安装：和 `config.yaml` 放在一起（已在 `.gitignore` 里）；
- 用 `uv tool install` 或普通 `pip install` 安装：放在上面的个人配置目录。运行 `judge` 时找不到 key，会提示这个文件的完整路径。

```yaml
ai:
  provider: gemini
  providers:
    gemini:
      api_key: "..."
```

内置了 Gemini、Claude、OpenAI、通义千问、智谱、Kimi、OpenRouter 和本机 Ollama 的写法，其它 OpenAI 兼容的接口照着加一项即可。

## 隐私

- `analyze`、`review`、`apply` 不上传任何东西。审阅页只在本机（`127.0.0.1`）打开，网址里带随机字符，别的网页读不到。
- 只有 `judge`，以及开着 AI 的一步到位模式，会把照片发给你选的服务商：缩小后的副本（长边 1024 像素；单张复核是九宫格拼图），不含 GPS 等 EXIF，但会附上文件名。

## 已知局限

- 主要在 Windows + NVIDIA 显卡上开发和使用。macOS、Linux 只跑自动测试；Mac 上模型用 CPU 计算。
- 实测过的 RAW：尼康 NEF、松下 RW2、奥林巴斯 ORF。佳能 CR3 只能用文件修改时间当拍摄时间，竖拍的预览可能是横的。尼康 Z8、Z9 等机型的 HE/HE* 压缩 NEF 没有实测：它的大预览是 H.265 格式，程序读不了，可能只用得上很小的 JPEG 预览。
- 不适合整理植物记录照：同一株的花、叶、整株会被当成相似照片，只留一两张。
- 分组靠感知哈希：同一景物稍微挪动机位就可能分不到一组，都当作单张保留。

## 开发

```bash
python -m pip install -e ".[test]"
python -m pytest
```

测试用合成照片，不需要模型、显卡和 API key。截图里的示例照片来自 [scikit-image](https://scikit-image.org)（CC0）。

## 许可

本项目的代码用 MIT 许可（见 [`LICENSE`](LICENSE)）。模型和依赖不随项目分发，各有各的许可：

| 组件 | 许可 |
|---|---|
| pyiqa（`iqa` 组件，含 TOPIQ 美学和技术质量模型） | **PolyForm Noncommercial 1.0.0，仅限非商业用途**。商用时不要装这个组件，或把 `use_aesthetic_model`、`use_tech_model` 设为 `false` |
| PyTorch、NumPy、ImageHash | BSD |
| OpenCV、requests | Apache-2.0 |
| Pillow | MIT-CMU（HPND） |
| pillow-heif（`heic` 组件） | BSD-3-Clause，附带的 libheif 是 LGPL-3.0 |

---

## English

[中文](#shotpick) | **English**

A command-line tool that helps you cull a folder of photos: it groups bursts and near-identical shots, scores them locally (sharpness, exposure, aesthetics), lets an AI pick the best of each group, and leaves the final word to you in a review page in your browser. **It never deletes anything**: kept photos go to `keep/`, the others to `review/`, and matching RAW files and sidecars (`.xmp`, `.aae`, `.dop`, `.pp3`) move along.

> Note: The CLI output and browser review page are currently in Chinese.

![Review page: similar shots side by side, with local and AI picks](docs/review.jpg)

```bash
shotpick analyze <folder> --keep 1    # 1. group and score locally; nothing leaves your computer
shotpick judge   <folder>             # 2. let a multimodal API judge each group,
                                      #    or let a coding agent do it (see .claude/skills/shotpick)
shotpick review  <folder>             # 3. confirm in the browser (side by side, synchronized 100% zoom)
shotpick apply   <folder>             # 4. move the photos (--action report previews, --action copy copies)
shotpick undo    <folder>             #    changed your mind: put everything back
```

- **Install:** Python 3.11+. Run `uv tool install "shotpick[all] @ git+https://github.com/gicsk/ShotPick"`, or clone the repository and run `python -m pip install -e "./ShotPick[all]"` in an existing environment. `uv` installs the CUDA build of PyTorch on Windows and Linux; add `--no-sources` for the smaller CPU build. Then run `shotpick models` to download the model weights (about 660 MB). Optional extras: `iqa` (aesthetic & technical quality models), `heic` (`pillow-heif`), `clip` (CLIP semantic grouping), `all` (`iqa` + `heic`).
- **Workflow options:** Step 2 is optional (skip it to review local picks directly). Add `--subfolders` to process first-level date subdirectories independently. Use `shotpick sample <folder>` to inspect a 40-photo contact sheet first, or `shotpick pending <folder>` when delegating step 2 to a coding agent such as Claude Code (see [`.claude/skills/shotpick/SKILL.md`](.claude/skills/shotpick/SKILL.md)).
- **AI providers:** Gemini, Claude, or any OpenAI-compatible API (OpenAI, Qwen, GLM, Kimi, OpenRouter, or a local Ollama). Put your key in an environment variable such as `GEMINI_API_KEY`, or in `config.local.yaml` (next to `config.yaml` in a local/editable install, or in your user config folder: `%APPDATA%\shotpick`, `~/Library/Application Support/shotpick`, `~/.config/shotpick`).
- **Privacy:** `analyze`, `review`, and `apply` run completely locally (`127.0.0.1` with a random URL token). Only `judge` (and the one-shot mode with AI enabled) uploads anything: downscaled copies (1024 px long edge; 3×3 grids for single-shot review) stripped of EXIF/GPS, together with file names, to the provider you chose.
- **Review page:** Side-by-side comparison with synchronized 100% zoom and pan, shutter/aperture/ISO/focal length metadata, clickable links to other groups referenced in the AI's reasoning, undo (`Ctrl+Z`), and auto-saved drafts that survive closing the browser.
- **Formats & limitations:** Supports JPG, PNG, WebP, HEIC (with `pillow-heif`), and folders containing only RAW files (scored from embedded previews). Tested with Nikon NEF, Panasonic RW2, and Olympus ORF (Canon CR3 falls back to file mtime and portrait previews may appear horizontal; Nikon HE/HE* compressed NEF is untested). Not suited for botanical documentation shoots where different parts of the same plant may be grouped as duplicates.
- **Status & development:** Developed and used on Windows with an NVIDIA GPU; macOS and Linux run the automated tests (`python -m pip install -e ".[test]" && python -m pytest`), and models run on CPU on macOS. Sample photos in the screenshots come from [scikit-image](https://scikit-image.org) (CC0).
- **License:** MIT for this project (see [`LICENSE`](LICENSE)). Optional scoring models and dependencies carry their own terms — in particular, **`pyiqa` (the `iqa` extra, including TOPIQ models) is licensed under PolyForm Noncommercial 1.0.0 (noncommercial use only)**. Omit `iqa` or disable `use_aesthetic_model` and `use_tech_model` for commercial use. Other dependencies: PyTorch, NumPy, ImageHash (BSD); OpenCV, requests (Apache-2.0); Pillow (MIT-CMU / HPND); `pillow-heif` (BSD-3-Clause; bundled `libheif` is LGPL-3.0).
