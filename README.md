# ShotPick

**中文** | [English](#english)

面向照片文件夹的命令行选片工具，按以下四步完成初筛：

1. 按拍摄时间与画面相似度，将连拍及相似照片自动分组；
2. 本地计算清晰度、曝光与美学/技术质量评分；
3. 借助 AI 逐组筛选（支持多模态 API 或 Claude Code 等编程 Agent，此步可选）；
4. 在浏览器审阅页中最终确认，并执行文件归类。

保留的 JPG 留在原处，对应的 RAW 移至 `keep/`；落选照片的 JPG 和 RAW 一并移至 `review/`，确认不需要后可自行删除整个文件夹。**程序不会删除任何照片**，修图附属文件（`.xmp`、`.aae`、`.dop`、`.pp3`）随所属的 JPG 或 RAW 一起处理。

![审阅页：相似照片并排，标出本地推荐和 AI 推荐](docs/review.jpg)

## 安装

需要 Python 3.11 及以上版本，安装后提供 `shotpick` 命令。

### 已有 Python 环境：可编辑安装

```bash
git clone https://github.com/gicsk/ShotPick
python -m pip install -e "./ShotPick[all]"
```

修改源码后立即生效，默认读取仓库根目录下的 `config.yaml`。若当前环境已安装所需依赖，可省略 `[all]`。

### 独立安装：使用 uv（推荐）

```bash
uv tool install "shotpick[all] @ git+https://github.com/gicsk/ShotPick"
```

`uv` 会自动创建独立环境，并在 Windows / Linux 上从 PyTorch 官方源安装 CUDA 版 PyTorch。若设备无 NVIDIA 显卡，该版本同样可用（运行时自动回退至 CPU），仅会额外下载约 2 GB、多占用约 4 GB 磁盘空间。如需更轻量的 CPU 版本，可忽略 `pyproject.toml` 中指定的 CUDA 源：

```bash
uv tool install --no-sources "shotpick[all] @ git+https://github.com/gicsk/ShotPick"
```

如不使用 `uv`，可先创建虚拟环境再通过 `pip` 安装：

```bash
pip install "shotpick[all] @ git+https://github.com/gicsk/ShotPick" --extra-index-url https://download.pytorch.org/whl/cu128
```

### 可选组件

| 组件 | 说明 |
|---|---|
| `iqa` | 美学与技术质量评估模型；未安装时仍可运行，相似组仅按清晰度与曝光排序 |
| `heic` | 支持读取 iPhone 的 HEIC / HEIF 照片 |
| `clip` | CLIP 语义分组（对应 `grouping.use_clip`，默认关闭） |
| `all` | 等价于 `iqa` + `heic` |

### 下载模型权重

首次使用前运行：

```bash
shotpick models
```

权重总计约 660 MB。

- 若无法直接访问 Hugging Face，可在 `config.local.yaml` 中将 `models.hf_endpoint` 设为镜像地址（如 `https://hf-mirror.com`）。镜像由第三方维护，且 `pyiqa` 加载权重时可能执行代码，请自行评估是否信任。
- 也可在网络通畅的设备上通过 `shotpick models --dir <目录>` 预先下载权重，再将该目录复制至下文“用户配置目录”并命名为 `models`，此后程序将完全离线加载。

## 用法

| 命令 | 说明 |
|---|---|
| `shotpick analyze <目录> --keep 1` | 第 1 步：本地分组与评分，每组默认推荐保留 1 张 |
| `shotpick judge <目录>` | 第 2 步（API）：调用多模态模型逐组评判，支持断点续跑 |
| `shotpick pending <目录>` | 第 2 步（Agent）：列出下一批待评判分组及结论写入路径 |
| `shotpick review <目录>` | 第 3 步：启动本地审阅页人工确认，点击“保存最终决定” |
| `shotpick apply <目录>` | 第 4 步：按最终决定移动照片；`--action report` 仅预览，`--action copy` 不动原件，把选中和落选的照片分别复制到 `keep/` 和 `review/` |
| `shotpick undo <目录>` | 撤销最近一次 `apply` 移动操作，还原照片及同名 RAW / 附属文件 |
| `shotpick models` | 检查并下载模型权重 |
| `shotpick sample <目录>` | 均匀抽取 40 张照片拼成预览图，快速了解目录内容 |

- 无需 AI 辅助时可直接跳过第 2 步，审阅页将默认展示本地评分推荐。
- 若目录按日期划分为一级子文件夹，可附加 `--subfolders` 参数对各子目录独立处理。
- 位于根目录且无同名 JPG 的 RAW 文件会直接参与评选（基于内嵌预览图评分）；位于 `RAW/` 子目录中且无对应 JPG 的 RAW 文件保持原地不动。
- 所有子命令均支持 `-h` 查看完整参数；未安装包时也可直接运行 `python shotpick.py <子命令> ...`。
- 省略子命令即进入单步自动模式（跳过人工审阅）：`shotpick <目录> --ai off --action move`。

### 审阅页

![和 AI 理由里提到的组并排对比](docs/compare.jpg)

- 点击照片即可切换保留或落选；点击 🔍 进入放大对比视图，支持多图同步缩放与平移，顶部显示快门、光圈、ISO 及焦距等拍摄参数。
- AI 评判理由中提及的其他组（如“与组 27 重复”）会自动生成链接，点击即可与当前组并排对比。
- 所有改动均自动保存为草稿；中途退出后重新运行 `review` 可恢复上次进度，并快速定位至上次浏览的分组。
- 点击“保存最终决定”后页面锁定；之后仍可重新运行 `review` 修改决定，包括已经执行过 `apply` 的文件夹：保存后再运行一次 `apply`，照片会按新决定重新归位（已删除的照片不再显示）。

| 快捷键 | 说明（放大对比视图） |
|---|---|
| 空格 | 悬停于照片上时打开对比视图；再次按下或按 `Esc` 关闭 |
| ← / → | 上一张 / 下一张；并排模式下切换上一组 / 下一组 |
| ↑ / ↓ | 上一组 / 下一组 |
| 1–9 | 切换对应编号照片的保留状态 |
| K | 切换当前照片的保留状态 |
| Ctrl+Z | 撤销上一步修改（审阅列表页同样有效） |
| Enter | 原图 100% / 适应窗口切换；支持滚轮缩放与拖拽平移 |
| C | 单张 / 并排视图切换 |
| R | 仅看当前组 / 与提及分组并排对比 |

### 整理后的文件夹

```text
照片文件夹/
├─ IMG_0001.JPG      保留的 JPG 等成片，留在原处
├─ keep/             保留照片的 RAW
├─ review/           落选照片的 JPG 和 RAW，确认不要后可整个删除
└─ cull_report/      评判结论、最终决定、移动记录
```

- `apply` 移动照片后会清理 `cull_report/` 中的缩略图和拼图（占绝大部分体积），再次运行 `review` 时自动重新生成；如需保留，将 `output.clean_after_apply` 设为 `false`。
- 整个 `cull_report/` 删除后不影响照片，但无法再 `undo`，重新审阅需要从 `analyze` 和 AI 评判重新开始（只有 RAW 的文件夹还要先把 `keep/` 里的 RAW 移回来）。
- 已经 `apply` 过的文件夹再运行 `analyze` 会直接跳过，以免作废选好的结果；确实要重新分析时加 `--redo`。
- 只保留修图版、不保留原图 JPG 时，RAW 仍会放入 `keep/`。

### 使用 Claude Code 等 Agent 评判

完整流程定义在 [`.claude/skills/shotpick/SKILL.md`](.claude/skills/shotpick/SKILL.md)。在仓库目录下启动 Claude Code，输入“帮我筛一下 `<目录>`”即可调用；如需在任意目录全局使用，可将 `.claude/skills/shotpick` 复制至 `~/.claude/skills/`。Agent 仅写入评判结论，不会移动任何照片。

## 配置

程序按以下优先级查找 `config.yaml`，并在每次运行开始时输出实际生效的配置路径：

1. `--config` 指定的路径；
2. 程序所在目录（源码运行或可编辑安装时即仓库根目录）；
3. 用户配置目录：Windows 为 `%APPDATA%\shotpick\`，macOS 为 `~/Library/Application Support/shotpick/`，Linux 为 `~/.config/shotpick/`；
4. 随包安装的默认配置（升级时会被覆盖，如需自定义请先复制到用户配置目录）。

请勿将 API Key 写入 `config.yaml`，推荐通过环境变量（如 `GEMINI_API_KEY`）提供，或写入 `config.local.yaml`：

- 源码运行或可编辑安装：置于 `config.yaml` 同级目录（已加入 `.gitignore`）；
- 通过 `uv tool install` 或普通 `pip install` 安装：置于上述用户配置目录（运行 `judge` 未检测到 Key 时会提示该文件的完整路径）。

```yaml
ai:
  provider: gemini
  providers:
    gemini:
      api_key: "..."
```

已内置 Gemini、Claude、OpenAI、通义千问、智谱、Kimi、OpenRouter 及本地 Ollama 的配置模板，其他 OpenAI 兼容接口可参照格式自行扩展。

## 隐私说明

- `analyze`、`review` 与 `apply` 全程在本地运行，不上传任何数据。审阅页仅监听本机 `127.0.0.1`，且访问路径包含随机令牌，其他网页无法读取。
- 仅 `judge` 以及启用 AI 的单步自动模式会向所选服务商发送数据，内容为去除 GPS 等 EXIF 信息后的缩放副本（长边 1024 px；单张复核为 3×3 拼图）及对应文件名。

## 已知局限

- 主要在 Windows + NVIDIA GPU 环境下开发与实测；macOS 与 Linux 目前仅通过自动化测试验证（macOS 上质量评估模型运行于 CPU）。
- 已实测的 RAW 格式包括尼康 NEF、松下 RW2 与奥林巴斯 ORF。佳能 CR3 目前回退使用文件修改时间作为拍摄时间，且竖拍预览可能未自动旋转；尼康 Z8 / Z9 等机型的 HE / HE* 压缩 NEF 尚未实测（其大尺寸预览为 H.265 编码，当前无法解码，可能仅能提取小尺寸 JPEG 预览）。
- 不适用于植物记录照整理：同一植株的花、叶及整体照可能被判定为相似组而过度筛减。
- 默认基于感知哈希（pHash）分组：同一景物在机位变化较大时可能无法归入同组，会被作为独立单张保留。

## 开发与测试

```bash
python -m pip install -e ".[test]"
python -m pytest
```

测试套件使用合成图像运行，无需下载模型权重、配置 GPU 或提供 API Key。文档截图中的示例照片来自 [scikit-image](https://scikit-image.org)（CC0）。

## 许可协议

本项目源代码采用 MIT 许可证（详见 [`LICENSE`](LICENSE)）。模型权重与第三方依赖不随项目分发，各自遵循原有许可协议：

| 组件 | 许可协议 |
|---|---|
| `pyiqa`（`iqa` 组件，含 TOPIQ 美学与技术质量模型） | **PolyForm Noncommercial 1.0.0（仅限非商业用途）**。商业用途请勿安装该组件，或将 `use_aesthetic_model`、`use_tech_model` 设为 `false` |
| PyTorch、NumPy、ImageHash | BSD |
| OpenCV、requests | Apache-2.0 |
| Pillow | MIT-CMU（HPND） |
| `pillow-heif`（`heic` 组件） | BSD-3-Clause（附带的 `libheif` 为 LGPL-3.0） |

---

## English

[中文](#shotpick) | **English**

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
