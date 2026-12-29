#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
shotpick.py —— 相似照片分组 + 本地评分 + AI 评判 + 人工终审
==============================================================

分步流程(推荐: 本地初筛 -> AI 评判 -> 人来决定):
  1. analyze  分组(EXIF 拍摄时间 + 感知哈希) + 本地评分(清晰度 / 曝光 / 美学模型),
              生成缩略图、每组带编号的对比拼图和 cull_report/manifest.json
  2. 评判, 二选一(结果都存在 cull_report/ 下, 可中断续跑):
       agent : Claude Code / Antigravity 等按 SKILL.md 用 pending 领取任务、看拼图,
               把结论写进 cull_report/ai_batches/*.json
       judge : 调用 config.yaml 里配置的多模态 API(Gemini / Claude / OpenAI 兼容 ...)
  3. review   在浏览器里对照本地推荐、AI 推荐和理由, 点选后保存最终决定
  4. apply    按最终决定整理文件夹: 保留的 JPG 留在原处, 它们的 RAW 进 keep/; 落选的 JPG 和 RAW 都进 review/;
              undo 可以放回原处

一步到位(不经人工审阅, 即原来的用法):
  python shotpick.py D:/Photos/2025-12-30 --keep 1 --action move

子文件夹(--subfolders, 除 models 和一步到位模式外都支持):
  默认只处理文件夹根目录里的照片。加 --subfolders 时, 根目录(有照片时)和每个一级子文件夹(如按天分的
  2020.8.12、2020.8.13-14)各算一个独立的文件夹, 各有各的 cull_report/keep/review; 更深的子文件夹不处理。

原图+修图版本组:
  EXIF 拍摄时间和相机相同、文件名只差修图尾巴(DSCF4879 / DSCF4879-2)或亚秒也相同的几张, 是同一张照片的
  不同版本, 单独成组: 不交给 AI, 默认全部保留, 由用户在审阅页决定留哪几张。

安全性:
  - 只有 apply 和一步到位模式(action=copy/move)会动照片, 绝不删除照片, 移动过的可以用 undo 撤销
  - apply 之后改了主意: 重新 review、保存、再 apply 一次, 照片会按新的决定重新归位, 不用先 undo
  - RAW 在照片同目录或 RAW/ 子目录中按同名配对; RAW/ 子目录里没有对应 JPG 的 RAW 原地不动
  - 根目录里没有同名 JPG 的 RAW(只拍了 RAW)直接参与评选, 用 RAW 内嵌的预览图打分, 不需要先转 JPG

依赖:
  必装:  pip install pillow imagehash opencv-python-headless numpy pyyaml requests
  可选:  pip install pyiqa torch            # 美学模型评分(默认 topiq_iaa)
         pip install pillow-heif            # 读取 iPhone 的 HEIC 照片
         pip install transformers torch     # CLIP 语义分组(同景但角度差异大时)

配置: 程序旁边的 config.yaml(可随程序分发) + config.local.yaml(本机私有, 放 API key, 不要分发)

安装成命令(见 README.md 和 pyproject.toml): pip install -e . 之后, 下面的 python shotpick.py 都可以写成 shotpick

用法:
  python shotpick.py models                               # 检查/下载模型权重(首次使用或打包前)
  python shotpick.py sample  D:/Photos/2025-12-30        # 抽几十张拼成一张图, 先看看里面有什么
  python shotpick.py analyze D:/Photos/2025-12-30 --keep 1
  python shotpick.py pending D:/Photos/2025-12-30        # agent 用: 列出下一批待评判的组
  python shotpick.py judge   D:/Photos/2025-12-30        # 或者用 API 评判
  python shotpick.py review  D:/Photos/2025-12-30        # 浏览器里人工终审
  python shotpick.py apply   D:/Photos/2025-12-30 --action move
  python shotpick.py analyze "D:/Photos/2025-08 trip" --subfolders   # 按天分的子文件夹
"""

import argparse
import base64
import csv
import errno
import io
import json
import math
import os
import re
import shutil
import struct
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

__version__ = "0.4.0"

try:
    import cv2
except ImportError:
    sys.exit("缺少 opencv, 请先: pip install opencv-python-headless")

try:
    from PIL import Image, ImageCms, ImageDraw, ImageFont, ImageOps, TiffImagePlugin
    import imagehash
except ImportError:
    sys.exit("缺少 pillow / imagehash, 请先: pip install pillow imagehash")

try:  # iPhone 默认的 HEIC/HEIF; 装了 pillow-heif 才能读, 没装时这类文件会在分析时单独提示
    import pillow_heif
    pillow_heif.register_heif_opener()
    HEIF_OK = True
except Exception:
    HEIF_OK = False

# Pillow 默认拒绝打开约 1.79 亿像素以上的图片(防恶意图片), 手机的 2 亿像素照片会因此"无法读取"; 这里只处理自己的照片
Image.MAX_IMAGE_PIXELS = 500_000_000

# Windows 下重定向/管道输出默认用本地编码(GBK), 统一为 UTF-8 防止乱码
for _stream in (sys.stdout, sys.stderr):
    if _stream and hasattr(_stream, "reconfigure"):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

# ---------------------------------------------------------------------------
# 默认配置(可被 config.yaml 覆盖, 再被命令行参数覆盖)
# ---------------------------------------------------------------------------
DEFAULT_CONFIG = {
    "grouping": {
        "time_gap_seconds": 120,     # 相邻两张间隔超过此秒数则强制分组
        "phash_size": 8,             # pHash 边长(8 -> 64bit)
        "phash_threshold": 20,       # 汉明距离 <= 此值视为相似(0~64, 越小越严格)
        "use_clip": False,           # 是否启用 CLIP 语义相似度(需 transformers+torch)
        "clip_threshold": 0.88,      # CLIP 余弦相似度 >= 此值视为同景
        "join_rule": "majority",     # majority=与组内多数照片相似才加入 / any=像任意一张就加入(容易串组)
        "frame_crop": True,          # 计算相似度前裁掉四周的大片黑框(车窗框等), 只比较框内景物
        "frame_dark_level": 40,      # 亮度低于此值(0~255)的像素视为黑框
        "frame_dark_ratio": 0.75,    # 某一行/列中黑色像素占比超过此值, 视为黑框的一部分
        "frame_max_texture": 4.0,    # 黑框区域的平均纹理上限; 车窗框约 1~3, 暗处树林约 5 以上
        # 夜景、舞台、暗处打光的展品也有大片平滑的黑色, 要再看窗框边缘: 真窗框是一条又直又硬的明暗分界,
        # 框内是白天的景物。边缘亮度差 = 分界线内外各 4 像素(按 320 像素宽计)的亮度差, 沿整条边取中位数。
        "frame_edge_step": 25,       # 亮度差达到此值的边才算"硬边"
        "frame_inner_dark_max": 0.45,  # 只有两条硬边时, 框内黑色像素占比不能超过此值(夜景常在 0.5 以上)
        "frame_solo_edge_step": 50,  # 只有一条硬边时: 亮度差要达到此值, 且框内几乎没有黑色(见下一项)
        "frame_solo_inner_dark": 0.12,
    },
    "scoring": {
        "weights": {"sharpness": 0.45, "aesthetic": 0.40, "exposure": 0.15},
        # 组内比较: 与组内最好的那张相比, 差距 <= tol 视为打平, >= sat 视为明显更差, 中间线性过渡。
        # sharpness / aesthetic 按相对差值(比例), exposure 按曝光扣分的绝对差值。
        "tolerance": {
            "sharpness": {"tol": 0.10, "sat": 0.50},
            "aesthetic": {"tol": 0.03, "sat": 0.12},
            "exposure": {"tol": 0.05, "sat": 0.30},
        },
        "use_aesthetic_model": True,     # 需要 pyiqa+torch, 不可用时自动降级
        "aesthetic_metric": "topiq_iaa", # pyiqa 中"越高越好"的美学模型: topiq_iaa / laion_aes / nima ...
        "aesthetic_long_edge": 1024,     # 送入美学/技术质量模型的缩略图长边
        "analysis_long_edge": 1200,      # 计算清晰度/曝光前统一缩放的长边(保证组内可比)
    },
    # 单张照片的绝对质量检查: 清晰度、曝光、技术质量只看黑框内; 结果只用来"标出疑似问题", 不会自动删除
    "quality": {
        "use_tech_model": True,          # 需要 pyiqa+torch, 不可用时只做曝光检查
        "tech_metric": "topiq_nr",       # pyiqa 无参考技术质量模型(模糊/噪点/雾化), 0~1, 越高越好
        "tech_flag_below": 0.45,         # 技术质量低于此值 => 疑似问题
        "dark_flag_mean": 35,            # 窗内平均亮度(0~255)低于此值 => 严重欠曝
        "bright_flag_clip": 0.25,        # 窗内完全死白(>=254)的像素占比高于此值 => 大面积高光溢出
    },
    "selection": {
        "keep_per_group": 2,             # 每组保留张数
    },
    "ai": {
        "mode": "all",                   # off / ambiguous(仅评判难分组) / all(所有需要取舍的组)
        "ambiguous_margin": 0.15,        # 保留线上下两张的本地分差 < 此值 => 视为难分
        "min_group_size_for_ai": 4,      # 组内张数 >= 此值也视为需要评判
        "review_singles": True,          # 单张照片也交给 AI 复核(默认保留, 只挑出有硬伤的)
        "image_long_edge": 1024,         # 发送给 AI 的图片长边
        "jpeg_quality": 82,
        "max_retries": 2,
        "requests_per_minute": 9,        # AI 请求限速(次/分钟), 0=不限速; Gemini 免费档为 10 RPM
        "max_consecutive_failures": 10,  # 连续多少组调用失败后放弃 AI 评判(0=不放弃), 便于排查问题
        "provider": "gemini",            # 使用 providers 中的哪一个
        "providers": {
            # type: anthropic / openai_compatible / gemini
            "anthropic": {
                "type": "anthropic",
                "base_url": "https://api.anthropic.com",
                "model": "claude-opus-5-6",
                "api_key_env": "ANTHROPIC_API_KEY",
            },
            "openai": {
                "type": "openai_compatible",
                "base_url": "https://api.openai.com/v1",
                "model": "gpt-6.1-terra",
                "api_key_env": "OPENAI_API_KEY",
            },
            "qwen": {  # 阿里云百炼 DashScope 的 OpenAI 兼容模式
                "type": "openai_compatible",
                "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
                "model": "qwen3.7-plus",
                "api_key_env": "DASHSCOPE_API_KEY",
            },
            "glm": {   # 智谱开放平台
                "type": "openai_compatible",
                "base_url": "https://open.bigmodel.cn/api/paas/v4",
                "model": "glm-4.6v",
                "api_key_env": "ZHIPU_API_KEY",
            },
            "moonshot": {
                "type": "openai_compatible",
                "base_url": "https://api.moonshot.cn/v1",
                "model": "kimi-k3.1-pro",
                "api_key_env": "MOONSHOT_API_KEY",
            },
            "openrouter": {  # 一个 key 转接多家模型
                "type": "openai_compatible",
                "base_url": "https://openrouter.ai/api/v1",
                "model": "google/gemini-helium",
                "api_key_env": "OPENROUTER_API_KEY",
            },
            "ollama": {  # 本地推理, 无需 key(填 NONE)
                "type": "openai_compatible",
                "base_url": "http://127.0.0.1:11434/v1",
                "model": "qwen2.5vl:7b",
                "api_key_env": "NONE",
            },
            "gemini": {
                "type": "gemini",
                "base_url": "https://generativelanguage.googleapis.com/v1beta",
                "model": "gemini-3-flash-preview",
                "api_key_env": "GEMINI_API_KEY",
            },
        },
    },
    "review": {
        "thumb_long_edge": 800,      # 审阅页缩略图长边
        "sheet_tile_edge": 768,      # 对比拼图中每张照片的长边
        "max_sheet_photos": 9,       # 每组最多把本地排名前几张放进拼图交给 AI 评判
        "singles_per_sheet": 9,      # 单张复核时每页拼几张(3x3)
    },
    "models": {
        "hf_endpoint": "",           # 需要下载权重时用的 Hugging Face 地址; 空 = 官方
    },
    "output": {
        "action": "report",          # 一步到位模式下的处理方式: report / copy / move
        "keep_dir": "keep",
        "review_dir": "review",
        "report_dir": "cull_report",
        "pair_raw": True,            # 是否连带处理同名 RAW
        "clean_after_apply": True,   # apply 移动照片后, 删掉 cull_report 里的缩略图和拼图(需要时会重新生成)
        "raw_subdirs": ["", "RAW", "raw"],  # 在这些子目录中查找同名 RAW
        "raw_extensions": [".rw2", ".arw", ".cr2", ".cr3", ".nef",
                           ".dng", ".orf", ".raf", ".pef", ".srw"],
        "sidecar_extensions": [".xmp", ".aae", ".dop", ".pp3"],  # 修图记录, 跟着同名照片/RAW 一起移动
    },
}

JPEG_EXTS = {".jpg", ".jpeg", ".png", ".webp"}   # 浏览器能直接显示的格式
HEIF_EXTS = {".heic", ".heif"}                   # 需要 pillow-heif; 浏览器显示不了, 审阅页由本地服务转成 JPEG
IMAGE_EXTS = JPEG_EXTS | (HEIF_EXTS if HEIF_OK else set())  # Pillow 能直接解码的(其余的按 RAW 取内嵌预览)
SYSTEM_FILES = {"desktop.ini", "thumbs.db", ".ds_store"}

CONFIG_FILE = "config.yaml"
LOCAL_CONFIG = "config.local.yaml"     # 本机私有配置(API key 等), 覆盖 config.yaml, 不随程序分发
MANIFEST = "manifest.json"
AI_FILE = "ai_decisions.json"          # judge 子命令(API)写入
BATCH_DIR = "ai_batches"               # agent 写入, 每批一个新文件
FINAL_FILE = "final_decisions.json"    # review 页保存的最终决定
DRAFT_FILE = "review_draft.json"       # 审阅到一半还没保存的选择, 下次打开审阅页时接着用
MOVES_PREFIX = "moves_"                # 每次 apply --action move 实际移动了哪些文件, undo 用
SUMMARY_FILE = "summary.md"            # agent 评判完后写的选片说明
REVIEW_HTML = "review.html"
FINAL_LABEL = "人工终审"


# ---------------------------------------------------------------------------
# 数据结构
# ---------------------------------------------------------------------------
@dataclass
class Photo:
    path: Path
    dt: datetime
    phash: Optional["imagehash.ImageHash"] = None
    clip_emb: Optional[np.ndarray] = None
    crop: Optional[Tuple[float, float, float, float]] = None  # 黑框内区域 (x0, y0, x1, y1), 0~1 比例
    sharpness: float = 0.0
    exposure_penalty: float = 0.0
    aesthetic: Optional[float] = None
    tech_quality: Optional[float] = None
    flags: List[str] = field(default_factory=list)  # 疑似问题, 如 "技术质量低" / "严重欠曝"
    local_score: float = 0.0
    local_rank: int = 0              # 组内本地排名, 同时也是拼图/AI 使用的编号
    local_keep: Optional[bool] = None  # 本地推荐; None 时按"排名在每组保留张数以内"
    shot: str = ""                   # 拍摄标识(EXIF 拍摄时间+亚秒+相机), 用来认出原图和修图版; 只在分析时用
    near: bool = False               # 版本组里附带的"旁边几乎一样、但不是同一张"的照片(多半是没修图的另一张连拍)
    final_keep: bool = False


@dataclass
class Group:
    gid: int
    photos: List[Photo] = field(default_factory=list)
    ambiguous: bool = False          # 本地评分分不出高下
    needs_judgment: bool = False     # 需要 AI 评判
    sheet: str = ""                  # 对比拼图或单张复核页(相对 report_dir)
    versions: bool = False           # 同一张照片的原图和修图版: 不交给 AI, 默认全部保留, 由用户在审阅页决定

    @property
    def single(self) -> bool:
        return len(self.photos) == 1

    def ranked(self) -> List[Photo]:
        return sorted(self.photos, key=lambda p: p.local_rank)


# ---------------------------------------------------------------------------
# 工具函数
# ---------------------------------------------------------------------------
def app_dir() -> Path:
    """程序所在目录。打包成 exe 后 __file__ 指向解包出来的 _internal 或临时目录, 要用 exe 所在目录。"""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent


COMMAND_NAME = "shotpick"  # pip/uv 安装后生成的命令(pyproject.toml 的 [project.scripts])


def _installed_command() -> bool:
    """是否通过安装生成的 shotpick 命令运行(pip/uv 的启动器会把 sys.argv[0] 设成去掉 .exe 的命令路径)。"""
    argv0 = Path(sys.argv[0]) if sys.argv and sys.argv[0] else Path()
    return argv0.stem.lower() == COMMAND_NAME and argv0.suffix.lower() in ("", ".exe")


def self_cmd() -> str:
    """提示用户运行时用的命令前缀: 打包后就是 exe; 装成命令后是 shotpick(不在 PATH 上时写全路径);
    否则写全当前 Python 和本脚本的路径(PATH 里的 python 可能是另一个没装依赖的环境)。"""
    def q(p) -> str:
        s = str(p)
        return f'"{s}"' if " " in s else s
    if getattr(sys, "frozen", False):
        return q(Path(sys.executable).resolve())
    if _installed_command():
        argv0 = Path(sys.argv[0])
        if shutil.which(argv0.stem):
            return argv0.stem
        return q(argv0.with_suffix(".exe") if sys.platform == "win32" else argv0)
    return f"{q(Path(sys.executable).resolve())} {q(Path(__file__).resolve())}"


def user_config_dir() -> Path:
    """装成命令(非可编辑安装)后放个人配置的目录。"""
    if sys.platform == "win32":
        base = Path(os.environ.get("APPDATA") or Path.home() / "AppData" / "Roaming")
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Application Support"
    else:
        base = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")
    return base / COMMAND_NAME


def bundled_config() -> Optional[Path]:
    """pip/uv 安装时随程序装进 <环境>/share/shotpick/ 的默认 config.yaml(pyproject.toml 的 data-files)。
    只读: 升级时会被覆盖, 要改就复制到个人配置目录。"""
    import site
    for base in (sys.prefix, getattr(site, "USER_BASE", None)):
        if base and (Path(base) / "share" / COMMAND_NAME / CONFIG_FILE).is_file():
            return Path(base) / "share" / COMMAND_NAME / CONFIG_FILE
    return None


def find_config() -> Tuple[Optional[Path], Path]:
    """没有 --config 时找配置, 返回 (config.yaml 或 None, 放 config.local.yaml 的目录)。依次找:
    1. 程序旁边: 源码目录 / 可编辑安装(pip install -e) / exe 旁边
    2. 个人配置目录(Windows: %APPDATA%\\shotpick)
    3. 随程序安装的默认配置(这时 config.local.yaml 放在个人配置目录)"""
    for d in (app_dir(), user_config_dir()):
        if (d / CONFIG_FILE).is_file():
            return d / CONFIG_FILE, d
    return bundled_config(), user_config_dir()


def load_config(path: Optional[str], local_dir: Optional[Path] = None) -> dict:
    """内置默认值 <- config.yaml <- config.local.yaml(本机私有, 放 API key)。
    config.local.yaml 默认在 config.yaml 同目录; path 为 None 时在程序旁边; local_dir 可另行指定。"""
    cfg = json.loads(json.dumps(DEFAULT_CONFIG))  # 深拷贝
    files = []
    if path:
        if not Path(path).is_file():
            sys.exit(f"配置文件不存在: {path}")
        files.append(Path(path))
    if local_dir is None:
        local_dir = Path(path).resolve().parent if path else app_dir()
    local = Path(local_dir) / LOCAL_CONFIG
    if local.is_file():
        files.append(local)
    if files:
        try:
            import yaml
        except ImportError:
            sys.exit("读取 config.yaml 需要 pyyaml: pip install pyyaml")
    for f in files:
        try:
            data = yaml.safe_load(f.read_text(encoding="utf-8-sig")) or {}
        except (yaml.YAMLError, UnicodeDecodeError) as e:
            sys.exit(f"配置文件有语法错误(缩进要用空格, 文件要存成 UTF-8): {f}\n  {e}")
        if not isinstance(data, dict):
            sys.exit(f"配置文件内容不对(应为\"名称: 值\"的形式): {f}")
        _deep_merge(cfg, data)
    for key in ("keep_dir", "review_dir"):
        d = Path(str(cfg["output"][key] or ""))
        if not d.parts or d.anchor or ".." in d.parts:
            sys.exit(f"配置里的 output.{key} 要写成照片文件夹里的子文件夹名(现在是 {cfg['output'][key]!r}): "
                     "几个文件夹共用同一个位置时, 同名的照片会互相混淆")
    if local.is_file():
        print(f"      + 本机私有配置: {local}")
    cfg["local_config"] = str(local)
    return cfg


def _deep_merge(base: dict, extra: dict):
    for k, v in extra.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _deep_merge(base[k], v)
        elif v is None and isinstance(base.get(k), dict):
            pass  # 小节里的项全被注释掉了(如只剩 "review:"), 沿用默认值
        else:
            base[k] = v


def is_local_keep(p: Photo, keep_n: int) -> bool:
    return p.local_keep if p.local_keep is not None else p.local_rank <= keep_n


def _read_json(path: Path) -> Optional[dict]:
    try:
        # utf-8-sig: Windows PowerShell 的 Out-File -Encoding utf8 会在开头加 BOM, agent 写的结论文件常这样
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except Exception:
        return None


def _write_json(path: Path, data):
    """先写临时文件再改名: 写到一半被中断(Ctrl+C、断电)时, 原来的内容还在。"""
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    try:
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
        for delay in (0.05, 0.2, 0.5, 1.0, None):
            try:
                os.replace(tmp, path)
                break
            except PermissionError:  # Windows 上目标可能正被杀毒软件或 OneDrive 短暂占用
                if delay is None:
                    raise
                time.sleep(delay)
    finally:
        tmp.unlink(missing_ok=True)


def read_exif(path: Path) -> Tuple[datetime, str]:
    """返回 (拍摄时间, 拍摄标识)。拍摄时间读不到时退回文件修改时间, 此时拍摄标识为空。
    拍摄标识 = EXIF 原始拍摄时间 + 亚秒 + 相机厂商/型号; 修图软件导出的副本会原样保留这些信息,
    用来认出"同一张照片的原图和修图版"。"""
    def text(v) -> str:
        return str(v or "").replace("\x00", "").strip()

    def parse(exif) -> Optional[Tuple[datetime, str]]:
        sub = {}
        try:
            # DateTimeOriginal / SubSecTimeOriginal 在 Exif 子 IFD(0x8769)中, 顶层 getexif() 读不到
            sub = exif.get_ifd(0x8769)
        except Exception:
            pass
        original = text(sub.get(36867))
        raw = original or text(exif.get(306))  # 兜底: IFD0 的 DateTime
        if not raw:
            return None
        subsec = text(sub.get(37521))
        camera = f"{text(exif.get(271))} {text(exif.get(272))}".strip()
        dt = datetime.strptime(raw[:19], "%Y:%m:%d %H:%M:%S")
        return dt, (f"{original}|{subsec}|{camera}" if original else "")

    def sources():
        if path.suffix.lower() in IMAGE_EXTS:
            with Image.open(path) as im:
                yield im.getexif()
            return
        data = path.read_bytes()
        tdata = _tiff_bytes(data)
        if tdata[:4] in (b"II*\x00", b"MM\x00*"):  # NEF/ARW/ORF/RW2 等: 直接读 TIFF 目录(Pillow 打不开 RW2 的图像, 但能读它的 EXIF)
            exif = Image.Exif()
            exif.load(b"Exif\x00\x00" + tdata)
            yield exif
        jpeg = _largest_jpeg_by_scan(data)       # RAF 等: 内嵌预览图自带完整的 EXIF
        if jpeg:
            with Image.open(io.BytesIO(jpeg)) as im:
                yield im.getexif()
    try:
        for exif in sources():
            try:
                found = parse(exif)
            except Exception:
                found = None
            if found:
                return found
    except Exception:
        pass
    return datetime.fromtimestamp(path.stat().st_mtime), ""


def exif_datetime(path: Path) -> datetime:
    """读取 EXIF 拍摄时间, 失败则退回文件修改时间。"""
    return read_exif(path)[0]


def _ext_set(ocfg: dict, key: str) -> set:
    return {str(e).lower() for e in ocfg.get(key) or ()}


def is_raw(path: Path, ocfg: dict) -> bool:
    return path.suffix.lower() in _ext_set(ocfg, "raw_extensions")


def list_photos(root: Path, ocfg: dict) -> List[Path]:
    """根目录的 JPG/PNG/HEIC, 加上根目录里没有同名 JPG 的 RAW(只拍了 RAW 的照片)。"""
    files = [p for p in root.iterdir() if p.is_file()]
    jpgs = [p for p in files if p.suffix.lower() in IMAGE_EXTS]
    stems = {p.stem.lower() for p in jpgs}
    raws = [p for p in files if is_raw(p, ocfg) and p.stem.lower() not in stems]
    return sorted(jpgs + raws)


def _child_dirs(folder: Path, ocfg: dict) -> List[Path]:
    """一级子文件夹, 不含程序自己的 keep/ review/ cull_report/、RAW/ 和隐藏/系统文件夹。"""
    skip = {str(ocfg[k]).lower() for k in ("keep_dir", "review_dir", "report_dir")}
    skip |= {str(s).lower() for s in ocfg["raw_subdirs"] if s}
    try:
        return [d for d in sorted(folder.iterdir(), key=lambda x: x.name.lower())
                if d.is_dir() and d.name.lower() not in skip and not d.name.startswith((".", "$"))]
    except OSError:
        return []


def photo_subdirs(folder: Path, ocfg: dict) -> List[Tuple[Path, int]]:
    """直接含有照片的一级子文件夹及其照片张数。"""
    out = []
    for d in _child_dirs(folder, ocfg):
        try:
            n = len(list_photos(d, ocfg))
        except OSError:
            continue
        if n:
            out.append((d, n))
    return out


def describe_subdirs(subs: List[Tuple[Path, int]], limit: int = 8) -> str:
    text = "、".join(f"{d.name}({n} 张)" for d, n in subs[:limit])
    return text + (f" 等 {len(subs)} 个" if len(subs) > limit else "")


def subfolder_targets(root: Path, cfg: dict, need_manifest: bool) -> List[Path]:
    """--subfolders 要处理的文件夹: 根目录(若有照片/已分析) + 各个一级子文件夹, 各自独立分析、各有各的 cull_report。
    need_manifest: 只要已经分析过的(pending/judge/review/apply); 否则只要根目录里直接有照片的(sample/analyze)。"""
    ocfg = cfg["output"]

    def ok(d: Path) -> bool:
        if need_manifest:
            return (d / ocfg["report_dir"] / MANIFEST).is_file()
        try:
            return bool(list_photos(d, ocfg))
        except OSError:
            return False
    return [d for d in [root] + _child_dirs(root, ocfg) if ok(d)]


def unmanaged_files(root: Path, ocfg: dict, photo_names) -> List[Path]:
    """根目录里不参与评选、也不会被 apply 处理的文件(视频、没装 pillow-heif 时的 HEIC、坏文件、.aae/.xmp 等),
    不含系统文件和跟随同名照片一起处理的 RAW。photo_names: 参与评选的文件名。"""
    names = {n.lower() for n in photo_names}
    stems = {Path(n).stem.lower() for n in names}
    sidecars = _ext_set(ocfg, "sidecar_extensions")
    out = []
    for f in sorted(root.iterdir()):
        low = f.name.lower()
        if not f.is_file() or low in names or low in SYSTEM_FILES:
            continue
        if ocfg["pair_raw"] and is_raw(f, ocfg) and f.stem.lower() in stems:
            continue
        if f.suffix.lower() in sidecars and (f.stem.lower() in stems or f.stem.lower() in names or (
                ocfg["pair_raw"] and is_raw(Path(f.stem), ocfg) and Path(f.stem).stem.lower() in stems)):
            continue
        out.append(f)
    return out


def describe_files(files: List[Path]) -> str:
    """少于 6 个时列出文件名, 否则按扩展名计数。"""
    if len(files) <= 5:
        return "、".join(f.name for f in files)
    counts: Dict[str, int] = {}
    for f in files:
        ext = f.suffix.lower() or "(无扩展名)"
        counts[ext] = counts.get(ext, 0) + 1
    return " / ".join(f"{ext} {n} 个" for ext, n in sorted(counts.items(), key=lambda kv: -kv[1]))


def report_unmanaged(files: List[Path], what: str):
    """what 里用 {n} 代表文件个数。"""
    if not files:
        return
    print(f"      {what.format(n=len(files))}: {describe_files(files)}")
    if not HEIF_OK and any(f.suffix.lower() in HEIF_EXTS for f in files):
        print("      (HEIC 是 iPhone 的照片格式, 装上 pillow-heif 后就能参与评选: pip install pillow-heif)")


def _tiff_bytes(data: bytes) -> bytes:
    """ORF(IIRO/IIRS/MMOR)、RW2(IIU) 是改了魔数的 TIFF, 换成标准魔数后 Pillow 就能读 IFD 和 EXIF。"""
    if data[:4] in (b"IIRO", b"IIRS", b"IIU\x00"):
        return b"II*\x00" + data[4:]
    if data[:4] == b"MMOR":
        return b"MM\x00*" + data[4:]
    return data


def _largest_jpeg_by_scan(data: bytes) -> Optional[bytes]:
    """找不到 IFD 标记的预览时(ORF 的预览藏在 MakerNote 里), 扫描 JPEG 起始标记, 取像素最多的一张。
    有的 ORF 里有只有文件头、数据不完整的"假"预览, 所以要按 1/8 尺寸实际解码一次确认能读。"""
    best = None
    for m in re.finditer(rb"\xff\xd8\xff", data):
        try:
            with Image.open(io.BytesIO(data[m.start():])) as j:
                n = j.width * j.height
                j.draft("RGB", (max(1, j.width // 8), max(1, j.height // 8)))
                j.load()
        except Exception:
            continue
        if best is None or n > best[1]:
            best = (m.start(), n)
    return data[best[0]:] if best else None


def _ifd0_value(data: bytes, tag: int, fmt: str) -> Optional[int]:
    """直接读 TIFF 类文件 IFD0 里的一个标记, 用于 Pillow 打不开的 RAW(如 RW2)。fmt: H=短整数, I=长整数。"""
    try:
        order = {b"II": "<", b"MM": ">"}.get(data[:2])
        if order is None:
            return None
        off = struct.unpack(order + "I", data[4:8])[0]
        count = struct.unpack(order + "H", data[off:off + 2])[0]
        for i in range(count):
            entry = off + 2 + 12 * i
            if struct.unpack(order + "H", data[entry:entry + 2])[0] == tag:
                return struct.unpack(order + fmt, data[entry + 8:entry + 8 + struct.calcsize(fmt)])[0]
    except struct.error:
        pass
    return None


def _raw_embedded_jpeg(path: Path) -> Tuple[Optional[bytes], Optional[int]]:
    """取 RAW 内嵌的最大一张 JPEG 预览和 RAW 记录的方向。NEF/DNG/ARW 等都是 TIFF 结构,
    预览图在 IFD0 或 SubIFD 里, 用 JPEGInterchangeFormat(0x201)/长度(0x202) 标出;
    没有这两个标记的(如 ORF)退回扫描。"""
    data = path.read_bytes()
    tdata = _tiff_bytes(data)
    try:
        im = Image.open(io.BytesIO(tdata))
    except Exception:
        # Pillow 认不出的结构(如松下 RW2): 直接扫描内嵌 JPEG, 方向从文件头读
        return _largest_jpeg_by_scan(data), _ifd0_value(data, 274, "H")
    with im:
        orient = im.getexif().get(274, 1)
        ifds = [im.tag_v2]
        for off in im.tag_v2.get(330) or ():
            fp = io.BytesIO(tdata)
            fp.seek(off)
            sub = TiffImagePlugin.ImageFileDirectory_v2(ifh=tdata[:8])
            sub.load(fp)
            ifds.append(sub)
    best = None
    for ifd in ifds:
        start, length = ifd.get(0x201), ifd.get(0x202)
        if start and length and (best is None or length > best[1]):
            best = (start, length)
    if best is None:
        return _largest_jpeg_by_scan(data), orient
    return data[best[0]:best[0] + best[1]], orient


_TRANSPOSE = {2: Image.Transpose.FLIP_LEFT_RIGHT, 3: Image.Transpose.ROTATE_180,
              4: Image.Transpose.FLIP_TOP_BOTTOM, 5: Image.Transpose.TRANSPOSE,
              6: Image.Transpose.ROTATE_270, 7: Image.Transpose.TRANSVERSE,
              8: Image.Transpose.ROTATE_90}


def _to_srgb(img: Image.Image, icc: Optional[bytes]) -> Image.Image:
    """按照片自带的色彩配置换算成 sRGB。iPhone 的照片是 Display P3, 有的相机设成 Adobe RGB; 生成的缩略图、拼图和
    大图都不带色彩配置, 不换算颜色会发灰。"""
    if not icc:
        return img
    try:
        src = ImageCms.ImageCmsProfile(io.BytesIO(icc))
        if "srgb" in ImageCms.getProfileDescription(src).lower():
            return img
        return ImageCms.profileToProfile(img, src, ImageCms.createProfile("sRGB"), outputMode="RGB")
    except Exception:  # 配置损坏, 或不是 RGB 的配置(如 CMYK)
        return img


def load_preview(path: Path, long_edge: int) -> Optional[Image.Image]:
    """读取长边不超过 long_edge 的 sRGB 预览图, 并按 EXIF 方向转正。
    JPEG 在解码阶段直接按 1/2、1/4、1/8 降采样, 比完整解码 2000 万像素原图快得多。
    RAW 用内嵌的 JPEG 预览(相机生成, 通常是全尺寸), 方向以 RAW 里记录的为准。"""
    try:
        raw_orient = None
        src = path
        if path.suffix.lower() not in IMAGE_EXTS:
            jpeg, raw_orient = _raw_embedded_jpeg(path)
            if jpeg is None:
                return None
            src = io.BytesIO(jpeg)
        with Image.open(src) as im:
            icc = im.info.get("icc_profile")
            scale = long_edge / max(im.size)
            if scale < 1:
                im.draft("RGB", (math.ceil(im.width * scale), math.ceil(im.height * scale)))
            if raw_orient is not None and not im.getexif().get(274):
                img = im.convert("RGB")
                if raw_orient in _TRANSPOSE:
                    img = img.transpose(_TRANSPOSE[raw_orient])
            else:
                img = ImageOps.exif_transpose(im).convert("RGB")
        img.thumbnail((long_edge, long_edge), Image.LANCZOS)
        return _to_srgb(img, icc)
    except Exception:
        return None


def thumb_name(path: Path) -> str:
    return f"{path.name}.jpg"


def ensure_thumbs(groups: List["Group"], rep_dir: Path, rcfg: dict):
    """apply 之后缩略图会被清掉, 用户也可能自己删了; 再用到时按照片重新生成。"""
    d = rep_dir / "thumbs"
    todo = [p.path for g in groups for p in g.photos if p.path.is_file() and not (d / thumb_name(p.path)).is_file()]
    if not todo:
        return
    if len(todo) > 50:
        print(f"      重新生成 {len(todo)} 张缩略图 ...")
    d.mkdir(exist_ok=True)

    def make(path: Path):
        img = load_preview(path, rcfg["thumb_long_edge"])
        if img is not None:
            tmp = d / (thumb_name(path) + ".tmp")  # 写完再改名, 中断时不会留下残缺的缩略图
            img.save(tmp, "JPEG", quality=85)
            os.replace(tmp, d / thumb_name(path))
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(make, todo))


def exposure_text(sub) -> str:
    """拍摄参数, 如 "1/320 s · f/5.6 · ISO 100 · 35 mm"; 没有记录的项省略。sub: EXIF 的 Exif 子目录。"""
    def num(tag: int) -> float:
        v = sub.get(tag)
        if isinstance(v, (tuple, list)) and v:
            v = v[0]
        try:
            v = float(v)
        except (TypeError, ValueError, ZeroDivisionError):
            return 0
        return v if 0 < v < 1e7 else 0  # 手动镜头的光圈和焦距常记成 0 或 0/0

    t, f, iso, mm, mm35 = (num(tag) for tag in (33434, 33437, 34855, 37386, 41989))
    out = []
    if t:
        out.append(f"1/{round(1 / t)} s" if t < 0.3 else f"{round(t, 1):g} s")
    if f:
        out.append(f"f/{round(f, 1):g}")
    if iso:
        out.append(f"ISO {iso:.0f}")
    if mm:
        out.append(f"{mm:.0f} mm" + (f"(等效 {mm35:.0f} mm)" if mm35 and abs(mm35 - mm) >= 1 else ""))
    return " · ".join(out)


def image_info(path: Path) -> Tuple[Optional[Tuple[int, int]], str]:
    """只读文件开头, 不解码像素, 返回 ((宽, 高), 拍摄参数)。宽高按 EXIF 方向转正; RAW 的宽高为 None。"""
    size, shot = None, ""
    try:
        if path.suffix.lower() in IMAGE_EXTS:
            with Image.open(path) as im:
                exif = im.getexif()
                size = im.size[::-1] if exif.get(274, 1) in (5, 6, 7, 8) else im.size
                shot = exposure_text(exif.get_ifd(0x8769))
        else:
            with open(path, "rb") as fh:
                head = _tiff_bytes(fh.read(1 << 16))
                off = _ifd0_value(head, 0x8769, "I")
                if off:  # 只读 Exif 子目录, 不用读完几十 MB
                    sub = TiffImagePlugin.ImageFileDirectory_v2(ifh=head[:8])
                    fh.seek(off)
                    sub.load(fh)
                    shot = exposure_text(sub)
    except Exception:
        pass
    return size, shot


def detect_frame(img: Image.Image, gcfg: dict) -> Optional[Tuple[float, float, float, float]]:
    """检测画面四周的大片黑框(隔着车窗拍时的窗框等), 返回框内区域 (x0, y0, x1, y1), 取值为 0~1 的比例。
    只有至少两条边有黑框、且裁掉的面积在合理范围内时才算数, 以免把夜空、暗水面之类误当成黑框。"""
    small = img.convert("L")
    small.thumbnail((320, 320))
    gray = cv2.GaussianBlur(np.asarray(small), (5, 5), 0)
    dark = gray < gcfg["frame_dark_level"]
    h, w = dark.shape
    ratio = gcfg["frame_dark_ratio"]
    x0, x1, y0, y1 = 0, w, 0, h

    def trim(profile: np.ndarray) -> Tuple[int, int]:
        keep = np.nonzero(profile <= ratio)[0]
        return (int(keep[0]), int(keep[-1]) + 1) if len(keep) else (0, 0)

    for _ in range(2):  # 先裁列再裁行, 重复一次, 窗口很窄时行方向的黑色占比才降得下来
        a, b = trim(dark[y0:y1, x0:x1].mean(axis=0))
        x0, x1 = x0 + a, x0 + b
        if x1 <= x0:
            return None
        a, b = trim(dark[y0:y1, x0:x1].mean(axis=1))
        y0, y1 = y0 + a, y0 + b
        if y1 <= y0:
            return None

    min_w, min_h = 0.02 * w, 0.02 * h
    sides = sum([x0 > min_w, w - x1 > min_w, y0 > min_h, h - y1 > min_h])
    kept = (x1 - x0) * (y1 - y0) / (w * h)
    if sides < 2 or not 0.10 <= kept <= 0.85:
        return None
    # 窗框是平滑的纯黑; 外围若有明显纹理, 多半是树林、暗处景物, 不当作黑框
    outside = np.ones_like(dark)
    outside[y0:y1, x0:x1] = False
    texture = np.abs(cv2.Laplacian(gray.astype(np.float64), cv2.CV_64F))[outside].mean()
    if texture > gcfg["frame_max_texture"]:
        return None
    # 夜空、暗处背景也是平滑的黑色, 但它和画面之间是渐变或零散的灯光, 不是窗框那样的硬边;
    # 夜景里框内也还有大片黑色。车窗、门窗格子框内是白天的景物, 至少两条边是硬边。
    steps = _frame_edge_steps(gray, (x0, y0, x1, y1))
    hard = sum(1 for v in steps if v >= gcfg["frame_edge_step"])
    inner_dark = float(dark[y0:y1, x0:x1].mean())
    if not (hard >= 3
            or (hard >= 2 and inner_dark <= gcfg["frame_inner_dark_max"])
            or (steps and max(steps) >= gcfg["frame_solo_edge_step"]
                and inner_dark <= gcfg["frame_solo_inner_dark"])):
        return None
    # 再向内收 4%, 去掉窗框的圆角和边缘反光
    dx, dy = 0.04 * (x1 - x0), 0.04 * (y1 - y0)
    return ((x0 + dx) / w, (y0 + dy) / h, (x1 - dx) / w, (y1 - dy) / h)


def _frame_edge_steps(gray: np.ndarray, box: Tuple[int, int, int, int], band: int = 4, off: int = 1) -> List[float]:
    """被裁掉的每条边: 分界线内侧 band 像素宽的一条与外侧一条的亮度差(逐行/逐列相减后取中位数)。
    窗框边缘上下(左右)一路都是"里亮外暗", 中位数很大; 夜空与灯光、暗处与打光主体之间只有局部亮暗, 中位数很小。"""
    h, w = gray.shape
    x0, y0, x1, y1 = box
    g = gray.astype(np.float32)
    mw, mh = 0.02 * w, 0.02 * h
    out: List[float] = []
    if x0 > mw and x0 - off - band >= 0:
        out.append(float(np.median(g[y0:y1, x0 + off:x0 + off + band].mean(axis=1)
                                   - g[y0:y1, x0 - off - band:x0 - off].mean(axis=1))))
    if w - x1 > mw and x1 + off + band <= w:
        out.append(float(np.median(g[y0:y1, x1 - off - band:x1 - off].mean(axis=1)
                                   - g[y0:y1, x1 + off:x1 + off + band].mean(axis=1))))
    if y0 > mh and y0 - off - band >= 0:
        out.append(float(np.median(g[y0 + off:y0 + off + band, x0:x1].mean(axis=0)
                                   - g[y0 - off - band:y0 - off, x0:x1].mean(axis=0))))
    if h - y1 > mh and y1 + off + band <= h:
        out.append(float(np.median(g[y1 - off - band:y1 - off, x0:x1].mean(axis=0)
                                   - g[y1 + off:y1 + off + band, x0:x1].mean(axis=0))))
    return out


def crop_to(img: Image.Image, crop: Optional[Tuple[float, float, float, float]]) -> Image.Image:
    if not crop:
        return img
    w, h = img.size
    return img.crop((round(crop[0] * w), round(crop[1] * h), round(crop[2] * w), round(crop[3] * h)))


def _resized(img: Image.Image, long_edge: int) -> Image.Image:
    out = img.copy()
    out.thumbnail((long_edge, long_edge), Image.LANCZOS)
    return out


# ---------------------------------------------------------------------------
# 分析: 读取预览 -> 评分 -> 分组 -> 组内排名 -> 拼图 -> manifest
# ---------------------------------------------------------------------------
def models_dirs() -> List[Path]:
    """会自动使用的离线权重文件夹(models), 按优先级。"""
    return [app_dir() / "models", user_config_dir() / "models"]


def setup_model_env(cfg: dict):
    """必须在导入 torch / pyiqa / open_clip / transformers 之前调用, 它们在导入时读取这些环境变量。
    - 程序旁边有 models 文件夹时, 权重都放在里面(TORCH_HOME / HF_HOME), 便于打包或拷到别的电脑
    - 需要下载时用 models.hf_endpoint(默认留空即官方 huggingface.co, 可按需配置镜像)
    已经手动设置过的环境变量优先。"""
    for mdir in models_dirs():  # 程序旁边优先, 其次个人配置目录(装成命令后"程序旁边"是 site-packages)
        if mdir.is_dir():
            os.environ.setdefault("TORCH_HOME", str(mdir / "torch"))
            os.environ.setdefault("HF_HOME", str(mdir / "huggingface"))
            break
    endpoint = str((cfg.get("models") or {}).get("hf_endpoint") or "").strip()
    if endpoint:
        os.environ.setdefault("HF_ENDPOINT", endpoint.rstrip("/"))


def torch_hub_dir() -> Path:
    return Path(os.environ.get("TORCH_HOME") or Path.home() / ".cache" / "torch") / "hub"


def hf_hub_dir() -> Path:
    if os.environ.get("HF_HUB_CACHE"):
        return Path(os.environ["HF_HUB_CACHE"])
    return Path(os.environ.get("HF_HOME") or Path.home() / ".cache" / "huggingface") / "hub"


def hf_prefer_offline(repo: str, marker: str) -> bool:
    """本机已缓存 repo(snapshots 里有 marker 文件和权重)时设 HF_HUB_OFFLINE=1: 加载时不再联网核对版本,
    断网或连不上 Hugging Face 时也不会卡住。必须在导入 huggingface_hub 之前调用。返回是否已缓存。"""
    snaps = hf_hub_dir() / f"models--{repo.replace('/', '--')}" / "snapshots"
    # 要看到权重才算: 配置文件先下完, 权重下到一半中断的, 还得继续联网下载
    cached = snaps.is_dir() and any((d / marker).exists() and any(
        f.suffix in (".safetensors", ".bin", ".pt") for f in d.iterdir()) for d in snaps.iterdir())
    if cached:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        const = sys.modules.get("huggingface_hub.constants")  # 已经导入过的话, 环境变量不再生效, 直接改开关
        if const is not None and os.environ["HF_HUB_OFFLINE"] == "1":
            const.HF_HUB_OFFLINE = True
    return cached


def create_iqa_metric(name: str, device: str):
    """pyiqa.create_metric 的包装:
    - 显式导入 topiq 的网络定义: pyiqa 按类名动态导入, 找不到时去目录里找 *_arch.py 源文件;
      打包成 exe 后没有源文件, 会报 KeyError: CFANet(PyInstaller 也看不出要带上这个模块)
    - topiq(CFANet) 的完整权重里已经包含骨干网络, 不再另外下载骨干的 ImageNet 预训练权重
      (swin 348 MB 在 GitHub、resnet50 98 MB 在 Hugging Face, 国内常下不动), 加载结果完全一样,
      而且有缓存时整个加载过程不联网
    这两处用到了 pyiqa 的内部结构(在 0.1.16 上验证过); 新版对不上时自动退回原样加载, 只是会多下载骨干权重。"""
    import pyiqa
    try:
        import pyiqa.archs.topiq_arch as topiq
        from pyiqa.default_model_configs import DEFAULT_CONFIGS
        cfanet = (DEFAULT_CONFIGS.get(name, {}).get("metric_opts", {}).get("type") == "CFANet"
                  and hasattr(topiq, "create_swin"))
    except ImportError:
        topiq, cfanet = None, False

    def create():
        if not cfanet:
            return pyiqa.create_metric(name, device=device)
        orig = topiq.create_swin
        topiq.create_swin = lambda n, **kw: orig(n, **dict(kw, pretrained=False))
        try:
            return pyiqa.create_metric(name, device=device, backbone_pretrain=False)
        except TypeError:  # 新版 pyiqa 不认 backbone_pretrain 参数
            topiq.create_swin = orig
            return pyiqa.create_metric(name, device=device)
        finally:
            topiq.create_swin = orig

    try:
        return create()
    except KeyError as e:  # 其它模型在打包环境里同样找不到网络定义: 把 pyiqa 的网络模块全部导入一遍再试
        if "registry" not in str(e):
            raise
        import importlib
        import pkgutil
        import pyiqa.archs
        for m in pkgutil.iter_modules(pyiqa.archs.__path__):
            if m.name.endswith("_arch"):
                try:
                    importlib.import_module(f"pyiqa.archs.{m.name}")
                except Exception:
                    pass
        return create()


def load_iqa_metric(name: str, device: str, tries: int = 3):
    """create_iqa_metric + 失败重试: 首次使用要下载权重, 经代理下载时偶尔会断(实测出现过 SSL EOF)。
    torch 先下到临时文件, 成功才改名, 中断不会留下半截权重。"""
    for i in range(tries):
        try:
            return create_iqa_metric(name, device)
        except ImportError:
            raise
        except Exception as e:
            if i == tries - 1:
                raise
            print(f"    {name} 第 {i + 1} 次加载失败({type(e).__name__}: {str(e)[:100]}), 3 秒后重试 ...")
            time.sleep(3)


def make_aesthetic_scorer(cfg: dict):
    """返回 (打分函数, 模型名); 不可用时返回 (None, None)。打分函数输入 PIL 缩略图。"""
    scfg = cfg["scoring"]
    if not scfg["use_aesthetic_model"]:
        return None, None
    return make_iqa_scorer(scfg["aesthetic_metric"], "美学模型", "仅用清晰度+曝光")


_SCORERS: Dict[str, tuple] = {}  # --subfolders 连着分析好几个文件夹时, 模型只加载一次


def make_iqa_scorer(name: str, what: str, fallback: str):
    """加载 pyiqa 模型, 返回 (打分函数, 模型名); 不可用时返回 (None, None)。打分函数输入 PIL 缩略图。"""
    if name in _SCORERS:
        return _SCORERS[name]
    _SCORERS[name] = _load_iqa_scorer(name, what, fallback)
    return _SCORERS[name]


def _load_iqa_scorer(name: str, what: str, fallback: str):
    import warnings
    warnings.filterwarnings("ignore")
    try:
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
        metric = load_iqa_metric(name, device)
    except ImportError as e:  # 没装 pyiqa/torch, 或打包时漏带了它们依赖的模块
        print(f"  ! 缺少模块 {e.name or 'pyiqa/torch'}(pip install pyiqa torch), 跳过{what}, {fallback}")
        return None, None
    except Exception as e:
        print(f"  ! {what} {name} 加载失败({type(e).__name__}: {str(e)[:160]})")
        print(f"    本次{fallback}; 首次使用需联网下载权重, 可先运行: {self_cmd()} models")
        return None, None
    print(f"      {what}已加载: {name} ({device})")
    warned = []

    def scorer(img: Image.Image) -> Optional[float]:
        try:
            arr = np.asarray(img, dtype=np.float32) / 255.0
            tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
            with torch.no_grad():
                return float(metric(tensor).item())
        except Exception as e:  # 最常见的是显存不够; 只提示一次, 分析结束时再报有几张没打上分
            if not warned:
                warned.append(True)
                print(f"  ! {what}打分失败({type(e).__name__}: {str(e)[:160]})")
            return None
    return scorer, name


def _measure_quality(ph: Photo, region: Image.Image, long_edge: int, qcfg: dict):
    """region 是黑框内的画面(没有黑框时就是整张), 窗框不参与清晰度和曝光计算。"""
    gray = np.asarray(_resized(region, long_edge).convert("L"))
    # 清晰度: Laplacian 方差; 先轻微高斯模糊, 避免高 ISO 噪点被当成"清晰"
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    ph.sharpness = float(cv2.Laplacian(blurred, cv2.CV_64F).var())
    # 曝光: 死黑/死白占比 + 均值偏离中灰的程度
    clip_low = float((gray < 8).mean())
    clip_high = float((gray > 247).mean())
    mean = float(gray.mean())
    ph.exposure_penalty = clip_low * 2.0 + clip_high * 3.0 + abs(mean - 118.0) / 118.0 * 0.5
    if mean < qcfg["dark_flag_mean"]:
        ph.flags.append("严重欠曝")
    # 雪景大多停在 248~253, 细节还在; 只有 >=254 才是真正没有细节的死白
    if float((gray >= 254).mean()) > qcfg["bright_flag_clip"]:
        ph.flags.append("大面积高光溢出")


def analyze_photos(root: Path, cfg: dict, rep_dir: Path) -> Tuple[List[Photo], Optional[str], List[str]]:
    """每张照片只解码一次: 同一张预览图用于 pHash、清晰度/曝光、美学评分和缩略图。
    返回 (照片, 美学模型名, 配置要用却没加载成功的模型)。"""
    files = list_photos(root, cfg["output"])
    if not files:
        sys.exit(f"目录中未找到 JPG/PNG/HEIC/RAW 照片: {root}")
    n_raw = sum(is_raw(p, cfg["output"]) for p in files)
    if n_raw:
        print(f"      其中 {n_raw} 张只有 RAW, 使用 RAW 内嵌的预览图评分")
    report_unmanaged(unmanaged_files(root, cfg["output"], [p.name for p in files]),
                     "另有 {n} 个文件不参与评选(apply 时也不会动它们)")
    scfg, gcfg, rcfg, qcfg = cfg["scoring"], cfg["grouping"], cfg["review"], cfg["quality"]
    tech_scorer = None
    print(f"[分析] 扫描到 {len(files)} 张照片, 计算拍摄时间 / 感知哈希 / 清晰度 / 曝光 / 美学 / 技术质量 ...")
    aes_scorer, aes_name = make_aesthetic_scorer(cfg)
    if qcfg["use_tech_model"]:
        tech_scorer, _ = make_iqa_scorer(qcfg["tech_metric"], "技术质量模型", "只检查曝光")
    load_edge = max(scfg["analysis_long_edge"], scfg["aesthetic_long_edge"], rcfg["thumb_long_edge"])
    thumbs_dir = rep_dir / "thumbs"

    photos: List[Photo] = []
    t0 = time.time()
    for i, path in enumerate(files, 1):
        preview = load_preview(path, load_edge)
        if preview is None:
            print(f"  ! 跳过无法读取的文件 {path.name}")
            continue
        dt, shot = read_exif(path)
        ph = Photo(path=path, dt=dt, shot=shot)
        if gcfg["frame_crop"]:
            ph.crop = detect_frame(preview, gcfg)
        region = crop_to(preview, ph.crop)
        ph.phash = imagehash.phash(region, hash_size=gcfg["phash_size"])
        _measure_quality(ph, region, scfg["analysis_long_edge"], qcfg)
        if aes_scorer:  # 美学看整张(窗框本身也是构图的一部分)
            ph.aesthetic = aes_scorer(_resized(preview, scfg["aesthetic_long_edge"]))
        if tech_scorer:  # 技术质量只看窗内
            ph.tech_quality = tech_scorer(_resized(region, scfg["aesthetic_long_edge"]))
            if ph.tech_quality is not None and ph.tech_quality < qcfg["tech_flag_below"]:
                ph.flags.insert(0, "技术质量低")
        _resized(preview, rcfg["thumb_long_edge"]).save(
            thumbs_dir / thumb_name(path), "JPEG", quality=85)
        photos.append(ph)
        if i % 25 == 0 or i == len(files):
            print(f"      {i}/{len(files)}  ({time.time() - t0:.0f}s)")

    if gcfg["use_clip"]:
        _compute_clip(photos)
    missing = []
    for what, wanted, scorer, attr in (
            ("美学模型", scfg["use_aesthetic_model"], aes_scorer, "aesthetic"),
            ("技术质量模型", qcfg["use_tech_model"], tech_scorer, "tech_quality")):
        if not wanted:
            continue
        failed = sum(getattr(p, attr) is None for p in photos)
        if scorer is None or (photos and failed == len(photos)):
            missing.append(what)
        elif failed:
            print(f"  ! 有 {failed} 张照片{what}没打上分")
    return photos, aes_name, missing


def _compute_clip(photos: List[Photo]):
    """可选: CLIP 语义向量, 用于同景但机位/角度差异较大的照片。"""
    hf_prefer_offline("openai/clip-vit-base-patch32", "config.json")
    try:
        import torch
        from transformers import CLIPModel, CLIPProcessor
    except ImportError:
        print("  ! 未安装 transformers/torch, 跳过 CLIP, 仅用 pHash 分组")
        return
    print("  加载 CLIP 模型 (openai/clip-vit-base-patch32) ...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(device).eval()
    proc = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    with torch.no_grad():
        for ph in photos:
            img = load_preview(ph.path, 448)
            if img is None:
                continue
            inputs = proc(images=img, return_tensors="pt").to(device)
            emb = model.get_image_features(**inputs)[0].cpu().numpy()
            ph.clip_emb = emb / (np.linalg.norm(emb) + 1e-9)


def _pair_similar(p: Photo, m: Photo, gcfg: dict) -> bool:
    if p.phash is not None and m.phash is not None:
        if (p.phash - m.phash) <= gcfg["phash_threshold"]:
            return True
    if p.clip_emb is not None and m.clip_emb is not None:
        if float(np.dot(p.clip_emb, m.clip_emb)) >= gcfg["clip_threshold"]:
            return True
    return False


def _is_similar(p: Photo, members: List[Photo], gcfg: dict) -> bool:
    """any: 像组里任意一张就加入(一张接一张地漂移, 容易把不同场景串成一组);
    majority: 要与组里过半数的照片相似才加入。"""
    hits = sum(1 for m in members if _pair_similar(p, m, gcfg))
    if gcfg.get("join_rule", "majority") == "any":
        return hits > 0
    return hits * 2 > len(members)


# 修图软件导出副本时常在文件名后加的尾巴: -2、_1、 (1)、-edit、_edited、-编辑、 copy、-副本 ...
# 只认 1~2 位数字, 以免把 IMG_1234 的 _1234 当成尾巴
_VERSION_TAIL = re.compile(
    r"(?:[\s_\-–—]+(?:\d{1,2}|edit(?:ed)?|编辑|修图|修改|副本|copy|lr|ps|hdr|v\d{1,2})|\s*[(（]\d{1,2}[)）])+$",
    re.IGNORECASE)


def version_base(stem: str) -> str:
    return (_VERSION_TAIL.sub("", stem) or stem).lower()


def split_versions(photos: List[Photo]) -> Tuple[List[List[Photo]], List[Photo]]:
    """找出"同一张照片的原图和修图版", 返回 (各个版本组, 其余照片)。
    条件: EXIF 原始拍摄时间和相机完全相同, 且满足其一: 去掉修图尾巴后文件名相同(DSCF4879 / DSCF4879-2),
    或者亚秒也相同且不为 0; 两张都有亚秒而且不同的不算。只看拍摄时间不够: 连拍一秒好几张, 时间和相机都一样。"""
    by_shot: Dict[str, List[Photo]] = {}
    for p in photos:
        if p.shot:
            by_shot.setdefault(p.shot.split("|")[0] + "|" + p.shot.split("|")[2], []).append(p)
    families: List[List[Photo]] = []
    taken = set()
    for ps in by_shot.values():
        if len(ps) < 2:
            continue
        parent = list(range(len(ps)))

        def find(a: int) -> int:
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a
        for i in range(len(ps)):
            for j in range(i + 1, len(ps)):
                si, sj = ps[i].shot.split("|")[1], ps[j].shot.split("|")[1]
                same_name = version_base(ps[i].path.stem) == version_base(ps[j].path.stem)
                same_subsec = bool(si) and si == sj and si.strip("0") != ""
                other_shot = bool(si) and bool(sj) and si != sj  # 亚秒不同 = 两次快门(手机连拍也叫 _1、_2)
                if same_subsec or (same_name and not other_shot):
                    parent[find(i)] = find(j)
        comps: Dict[int, List[Photo]] = {}
        for i, p in enumerate(ps):
            comps.setdefault(find(i), []).append(p)
        for c in comps.values():
            if len(c) > 1:
                families.append(c)
                taken.update(id(p) for p in c)
    return families, [p for p in photos if id(p) not in taken]


def version_group(ps: List[Photo]) -> Group:
    """原图排在前面(文件名就是"本名"的那张), 修图版按文件名, 附带的相近照片排最后; 本地推荐全部保留, 不交给 AI。"""
    ps = sorted(ps, key=lambda p: (p.near, p.near and p.dt,
                                   p.path.stem.lower() != version_base(p.path.stem), p.path.name.lower()))
    for k, p in enumerate(ps, 1):
        p.local_rank, p.local_score, p.local_keep = k, 1.0, True
    return Group(gid=0, photos=ps, versions=True)


def attach_near_versions(groups: List[Group], vgroups: List[Group], gcfg: dict):
    """版本组先单独拿出来分组, 旁边那张没修图、几乎一样的连拍就落成了单张, 没和它放在一起比较。
    这里把这样的单张并进版本组(标为"相近"), 一起交给用户在审阅页决定。条件和相似分组一样:
    与版本组里某一张的拍摄间隔不超过 time_gap_seconds, 感知哈希距离不超过 phash_threshold。
    只并单张; 并进来后原来的单张组变空, 由调用方去掉。"""
    if not vgroups:
        return
    for g in groups:
        if not g.single or g.versions:
            continue
        p = g.photos[0]
        best, best_d = None, None
        for v in vgroups:
            for m in v.photos:
                if m.near or p.phash is None or m.phash is None:
                    continue
                if abs((p.dt - m.dt).total_seconds()) > gcfg["time_gap_seconds"]:
                    continue
                d = p.phash - m.phash
                if d <= gcfg["phash_threshold"] and (best_d is None or d < best_d):
                    best, best_d = v, d
        if best is not None:
            p.near = True
            best.photos.append(p)
            g.photos = []
    for i, v in enumerate(vgroups):
        if any(p.near for p in v.photos):
            vgroups[i].photos = version_group(v.photos).photos


def build_groups(photos: List[Photo], cfg: dict) -> List[Group]:
    gcfg = cfg["grouping"]
    photos = sorted(photos, key=lambda x: x.dt)
    groups: List[Group] = []
    cur: List[Photo] = []
    for p in photos:
        if cur:
            gap_ok = (p.dt - cur[-1].dt).total_seconds() <= gcfg["time_gap_seconds"]
            if gap_ok and _is_similar(p, cur, gcfg):
                cur.append(p)
                continue
            groups.append(Group(gid=len(groups) + 1, photos=cur))
        cur = [p]
    if cur:
        groups.append(Group(gid=len(groups) + 1, photos=cur))
    return groups


def _tier_scores(vals: List[float], tol: float, sat: float,
                 relative: bool = True, higher_better: bool = True) -> List[float]:
    """以组内最好的一张为基准打 0~1 分: 差距 <= tol 记 1(打平), >= sat 记 0(明显更差), 中间线性。
    这样连拍之间 1% 级别的噪声差异不会被放大成 0 分和 1 分。"""
    best = max(vals) if higher_better else min(vals)
    span = max(sat - tol, 1e-9)
    out = []
    for v in vals:
        gap = (best - v) if higher_better else (v - best)
        if relative:
            gap = gap / abs(best) if abs(best) > 1e-9 else 0.0
        out.append(1.0 - min(max((gap - tol) / span, 0.0), 1.0))
    return out


def rank_group(g: Group, scfg: dict):
    ps = g.photos
    if len(ps) == 1:
        ps[0].local_score, ps[0].local_rank = 1.0, 1
        return
    tcfg = scfg["tolerance"]
    parts = {
        "sharpness": _tier_scores([p.sharpness for p in ps], **tcfg["sharpness"]),
        "exposure": _tier_scores([p.exposure_penalty for p in ps], **tcfg["exposure"],
                                 relative=False, higher_better=False),
    }
    if all(p.aesthetic is not None for p in ps):
        parts["aesthetic"] = _tier_scores([p.aesthetic for p in ps], **tcfg["aesthetic"])
    weights = scfg["weights"]
    total_w = sum(weights[k] for k in parts) or 1.0
    for i, p in enumerate(ps):
        p.local_score = sum(weights[k] * parts[k][i] for k in parts) / total_w
    order = sorted(ps, key=lambda x: (-x.local_score, -x.sharpness, -(x.aesthetic or 0.0)))
    for rank, p in enumerate(order, 1):
        p.local_rank = rank


def flag_groups(groups: List[Group], keep_n: int, judge_mode: str, acfg: dict):
    for g in groups:
        r = g.ranked()
        if g.single:  # 单张复核: 不需要取舍, 但要检查有没有硬伤
            g.needs_judgment = bool(acfg.get("review_singles")) and judge_mode != "off"
            continue
        if len(r) <= keep_n:
            continue  # 不需要取舍
        gap = r[keep_n - 1].local_score - r[keep_n].local_score
        g.ambiguous = gap < acfg["ambiguous_margin"]
        if judge_mode == "all":
            g.needs_judgment = True
        elif judge_mode == "ambiguous":
            g.needs_judgment = g.ambiguous or len(r) >= acfg["min_group_size_for_ai"]


def _font(size: int):
    for name in ("msyh.ttc", "msyhbd.ttc", "simhei.ttf",                                   # Windows
                 "PingFang.ttc", "Hiragino Sans GB.ttc", "STHeiti Medium.ttc",            # macOS
                 "NotoSansCJK-Regular.ttc", "NotoSansCJKsc-Regular.otf", "wqy-microhei.ttc", "wqy-zenhei.ttc",  # Linux
                 "arial.ttf", "DejaVuSans.ttf"):                                          # 没有中文字体时
        try:
            return ImageFont.truetype(name, size)
        except Exception:
            continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def make_sheet(g: Group, rep_dir: Path, rcfg: dict) -> str:
    """把一组候选照片拼成一张带编号的对比图, 供 AI 一眼比较。编号 = 本地排名。"""
    cands = g.ranked()[: rcfg["max_sheet_photos"]]
    tile = rcfg["sheet_tile_edge"]
    imgs = []
    for p in cands:
        try:
            im = Image.open(rep_dir / "thumbs" / thumb_name(p.path)).convert("RGB")
        except Exception:
            im = Image.new("RGB", (tile, tile * 3 // 4), (90, 90, 90))
        im.thumbnail((tile, tile), Image.LANCZOS)
        imgs.append(im)
    cols = 1 if len(imgs) == 1 else (2 if len(imgs) <= 4 else 3)
    rows = math.ceil(len(imgs) / cols)
    cw, ch = max(i.width for i in imgs), max(i.height for i in imgs)
    pad, label_h = 12, 44
    sheet = Image.new("RGB", (cols * cw + (cols + 1) * pad,
                              rows * (ch + label_h) + (rows + 1) * pad), (24, 24, 24))
    draw = ImageDraw.Draw(sheet)
    f_num, f_txt = _font(44), _font(26)
    for idx, (p, im) in enumerate(zip(cands, imgs)):
        r, c = divmod(idx, cols)
        x0, y0 = pad + c * (cw + pad), pad + r * (ch + label_h + pad)
        ix, iy = x0 + (cw - im.width) // 2, y0 + (ch - im.height) // 2
        sheet.paste(im, (ix, iy))
        draw.rectangle([ix, iy, ix + 64, iy + 60], fill=(200, 30, 30))
        try:
            draw.text((ix + 32, iy + 30), str(p.local_rank), fill="white", font=f_num, anchor="mm")
        except Exception:
            draw.text((ix + 16, iy + 8), str(p.local_rank), fill="white", font=f_num)
        _draw_caption(draw, x0 + 4, y0 + ch + 8, f"{p.local_rank}. {p.path.name}", p, f_txt)
    out = rep_dir / "sheets" / f"group_{g.gid:04d}.jpg"
    sheet.save(out, "JPEG", quality=88)
    return f"sheets/{out.name}"


def _draw_caption(draw, x: int, y: int, text: str, p: Photo, font):
    """图下方的说明文字; 有疑似问题时在后面用橙色标出。"""
    draw.text((x, y), text, fill=(235, 235, 235), font=font)
    if p.flags:
        w = draw.textlength(text + "  ", font=font)
        draw.text((x + w, y), "※" + "/".join(p.flags), fill=(255, 160, 40), font=font)  # 雅黑里没有 ⚠


def make_singles_sheets(singles: List[Group], rep_dir: Path, rcfg: dict):
    """单张复核页: 每页 3x3, 左上角标组号。写入每个单张组的 g.sheet。"""
    per = rcfg["singles_per_sheet"]
    for page, start in enumerate(range(0, len(singles), per), 1):
        chunk = singles[start:start + per]
        for g in chunk:
            g.sheet = f"sheets/singles_{page:03d}.jpg"
        _singles_sheet(chunk, rep_dir, rcfg)


def _singles_sheet(chunk: List[Group], rep_dir: Path, rcfg: dict):
    """画一页单张复核页, 存到这些组共同的 g.sheet。"""
    tile = rcfg["sheet_tile_edge"] * 2 // 3
    cols = 3
    f_num, f_txt = _font(36), _font(22)
    imgs = []
    for g in chunk:
        try:
            im = Image.open(rep_dir / "thumbs" / thumb_name(g.photos[0].path)).convert("RGB")
        except Exception:
            im = Image.new("RGB", (tile, tile * 3 // 4), (90, 90, 90))
        im.thumbnail((tile, tile), Image.LANCZOS)
        imgs.append(im)
    rows = math.ceil(len(imgs) / cols)
    pad, label_h = 10, 38
    cw, ch = tile, max(i.height for i in imgs)
    sheet = Image.new("RGB", (cols * cw + (cols + 1) * pad,
                              rows * (ch + label_h) + (rows + 1) * pad), (24, 24, 24))
    draw = ImageDraw.Draw(sheet)
    for idx, (g, im) in enumerate(zip(chunk, imgs)):
        r, c = divmod(idx, cols)
        x0, y0 = pad + c * (cw + pad), pad + r * (ch + label_h + pad)
        ix, iy = x0 + (cw - im.width) // 2, y0 + (ch - im.height) // 2
        sheet.paste(im, (ix, iy))
        label = str(g.gid)
        bw = int(draw.textlength(label, font=f_num)) + 20
        draw.rectangle([ix, iy, ix + bw, iy + 48], fill=(30, 90, 200))
        draw.text((ix + 10, iy + 2), label, fill="white", font=f_num)
        _draw_caption(draw, x0 + 2, y0 + ch + 6, f"组{g.gid} {g.photos[0].path.stem}",
                      g.photos[0], f_txt)
    sheet.save(rep_dir / chunk[0].sheet, "JPEG", quality=88)


def present(g: Group) -> Group:
    """只含照片还在的部分(用户可能删掉了 review/ 或其中几张)。组内编号不变。"""
    return replace(g, photos=[p for p in g.photos if p.path.exists()])


def to_judge(groups: List[Group], keep_n: int) -> List[Group]:
    """需要评判、而且还有得挑的组。照片删掉一些以后, 剩下的不超过保留张数就不用再评判了。"""
    out = []
    for g in groups:
        left = present(g)
        if g.needs_judgment and left.photos and (len(left.photos) == len(g.photos) or len(left.photos) > keep_n):
            out.append(left)
    return out


def ensure_sheets(todo: List[Group], groups: List[Group], rep_dir: Path, rcfg: dict):
    """评判要用的拼图被清掉时重新生成。groups: 全部的组, 单张复核页要按原来的页拼。"""
    for name in sorted({g.sheet for g in todo if g.sheet and not (rep_dir / g.sheet).is_file()}):
        page = [g for g in groups if g.sheet == name]
        ensure_thumbs(page, rep_dir, rcfg)
        (rep_dir / "sheets").mkdir(exist_ok=True)
        if page[0].single:
            _singles_sheet(page, rep_dir, rcfg)
        else:
            make_sheet(present(page[0]), rep_dir, rcfg)


def rmdir_if_empty(d: Path):
    """删掉空文件夹; 不空、不存在或删不掉时不管它。"""
    try:
        if not any(d.iterdir()):
            if sys.platform == "win32":
                os.chmod(d, 0o777)  # OneDrive 里的文件夹带只读属性, 不去掉就删不了
            d.rmdir()
    except OSError:
        pass


def clean_report_images(rep_dir: Path):
    """删掉缩略图、拼图和审阅页(都能重新生成, 占 cull_report 的绝大部分); 结论、决定和移动记录都留着。"""
    files = [f for sub in ("thumbs", "sheets") if (rep_dir / sub).is_dir()
             for f in (rep_dir / sub).iterdir() if f.suffix.lower() in (".jpg", ".tmp")]
    size = 0
    for f in files + [rep_dir / REVIEW_HTML]:
        try:
            n = f.stat().st_size
            f.unlink()
            size += n
        except OSError:  # 没有这个文件, 或正被 OneDrive 等占用
            pass
    for sub in ("thumbs", "sheets"):
        rmdir_if_empty(rep_dir / sub)
    if size:
        print(f"      已清理 {rep_dir.name} 里的缩略图和拼图({size / 1e6:.0f} MB); 以后再 review 会自动重新生成")


def archive_previous(rep_dir: Path):
    """重新分析后组号会变, 旧的 AI/最终决定不再适用, 移到归档目录(不删除)。"""
    names = (AI_FILE, FINAL_FILE, DRAFT_FILE, BATCH_DIR, SUMMARY_FILE)
    if any((rep_dir / n).exists() for n in names):
        arc = _archive(rep_dir, names + (MANIFEST,))  # 结论里的组号要对着当时的 manifest 才看得懂
        print(f"      旧的 AI 结论 / 最终决定已移到 {arc.name}/ (重新分析后需要重新评判)")


def _archive(rep_dir: Path, names) -> Optional[Path]:
    existing = [rep_dir / n for n in names if (rep_dir / n).exists()]
    if not existing:
        return None
    arc = rep_dir / f"archive_{datetime.now():%Y%m%d_%H%M%S}"
    while arc.exists():  # 一秒内归档两次
        arc = arc.with_name(arc.name + "_")
    arc.mkdir()
    for p in existing:
        shutil.move(str(p), str(arc / p.name))
    return arc


def save_manifest(root: Path, rep_dir: Path, groups: List[Group], keep_n: int,
                  judge_mode: str, aes_name: Optional[str]) -> dict:
    data = {
        "tool": "shotpick",
        "version": 2,
        "root": str(root),
        "created": datetime.now().isoformat(timespec="seconds"),
        "keep_per_group": keep_n,
        "judge_mode": judge_mode,
        "aesthetic_metric": aes_name,
        "groups": [{
            "gid": g.gid,
            "ambiguous": g.ambiguous,
            "needs_judgment": g.needs_judgment,
            "sheet": g.sheet,
            "versions": g.versions,
            "photos": [{
                "label": p.local_rank,
                "file": p.path.name,
                "time": p.dt.strftime("%Y-%m-%d %H:%M:%S"),
                "sharpness": round(p.sharpness, 1),
                "exposure_penalty": round(p.exposure_penalty, 3),
                "aesthetic": None if p.aesthetic is None else round(p.aesthetic, 3),
                "tech_quality": None if p.tech_quality is None else round(p.tech_quality, 3),
                "flags": p.flags,
                "local_score": round(p.local_score, 3),
                "local_keep": is_local_keep(p, keep_n),
                "near": p.near,
                "thumb": f"thumbs/{thumb_name(p.path)}",
                "crop": None if p.crop is None else [round(v, 4) for v in p.crop],
            } for p in g.ranked()],
        } for g in groups],
    }
    _write_json(rep_dir / MANIFEST, data)
    return data


def photo_dirs(root: Path, ocfg: dict) -> List[Path]:
    """照片可能在的文件夹: 原处, 以及 apply 之后的 keep/ 和 review/。"""
    return [root, root / ocfg["keep_dir"], root / ocfg["review_dir"]]


def _moves_logs(rep_dir: Path) -> List[Path]:
    """还没撤销的移动记录, 从早到晚。"""
    return sorted(rep_dir.glob(f"{MOVES_PREFIX}*.json")) if rep_dir.is_dir() else []


def _photo_finder(root: Path, rep_dir: Path, ocfg: dict):
    """返回"文件名 -> 照片现在的位置"的函数; 都找不到时返回原处。"""
    _, keep_dir, review_dir = photo_dirs(root, ocfg)
    logs = _moves_logs(rep_dir)
    moved = {new.lower() for log in logs for item in (_read_json(log) or {}).get("moves") or [] for _, new in item}

    def find(name: str) -> Path:
        if is_raw(Path(name), ocfg):
            places = [root, keep_dir, review_dir]
        else:  # 现在的版本不往 keep/ 放成片: 那里的同名 JPG 要么是旧版本放的(有记录), 要么是用户从 RAW 导出的, 不能认错
            old = not logs or (keep_dir / name).relative_to(root).as_posix().lower() in moved
            places = [root, review_dir] + ([keep_dir] if old else [])
        return next((d / name for d in places if (d / name).is_file()), root / name)
    return find


def applied(root: Path, rep_dir: Path, ocfg: dict) -> bool:
    """这次分析的结果是不是已经用 apply 移动过照片(而且没有撤销)。"""
    data = _read_json(rep_dir / MANIFEST)
    if not data:
        return False
    since = re.sub(r"[-:]", "", data["created"]).replace("T", "_")
    if any(log.stem[len(MOVES_PREFIX):] >= since for log in _moves_logs(rep_dir)):
        return True
    find = _photo_finder(root, rep_dir, ocfg)  # 0.2.0 以前没有移动记录
    return any(find(pd["file"]).parent != root for gd in data["groups"] for pd in gd["photos"])


def load_manifest(root: Path, rep_dir: Path, ocfg: Optional[dict] = None) -> Tuple[dict, List[Group]]:
    """读取分析结果。照片的 path 指向它现在的位置(原处、keep/ 或 review/); 都找不到时指向原处。"""
    find = _photo_finder(root, rep_dir, ocfg or DEFAULT_CONFIG["output"])
    data = _read_json(rep_dir / MANIFEST)
    if not data:
        sys.exit(f"未找到 {rep_dir / MANIFEST}\n请先运行: {self_cmd()} analyze \"{root}\"")
    groups = []
    for gd in data["groups"]:
        photos = []
        for pd in gd["photos"]:
            p = Photo(path=find(pd["file"]),
                      dt=datetime.strptime(pd["time"], "%Y-%m-%d %H:%M:%S"))
            p.sharpness = pd["sharpness"]
            p.exposure_penalty = pd["exposure_penalty"]
            p.aesthetic = pd["aesthetic"]
            p.local_score = pd["local_score"]
            p.local_rank = pd["label"]
            p.crop = tuple(pd["crop"]) if pd.get("crop") else None
            p.tech_quality = pd.get("tech_quality")
            p.flags = list(pd.get("flags") or [])
            p.near = bool(pd.get("near"))
            p.local_keep = pd.get("local_keep")
            photos.append(p)
        groups.append(Group(gid=gd["gid"], photos=photos, ambiguous=gd["ambiguous"],
                            needs_judgment=gd["needs_judgment"], sheet=gd.get("sheet", ""),
                            versions=bool(gd.get("versions"))))
    return data, groups


def old_plant_mode(manifest: dict) -> bool:
    """以前的植物模式(2026-12 去掉)分析的文件夹: 仍可审阅和执行, 保留的植物照留在原处; 不能再继续评判。"""
    return manifest.get("profile") == "plant"


OLD_PLANT_EXIT = "这个文件夹是用以前的植物模式分析的, 这个模式已经去掉, 不能继续评判。\n请重新 analyze(按通用模式分组); 植物照为主的文件夹建议改用专门的植物整理工具"


def no_photos_exit(root: Path, cfg: dict, cmd: str = "analyze"):
    """根目录没有照片时退出; 一级子文件夹里有照片就提示用 --subfolders。"""
    report_unmanaged(unmanaged_files(root, cfg["output"], []), "根目录里有 {n} 个其它文件")
    subs = photo_subdirs(root, cfg["output"])
    if subs:
        sys.exit(f"根目录里没有照片: {root}\n"
                 f"  这些一级子文件夹里有照片: {describe_subdirs(subs)}\n"
                 f"  要逐个分析它们(各自生成 cull_report), 加 --subfolders:\n"
                 f"    {self_cmd()} {cmd} \"{root}\" --subfolders")
    sys.exit(f"目录中未找到 JPG/PNG/HEIC/RAW 照片: {root}\n"
             f"(如果已经执行过 apply, RAW 在 keep/ 和 review/ 里; 要重新选就先把它们移回来。cull_report 未做任何改动)")


def skip_applied(root: Path, rep_dir: Path, cfg: dict, args) -> bool:
    """已经 apply 过的文件夹不重新分析, 否则选好的结果会作废, 还要重新评判一遍。--subfolders 时跳过它; 单独运行时退出。"""
    ocfg = cfg["output"]
    if getattr(args, "redo", False) or not applied(root, rep_dir, ocfg):
        return False
    known = {pd["file"].lower() for gd in _read_json(rep_dir / MANIFEST)["groups"] for pd in gd["photos"]}
    new = [p for p in list_photos(root, ocfg) if p.name.lower() not in known]
    text = ("这个文件夹已经 apply 过, 没有重新分析。想改主意就直接运行 review"
            + (f"\n  根目录里有 {len(new)} 张没分析过的照片: {describe_files(new)}" if new else "")
            + "\n  确实要把根目录里的照片重新分析一遍, 就加 --redo(旧的结论和决定会移到归档文件夹)")
    if not getattr(args, "in_batch", False):
        sys.exit(text)
    print("      " + text)
    return True


def group_photos(photos: List[Photo], cfg: dict, judge_mode: str) -> List[Group]:
    """分组 + 本地推荐, 不写任何文件。组号按时间重新编排。"""
    keep_n = cfg["selection"]["keep_per_group"]
    # 原图和修图版先单独成组: 它们不是"挑一张"的关系, 交给用户在审阅页自己决定
    families, rest = split_versions(photos)
    groups = build_groups(rest, cfg)
    for g in groups:
        rank_group(g, cfg["scoring"])
    flag_groups(groups, keep_n, judge_mode, cfg["ai"])
    vgroups = [version_group(f) for f in families]
    attach_near_versions(groups, vgroups, cfg["grouping"])
    groups = sorted([g for g in groups if g.photos] + vgroups, key=lambda g: min(p.dt for p in g.photos))
    for gid, g in enumerate(groups, 1):
        g.gid = gid
    return groups


def do_analyze(root: Path, rep_dir: Path, cfg: dict, judge_mode: str,
               subdirs_hint: str = "option") -> Tuple[dict, List[Group]]:
    """subdirs_hint: 子文件夹里也有照片时怎么提示。option=提示可加 --subfolders; nested=已经是 --subfolders 下的
    一级子文件夹, 它自己的子文件夹不再分析; none=不提示(--subfolders 时的根目录, 子文件夹会单独分析)。"""
    if not list_photos(root, cfg["output"]):
        no_photos_exit(root, cfg)
    if subdirs_hint != "none":
        subs = photo_subdirs(root, cfg["output"])
        if subs and subdirs_hint == "nested":
            print(f"      ! 下面还有 {len(subs)} 个子文件夹里有照片, 不分析(--subfolders 只处理一级子文件夹): "
                  f"{describe_subdirs(subs)}")
        elif subs:
            print(f"      ! 另有 {len(subs)} 个子文件夹里有照片, 本次只分析根目录: {describe_subdirs(subs)}"
                  f"\n        需要时加 --subfolders, 根目录和每个一级子文件夹会各自分析")
    rep_dir.mkdir(exist_ok=True)
    archive_previous(rep_dir)
    for sub in ("thumbs", "sheets"):
        d = rep_dir / sub
        d.mkdir(exist_ok=True)
        for f in d.iterdir():  # OneDrive 同步时可能占用个别文件, 删不掉的会在后面被覆盖
            try:
                f.unlink()
            except OSError:
                pass

    photos, aes_name, missing = analyze_photos(root, cfg, rep_dir)
    keep_n = cfg["selection"]["keep_per_group"]
    groups = group_photos(photos, cfg, judge_mode)
    vgroups = [g for g in groups if g.versions]
    for g in groups:
        if not g.single and not g.versions:
            g.sheet = make_sheet(g, rep_dir, cfg["review"])
    make_singles_sheets([g for g in groups if g.single and g.needs_judgment], rep_dir, cfg["review"])
    manifest = save_manifest(root, rep_dir, groups, keep_n, judge_mode, aes_name)

    judge = sum(1 for g in groups if g.needs_judgment and not g.single)
    singles = sum(1 for g in groups if g.single and g.needs_judgment)
    multi = sum(1 for g in groups if not g.single and not g.versions)
    choose = sum(1 for g in groups if len(g.photos) > keep_n and not g.versions)
    amb = sum(1 for g in groups if g.ambiguous)
    flagged = sum(1 for p in photos if p.flags)
    print(f"      {len(photos)} 张 -> {len(groups)} 组, 其中 {multi} 组为多张相似照片; "
          f"每组保留 {keep_n} 张时有 {choose} 组需要取舍, 本地难分 {amb} 组")
    print(f"      疑似问题照片 {flagged} 张(只做标记, 不会自动删除)")
    print(f"      需要 AI 评判: 相似组 {judge} 组 + 单张复核 {singles} 张(评判范围: {judge_mode})")
    if vgroups:
        n_near = sum(p.near for g in vgroups for p in g.photos)
        print(f"      原图+修图版本组 {len(vgroups)} 组(共 {sum(len(g.photos) for g in vgroups)} 张"
              + (f", 其中 {n_near} 张是旁边几乎一样、没修过的照片" if n_near else "")
              + "): 不交给 AI, 默认全部保留, 由你在审阅页决定留哪几张")
    print(f"      结果: {rep_dir / MANIFEST}")
    if missing:
        effects = {"美学模型": "相似组的本地排序只看清晰度和曝光", "技术质量模型": "不会标出\"技术质量低\"的照片"}
        print(f"\n  ⚠ 本次没有用上{'、'.join(missing)}: " + "; ".join(effects[m] for m in missing))
        print(f"    原因见上方提示; 可运行 {self_cmd()} models 检查和下载模型后重新 analyze")
    return manifest, groups


# ---------------------------------------------------------------------------
# AI 结论: 读取 / 合并(API 写 ai_decisions.json, agent 写 ai_batches/*.json)
# ---------------------------------------------------------------------------
def _resolve_keep(g: Group, keep) -> Optional[List[str]]:
    """把 keep 列表(编号或文件名)解析为文件名列表; 有无法识别的项则返回 None。"""
    if not isinstance(keep, list):
        return None
    by_label = {p.local_rank: p for p in g.photos}
    by_name = {p.path.name.lower(): p for p in g.photos}
    out: List[str] = []
    for item in keep:
        p = None
        if isinstance(item, bool):
            return None
        if (isinstance(item, int) or (isinstance(item, float) and item.is_integer())
                or (isinstance(item, str) and item.strip().isdecimal())):
            p = by_label.get(int(item))
        elif isinstance(item, str):
            p = by_name.get(item.strip().lower())
        if p is None:
            return None
        if p.path.name not in out:
            out.append(p.path.name)
    return out


def load_ai_decisions(rep_dir: Path, groups: List[Group]) -> Tuple[Dict[int, dict], List[str]]:
    """合并所有 AI 结论, 返回 ({组号: {keep, reason, source}}, 问题列表)。后读到的覆盖先读到的。"""
    by_id = {g.gid: g for g in groups}
    sources = [rep_dir / AI_FILE] if (rep_dir / AI_FILE).exists() else []
    if (rep_dir / BATCH_DIR).is_dir():
        sources += sorted((rep_dir / BATCH_DIR).glob("*.json"))
    merged: Dict[int, dict] = {}
    problems: List[str] = []
    for f in sources:
        data = _read_json(f)
        if not isinstance(data, dict):
            problems.append(f"{f.name}: 不是合法的 JSON 对象, 已忽略")
            continue
        decisions = data.get("decisions")
        if not isinstance(decisions, dict):
            problems.append(f"{f.name}: 缺少 decisions 对象, 已忽略")
            continue
        file_source = str(data.get("source") or f.stem)
        for key, val in decisions.items():
            try:
                gid = int(key)
            except (TypeError, ValueError):
                problems.append(f"{f.name}: 组号 {key!r} 不是数字")
                continue
            g = by_id.get(gid)
            if g is None:
                problems.append(f"{f.name}: 组 {gid} 不存在")
                continue
            keep = val.get("keep") if isinstance(val, dict) else val
            files = _resolve_keep(g, keep)
            if files is None:
                problems.append(f"{f.name}: 组 {gid} 的 keep={keep!r} 无法识别(应为拼图编号或文件名列表)")
                continue
            reason = str(val.get("reason", "")) if isinstance(val, dict) else ""
            source = str(val.get("source", file_source)) if isinstance(val, dict) else file_source
            merged[gid] = {"keep": files, "reason": reason, "source": source,
                           "kind": val.get("kind") if isinstance(val, dict) else None}  # 只有以前的植物模式会写 kind
    return merged, problems


# ---------------------------------------------------------------------------
# 用 API 评判(多平台)
# ---------------------------------------------------------------------------
AI_PROMPT = """你是一位专业摄影选片师。以下 {n} 张照片拍摄于同一场景, 编号与文件名对应如下:
{listing}

请从摄影构图角度仔细比较: 三分法与视觉重心、引导线、地平线是否水平、天空/地面比例、
画面边缘的干扰元素(电线杆/行人/杂物切边)、透视与畸变、光影层次、主体突出程度、整体平衡感。
清晰度与曝光已由程序初筛, 请以构图与画面表现力为主要标准。

请选出最值得保留的 {keep} 张, 并且只输出如下严格 JSON(不要 Markdown 代码块, 不要其它文字):
{{"keep": [编号], "ranking": [从好到差的全部编号], "reasons": "简要中文理由"}}"""

SINGLES_PROMPT = """你是一位专业摄影选片师。这张拼图里有 {n} 张互不相关的照片, 左上角蓝色数字是编号, 对应文件:
{listing}

请逐张检查有没有明显硬伤: 主体失焦或运动模糊、误拍(拍到地面/手指/车厢内部等)、主体被严重遮挡、
严重过曝或欠曝。默认全部保留; 只有硬伤明显时才建议删除, 不要因为画面平淡或构图一般而删除。
只输出如下严格 JSON(不要 Markdown 代码块, 不要其它文字), 没有要删的就输出 {{"drop": {{}}}}:
{{"drop": {{"编号": "简要中文理由"}}}}"""


def encode_image_b64(path: Path, long_edge: int, quality: int) -> str:
    im = load_preview(path, long_edge)
    if im is None:
        raise IOError(f"无法读取 {path.name}")
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode()


def _get_api_key(pcfg: dict, where: str = LOCAL_CONFIG) -> str:
    if "api_key" in pcfg and pcfg["api_key"]:
        return str(pcfg["api_key"])
    env = pcfg.get("api_key_env", "")
    if env == "NONE":
        return "none"
    key = os.environ.get(env, "")
    if not key:
        sys.exit(f"未找到 API Key: 请设置环境变量 {env}, 或把 api_key 写进下面的文件(没有就新建, 写法见 README):\n  {where}")
    return key


def _provider(cfg: dict, override: Optional[str]) -> Tuple[str, dict]:
    """返回 (平台名, 平台配置); 平台不存在或没有 key 时直接退出, 不等到分析完才发现。"""
    acfg = cfg["ai"]
    name = override or acfg["provider"]
    pcfg = acfg["providers"].get(name)
    if not pcfg:
        sys.exit(f"未知 provider: {name}, 可选: {', '.join(acfg['providers'])}")
    _get_api_key(pcfg, cfg.get("local_config") or LOCAL_CONFIG)
    return name, pcfg


def _call_provider(pcfg: dict, prompt: str, images_b64: List[str], timeout=180) -> str:
    """按 provider 类型分发请求, 返回模型输出的纯文本。"""
    import requests
    ptype = pcfg.get("type", "openai_compatible")
    key = _get_api_key(pcfg)
    base = pcfg["base_url"].rstrip("/")
    model = pcfg["model"]

    if ptype == "anthropic":
        content = [{"type": "image",
                    "source": {"type": "base64", "media_type": "image/jpeg", "data": b}}
                   for b in images_b64]
        content.append({"type": "text", "text": prompt})
        r = requests.post(
            f"{base}/v1/messages",
            headers={"x-api-key": key, "anthropic-version": "2023-06-01",
                     "content-type": "application/json"},
            json={"model": model, "max_tokens": 4096,
                  "messages": [{"role": "user", "content": content}]},
            timeout=timeout)
        r.raise_for_status()
        data = r.json()
        return "".join(b.get("text", "") for b in data.get("content", []))

    if ptype == "gemini":
        parts = [{"inline_data": {"mime_type": "image/jpeg", "data": b}}
                 for b in images_b64]
        parts.append({"text": prompt})
        r = requests.post(
            f"{base}/models/{model}:generateContent",
            headers={"x-goog-api-key": key,  # key 放请求头, 避免出错时随 URL 泄漏到屏幕/日志
                     "content-type": "application/json"},
            json={"contents": [{"parts": parts}]},
            timeout=timeout)
        r.raise_for_status()
        data = r.json()
        cand = (data.get("candidates") or [{}])[0]
        text = "".join(p.get("text", "") for p in (cand.get("content") or {}).get("parts") or []
                       if not p.get("thought"))
        if not text:
            why = cand.get("finishReason") or (data.get("promptFeedback") or {}).get("blockReason") or "原因未知"
            raise ValueError(f"模型没有返回内容({why})")
        return text

    # 默认: OpenAI 兼容接口(OpenAI / 通义千问 / GLM / Moonshot / OpenRouter / Ollama ...)
    content = [{"type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{b}"}}
               for b in images_b64]
    content.append({"type": "text", "text": prompt})
    r = requests.post(
        f"{base}/chat/completions",
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        # 不传 max_tokens: OpenAI 的新模型不认这个参数, 会思考的模型又容易因此截断
        json={"model": model, "messages": [{"role": "user", "content": content}]},
        timeout=timeout)
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"] or ""


def _extract_json(text: str) -> Optional[dict]:
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None


def _api_keep(result: dict, g: Group) -> Optional[List[int]]:
    """把 API 返回的 keep 解析成编号。有认不出的项(如 "1号"、不存在的编号)就返回 None, 当作这次调用失败;
    不能忽略掉它们: 剩下的空列表会被当成"整组一张都不留"。"""
    files = _resolve_keep(g, result.get("keep"))
    return None if files is None else sorted(p.local_rank for p in g.photos if p.path.name in files)


def _api_singles(result: dict, gs: List[Group]) -> Optional[Dict[int, str]]:
    """单张复核页的返回: {建议删除的组号: 理由}。组号(或文件名)不在这一页里时返回 None,
    当作这次调用失败, 不能悄悄当成"全部保留"。"""
    ids = {str(g.gid): g.gid for g in gs}
    ids.update({g.photos[0].path.name.lower(): g.gid for g in gs})
    drop = result.get("drop")
    if not isinstance(drop, dict):
        return None
    try:
        return {ids[str(k).strip().lower()]: str(v) for k, v in drop.items()}
    except KeyError:
        return None


# 重试也没用的错误: key 无效/没有权限/模型名不对。Gemini 的 key 无效时返回 400
_FATAL_STATUS = {401: "API Key 无效", 403: "没有权限(key、余额或地区限制)", 404: "地址或模型名不对"}


def _fatal_error(status: Optional[int], body: str) -> str:
    if status == 400 and re.search(r"API[_ ]KEY[_ ]INVALID|API key not valid", body, re.I):
        return _FATAL_STATUS[401]
    return _FATAL_STATUS.get(status, "")


def judge_with_api(groups: List[Group], cfg: dict, provider_override: Optional[str],
                   rep_dir: Path, keep_n: int, redo: bool = False):
    """逐组调用 API 评判, 每完成一组就写入 ai_decisions.json, 中断后重跑会跳过已完成的组。"""
    acfg = cfg["ai"]
    pname, pcfg = _provider(cfg, provider_override)
    source = f"{pname}:{pcfg['model']}"

    out_path = rep_dir / AI_FILE
    own = {"decisions": {}}
    if redo:  # agent 写的 ai_batches 优先于 ai_decisions.json, 不移走的话新结论会被旧的盖住
        arc = _archive(rep_dir, (AI_FILE, BATCH_DIR, SUMMARY_FILE))
        if arc:
            print(f"      --redo: 旧的 AI 结论已移到 {arc.name}/")
    elif out_path.exists():
        data = _read_json(out_path)
        if isinstance(data, dict) and isinstance(data.get("decisions"), dict):
            own = data
        else:
            arc = _archive(rep_dir, (AI_FILE,))
            print(f"  ! {AI_FILE} 已损坏, 移到 {arc.name}/, 其中的组会重新评判")
    decided, problems = load_ai_decisions(rep_dir, groups)
    for m in problems:
        print(f"  ! AI 结论文件问题: {m}")
    need = to_judge(groups, keep_n)
    todo = [g for g in need if redo or g.gid not in decided]
    skipped = len(need) - len(todo)
    ensure_sheets([g for g in todo if g.single], groups, rep_dir, cfg["review"])

    # 任务: 相似组每组一次请求; 单张复核每页(拼图)一次请求
    max_photos = cfg["review"]["max_sheet_photos"]
    tasks = []
    for g in todo:
        if g.single:
            continue
        cands = g.ranked()[:max_photos]
        listing = "\n".join(f"  {p.local_rank}. {p.path.name}" for p in cands)
        tasks.append(("group", [g], AI_PROMPT.format(n=len(cands), listing=listing, keep=keep_n),
                      [p.path for p in cands]))
    pages: Dict[str, List[Group]] = {}
    for g in todo:
        if g.single:
            pages.setdefault(g.sheet, []).append(g)
    for sheet, gs in pages.items():
        listing = "\n".join(f"  {g.gid}. {g.photos[0].path.name}" for g in gs)
        prompt = SINGLES_PROMPT.format(n=len(gs), listing=listing)
        tasks.append(("singles", gs, prompt, [rep_dir / sheet]))

    rpm = acfg.get("requests_per_minute") or 0
    interval = 60.0 / rpm if rpm > 0 else 0.0
    n_pages = sum(1 for t in tasks if t[0] == "singles")
    print(f"[评判] 使用 {source}, 待评判 相似组 {len(tasks) - n_pages} 组"
          f" + 单张复核 {n_pages} 页"
          + (f"(另有 {skipped} 组已有结论, 跳过)" if skipped else "")
          + (f", 限速 {rpm} 次/分" if rpm > 0 else "") + " ...")

    last_call = 0.0
    fail_streak = 0
    max_fail = int(acfg.get("max_consecutive_failures") or 0)
    for gi, (kind, gs, prompt, paths) in enumerate(tasks):
        g = gs[0]
        what = f"单张复核页({gs[0].gid}~{gs[-1].gid})" if kind == "singles" else f"组{g.gid}"
        edge = max(acfg["image_long_edge"], 1600) if kind == "singles" else acfg["image_long_edge"]
        try:
            images = [encode_image_b64(p, edge, acfg["jpeg_quality"]) for p in paths]
        except IOError as e:
            print(f"    ! {what} {e}, 跳过")
            continue

        result, parsed = None, None
        daily_quota_out, fatal = False, ""
        for attempt in range(acfg["max_retries"] + 1):
            wait = last_call + interval - time.time()
            if wait > 0:
                time.sleep(wait)
            last_call = time.time()
            try:
                text = _call_provider(pcfg, prompt, images)
                result = _extract_json(text)
                if isinstance(result, dict):
                    parsed = _api_singles(result, gs) if kind == "singles" else _api_keep(result, g)
                    if parsed is not None:
                        break
                print(f"    ! {what} 第{attempt+1}次返回的内容无法识别: {' '.join(text.split())[:120]}")
                result = None
            except Exception as e:
                msg = re.sub(r"key=[^&\s'\"]+", "key=***", str(e))  # 防 key 泄漏到屏幕
                body = ""
                resp = getattr(e, "response", None)
                if resp is not None:
                    try:
                        body = resp.text or ""
                    except Exception:
                        pass
                # 每日免费额度用尽: 重试无意义, 直接放弃余下所有组
                status = getattr(resp, "status_code", None)
                if status == 429 and "PerDay" in body:
                    daily_quota_out = True
                    break
                detail = " ".join(body.replace(_get_api_key(pcfg), "***").split())[:200]
                print(f"    ! {what} 第{attempt+1}次调用失败: {msg[:200]}" + (f"\n        {detail}" if detail else ""))
                fatal = _fatal_error(status, body)
                if fatal:
                    break
                if attempt < acfg["max_retries"]:
                    # 429=限流多等一会; 503=服务过载稍等; 其余快速重试
                    time.sleep(30 if status == 429 else (10 if status == 503 else 2 * (attempt + 1)))

        if daily_quota_out:
            print(f"    !! {pcfg['model']} 当日免费额度已用尽, 剩余 {len(tasks) - gi} 个任务未评判")
            print("       已完成的结论已保存; 明天重跑 judge 会从断点继续, 或换 provider / 模型")
            break
        if fatal:
            print(f"    !! {fatal}, 重试没有用, 剩余 {len(tasks) - gi} 个任务未评判; 改好后重跑 judge 会从断点继续")
            break

        if result is None:
            fail_streak += 1
            print(f"    ! {what} AI 评判失败, 沿用本地结果 (连续失败 {fail_streak} 次)")
            if max_fail and fail_streak >= max_fail:
                print(f"    !! 连续 {fail_streak} 次调用失败, 放弃剩余 {len(tasks) - gi - 1} 个任务, "
                      f"请排查网络/额度/模型名后重跑")
                break
            continue
        fail_streak = 0
        own["source"] = source
        if kind == "group":
            reason = str(result.get("reasons", ""))[:500]
            own["decisions"][str(g.gid)] = {"keep": parsed, "reason": reason, "source": source}
            print(f"    组{g.gid}: AI 保留 {parsed} —— {reason[:60]}")
        else:
            for sg in gs:
                own["decisions"][str(sg.gid)] = {"keep": [] if sg.gid in parsed else [1],
                                                 "reason": parsed.get(sg.gid, "")[:300], "source": source}
            print(f"    {what}: 建议删除 {len(parsed)} 张 {sorted(parsed)}")
        _write_json(out_path, own)


# ---------------------------------------------------------------------------
# 审阅页(本地 HTML, 可选内置小服务器以便直接保存)
# ---------------------------------------------------------------------------
REVIEW_TEMPLATE = r"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>ShotPick 选片审阅</title>
<style>
:root{--bg:#f3f3f1;--card:#fff;--ink:#222;--muted:#6b6b6b;--line:#ddd;--keep:#2e7d32;--ai:#1565c0;--local:#9a6b00;--warn:#b00020}
*{box-sizing:border-box}
body{margin:0;font-family:"Microsoft YaHei","PingFang SC",system-ui,sans-serif;background:var(--bg);color:var(--ink)}
header{position:sticky;top:0;z-index:5;background:#fff;border-bottom:1px solid var(--line);padding:10px 16px;display:flex;flex-wrap:wrap;gap:8px 12px;align-items:center}
header h1{font-size:17px;margin:0}
#root{color:var(--muted);font-size:13px;word-break:break-all}
#stats{color:var(--muted);font-size:13px;width:100%}
button,select{font:inherit;font-size:14px;padding:5px 10px;border:1px solid #bbb;border-radius:6px;background:#fafafa;cursor:pointer}
button:disabled{opacity:.45;cursor:default}
button.primary{background:var(--keep);border-color:var(--keep);color:#fff}
#msg{font-size:14px;font-weight:bold}
#msg.ok{color:var(--keep)} #msg.err{color:var(--warn)}
main{padding:14px 16px 60px;max-width:1500px;margin:0 auto}
.group{background:var(--card);border-radius:8px;box-shadow:0 1px 3px rgba(0,0,0,.12);margin:0 0 14px;padding:10px 12px}
.gh{display:flex;flex-wrap:wrap;gap:8px;align-items:baseline;margin-bottom:8px}
.muted{color:var(--muted);font-size:13px}
.tag{font-size:12px;padding:1px 7px;border-radius:10px;background:#eee;color:#555}
.tag.diff{background:#fde7e7;color:var(--warn)} .tag.mine{background:#e6f0fb;color:var(--ai)}
.tag.drop{background:var(--warn);color:#fff}
.group.single{display:inline-block;vertical-align:top;width:300px;margin-right:10px}
.flag{color:#c25e00;font-weight:bold}
.photos{display:flex;flex-wrap:wrap;gap:10px}
.ph{width:270px;border:4px solid #c9c9c9;border-radius:6px;background:#fafafa;position:relative;cursor:pointer;user-select:none}
.ph.keep{border-color:var(--keep)}
.ph:not(.keep) img{opacity:.55}
.ph img{width:100%;display:block;min-height:150px;background:#e4e4e4}
.badges{position:absolute;top:6px;left:6px;display:flex;gap:4px}
.b{font-size:12px;color:#fff;padding:1px 6px;border-radius:4px}
.b.n{background:rgba(0,0,0,.7)} .b.l{background:var(--local)} .b.a{background:var(--ai)} .b.d{background:#c25e00}
.state{position:absolute;top:6px;right:6px;font-size:12px;padding:1px 6px;border-radius:4px;background:rgba(255,255,255,.92)}
.ph.keep .state{color:var(--keep);font-weight:bold}
.meta{font-size:12px;padding:5px 6px;line-height:1.5}
.meta a{color:var(--ink)}
.reason{font-size:13px;margin-top:8px;background:#f1f5fb;border-left:3px solid var(--ai);padding:6px 9px;line-height:1.55}
.gref{color:var(--ai);cursor:zoom-in}
.refs{display:flex;flex-wrap:wrap;gap:6px;margin-top:6px}
.refs button{padding:0;border:3px solid #c9c9c9;border-radius:5px;background:#fff;font-size:12px;line-height:1.7;overflow:hidden;cursor:zoom-in}
.refs button.keep{border-color:var(--keep)}
.refs button:not(.keep) img{opacity:.55}
.refs img{display:block;height:76px;background:#e4e4e4}
.readonly .ph{cursor:default}
.imgbox{position:relative}
.zoombtn{position:absolute;right:6px;bottom:6px;font-size:13px;padding:2px 7px;background:rgba(255,255,255,.92);border:1px solid #aaa;border-radius:4px;cursor:zoom-in}
@media (max-width:640px){.ph{width:calc(50% - 5px)}}
/* 页内看图层 */
#viewer{position:fixed;inset:0;z-index:50;background:#111;color:#eee;display:grid;grid-template-rows:auto minmax(0,1fr) auto}
#viewer[hidden]{display:none}
.vtop{display:flex;flex-wrap:wrap;align-items:center;gap:6px 10px;padding:7px 12px;background:#1d1d1d;font-size:14px}
.vbottom{padding:6px 12px 8px;background:#1d1d1d;font-size:13px;line-height:1.55}
#vReason{color:#d6e4f7}
#vReason:empty{display:none}
#vReason .gref{color:#8fc1ff}
.vdim{color:#9a9a9a;font-size:12px}
.vgrow{flex:1}
#viewer button{background:#2b2b2b;color:#eee;border-color:#555}
#viewer button:disabled{opacity:.35;cursor:default}
#vPanes{display:grid;gap:6px;padding:6px;min-height:0}
.vpane{display:flex;flex-direction:column;min-width:0;min-height:0;border:3px solid #444;border-radius:5px;background:#000}
.vpane.keep{border-color:var(--keep)}
.vpane.cur{box-shadow:0 0 0 2px #6aa8ff}
.vcap{display:flex;flex-wrap:wrap;align-items:center;gap:3px 8px;padding:4px 6px;background:#1a1a1a;font-size:12px}
.vcap .vname{font-weight:bold;font-size:13px}
.vcap .vmeta{color:#a8a8a8}
.vcap .vshot{color:#e8d9a8}
.vcap .flag{color:#ffb74d}
#viewer .vkeep{margin-left:auto;font-size:13px;padding:2px 12px}
#viewer .vkeep.on{background:var(--keep);border-color:var(--keep);color:#fff;font-weight:bold}
.vstage{position:relative;flex:1;overflow:hidden;min-height:0;cursor:zoom-in}
.vpane.zoomed .vstage{cursor:grab}
.vstage img{position:absolute;left:0;top:0;transform-origin:0 0;max-width:none;user-select:none;-webkit-user-drag:none}
.vpane.loading .vstage::after{content:'正在加载原图…';position:absolute;right:8px;bottom:8px;font-size:12px;color:#ddd;background:rgba(0,0,0,.65);padding:2px 7px;border-radius:4px}
.vzoom{position:absolute;left:8px;bottom:8px;font-size:12px;color:#ddd;background:rgba(0,0,0,.65);padding:2px 7px;border-radius:4px}
</style></head>
<body>
<header>
  <h1>ShotPick 选片审阅</h1><span id="root"></span>
  <label>显示 <select id="filter" title="需要关注 = 多张组 + AI 建议删除的 + 有疑似问题的; 其余都是没有疑问的单张"></select></label>
  <button id="useAi" title="有 AI 结论的组用 AI 推荐, 其余用本地推荐">全部采用 AI 推荐</button>
  <button id="useLocal">全部采用本地推荐</button>
  <button id="undo" title="撤销上一步改动 (Ctrl+Z)" disabled>撤销</button>
  <button id="save" class="primary" title="保存后本页锁定, 命令行里的 review 结束。之后随时可以重新运行 review 再改; 已经 apply 过的, 改完再运行一次 apply">保存最终决定</button>
  <span id="msg"></span>
  <button id="resume" hidden></button>
  <div id="stats"></div>
</header>
<main id="list"></main>
<div id="viewer" hidden>
  <div class="vtop">
    <b id="vTitle"></b><span id="vTags"></span><span id="vPos" class="vdim"></span>
    <span class="vgrow"></span>
    <button id="vPrev" title="上一张 / 上一组 (←)">‹ 上一个</button>
    <button id="vNext" title="下一张 / 下一组 (→)">下一个 ›</button>
    <button id="vRefs" title="和 AI 理由里提到的组放在一起看 (R)"></button>
    <button id="vMode" title="单张 / 并排对比 (C)"></button>
    <button id="vUndo" title="撤销上一步改动 (Ctrl+Z)" disabled>撤销</button>
    <button id="vFit" title="恢复为适应窗口 (Z)">适应窗口</button>
    <button id="vClose" title="关闭 (Esc 或空格)">✕ 关闭</button>
  </div>
  <div id="vPanes"></div>
  <div class="vbottom">
    <div id="vReason"></div>
    <div class="vdim">点击图片放大到原图 100%，再点恢复 · 滚轮缩放 · 拖动平移(并排时几张同步) ·
      ← / → 上一张/下一张(并排时为上一组/下一组) · ↑ / ↓ 上一组/下一组 · 数字键切换对应编号的保留 ·
      K 切换当前照片 · Ctrl+Z 撤销 · Enter 原图 100% / 适应窗口 · C 单张/并排 · R 和提到的组对比 · Esc 或空格 关闭</div>
  </div>
</div>
<script id="data" type="application/json">__DATA__</script>
<script>
(function () {
  const D = JSON.parse(document.getElementById('data').textContent);
  const KEY = 'shotpick_draft:' + D.root + ':' + D.created;
  const $ = id => document.getElementById(id);
  const enc = rel => rel.split('/').map(encodeURIComponent).join('/');
  const setEq = (a, b) => a.size === b.size && [...a].every(x => b.has(x));
  const localSet = g => new Set(g.photos.filter(p => p.local_keep).map(p => p.file));
  const aiSet = g => g.ai ? new Set(g.ai.keep) : null;
  const recommended = g => aiSet(g) || localSet(g);
  const state = {}, touched = new Set(), cards = {};
  const byId = {}, usedBy = {};  // usedBy: 哪些组的 AI 理由里提到了这一组
  const refIds = g => (g.ai && g.ai.refs) || [];
  for (const g of D.groups) byId[g.gid] = g;
  for (const g of D.groups) for (const id of refIds(g)) (usedBy[id] = usedBy[id] || []).push(g);

  const HTTP = location.protocol.indexOf('http') === 0;
  // 没保存的选择存两处: 浏览器(刷新页面时用)和 cull_report/review_draft.json(下次运行 review 时用,
  // 那时端口变了, 浏览器存储带不过来; 由本地服务写入)
  let draft = null, draftTimer = null, draftLost = false, last = D.last;  // last: 最近看过或改过的组
  try { draft = JSON.parse(localStorage.getItem(KEY) || 'null'); } catch (e) {}
  if (draft) { last = byId[draft.last] ? draft.last : last; draft = draft.keep; }
  draft = draft || D.draft || {};
  const resumed = Object.keys(draft).length > 0;
  for (const g of D.groups) {
    const k = String(g.gid);
    if (draft[k]) { state[k] = new Set(draft[k]); touched.add(k); }
    else if (D.final && D.final[k]) state[k] = new Set(D.final[k]);
    else state[k] = recommended(g);
  }

  function post(what, keep) {
    return fetch(D.orig_prefix + '/__' + what + '__', { method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ tool: 'shotpick', root: D.root, manifest_created: D.created,
                             saved_at: new Date().toISOString(), keep: keep, last: last }) });
  }
  function persist() {
    const o = {};
    touched.forEach(k => { o[k] = [...state[k]]; });
    try { localStorage.setItem(KEY, JSON.stringify({ keep: o, last: last })); } catch (e) {}
    if (!HTTP) return;
    clearTimeout(draftTimer);
    draftTimer = setTimeout(() => {
      post('draft', o).then(r => { if (!r.ok) throw 0; if (draftLost) { draftLost = false; msg(''); } })
        .catch(() => { if (!touched.size) return; draftLost = true; msg('刚才的修改没存上: 命令行里的 review 已经退出, 请重新运行 review', false); });
    }, 400);
  }
  function noteLast(g) {
    if (D.readonly || last === g.gid) return;
    last = g.gid; persist();
  }

  // 撤销: 每一步记下改动前的 [组, 保留哪几张, 之前改过没有]
  const undoStack = [];
  function remember(gs) {
    undoStack.push(gs.map(g => [g, new Set(state[String(g.gid)]), touched.has(String(g.gid))]));
    undoButtons();
  }
  function undoButtons() {
    for (const id of ['undo', 'vUndo']) {
      $(id).disabled = !undoStack.length;
      $(id).textContent = '撤销' + (undoStack.length ? ' (' + undoStack.length + ')' : '');
    }
  }
  function undo() {
    if (D.readonly || !undoStack.length) return;
    const step = undoStack.pop(), g = step[0][0], one = step.length === 1;
    for (const [x, keep, was] of step) {
      state[String(x.gid)] = keep;
      if (!was) touched.delete(String(x.gid));
    }
    persist(); undoButtons();
    if (one) { refreshAll(g); stats(); } else render();
    msg('已撤销' + (one ? '组 ' + g.gid + ' 的改动' : '上一步的全部采用'));
    if (V.open) {
      const gi = one && !V.items.some(x => x.g === g) ? V.groups.indexOf(g) : -1;  // 撤销的是别的组, 跳过去看得见
      if (gi >= 0) { resetZoom(); enter(gi); } else refreshViewerCaptions();
    } else if (one && cards[String(g.gid)]) cards[String(g.gid)].scrollIntoView({ block: 'nearest' });
  }

  function clearDraft() { touched.clear(); try { localStorage.removeItem(KEY); } catch (e) {} }
  function msg(text, ok) { const m = $('msg'); m.textContent = text; m.className = ok ? 'ok' : (ok === false ? 'err' : ''); }
  function el(tag, cls, text) {
    const e = document.createElement(tag);
    if (cls) e.className = cls;
    if (text != null) e.textContent = text;
    return e;
  }

  const aiDrop = g => !!g.ai && g.ai.keep.length === 0;
  const flagged = g => g.photos.some(p => p.flags.length);
  const changed = g => !setEq(state[String(g.gid)], recommended(g));
  // [名称, 哪些组, 一直显示]; 不是一直显示的, 有内容时才出现
  const FILTERS = {
    attention: ['需要关注', g => !g.single || aiDrop(g) || flagged(g), true],
    multi: ['多张组', g => !g.single, true],
    drop: ['AI 建议删除', aiDrop, true],
    flagged: ['有疑似问题', flagged, true],
    versions: ['原图+修图', g => g.versions, false],
    unjudged: ['还没有 AI 结论', g => g.need && !g.ai && D.groups.some(x => x.ai), false],
    changed: ['我改过的', changed, false],
    all: ['全部', () => true, true],
  };
  let filter = 'attention';
  const visible = g => FILTERS[filter][1](g);
  function fillFilter() {
    const sel = $('filter');
    sel.textContent = '';
    for (const k in FILTERS) {
      const n = D.groups.filter(FILTERS[k][1]).length;
      if (!n && !FILTERS[k][2] && k !== filter) continue;
      const o = el('option', null, FILTERS[k][0] + ' (' + n + ')');
      o.value = k;
      sel.append(o);
    }
    sel.value = filter;
  }

  function groupTags(g) {
    const cur = state[String(g.gid)], ai = aiSet(g), loc = localSet(g), out = [];
    if (g.versions) out.push(el('span', 'tag diff', '同一张照片的原图和修图版'
      + (g.photos.some(p => p.near) ? ', 标"相近"的是旁边几乎一样、没修过的另一张' : '')
      + ', 默认全部保留, 请自己决定留哪几张'));
    if (g.ambiguous) out.push(el('span', 'tag', '本地难分'));
    if (g.single && ai && ai.size === 0) out.push(el('span', 'tag drop', 'AI 建议删除'));
    else if (!g.single && ai && ai.size === 0) out.push(el('span', 'tag drop', 'AI 建议整组不留'));
    else if (ai && !setEq(ai, loc)) out.push(el('span', 'tag diff', 'AI 与本地不一致'));
    if (!setEq(cur, recommended(g))) out.push(el('span', 'tag mine', '已手动修改'));
    return out;
  }

  function groupName(g) {
    if (g.single) return '单张 · 组 ';
    if (g.versions) return '原图+修图 · 组 ';
    return '组 ';
  }

  function metaText(g, p) {
    return [p.time, '清晰 ' + p.sharpness, '曝光扣分 ' + p.exposure, p.aesthetic == null ? '' : '美学 ' + p.aesthetic,
            p.tech == null ? '' : '技术质量 ' + p.tech, g.single ? '' : '本地分 ' + p.score].filter(Boolean).join(' · ');
  }

  // 理由里提到的组: 有保留的就给出保留的那几张, 一张都不留的给出本地排名第一的
  function refItems(g) {
    const out = [];
    for (const id of refIds(g)) {
      const r = byId[id], kept = r.photos.filter(p => state[String(id)].has(p.file));
      for (const p of (kept.length ? kept : r.photos).slice(0, kept.length ? 4 : 1)) out.push({ g: r, p: p });
    }
    return out;
  }
  function reasonNodes(g) {
    const out = [el('b', null, 'AI(' + g.ai.source + '): ')];
    for (const part of g.ai.parts) {
      if (typeof part === 'string') { out.push(document.createTextNode(part)); continue; }
      const a = el('a', 'gref', part[1]);
      a.href = '#'; a.title = '和组 ' + part[0] + ' 放在一起放大对比';
      a.addEventListener('click', e => {
        e.preventDefault(); a.blur();
        const hit = refItems(g).find(x => x.g.gid === part[0]);
        compareRefs(g, hit && hit.p);
      });
      out.push(a);
    }
    return out;
  }
  function refThumbs(g) {
    const box = el('div', 'refs');
    for (const x of refItems(g)) {
      const kept = state[String(x.g.gid)].has(x.p.file), b = el('button', kept ? 'keep' : ''), img = el('img');
      img.loading = 'lazy'; img.src = enc(x.p.thumb); img.alt = x.p.file;
      img.style.width = Math.round(76 * x.p.tw / x.p.th) + 'px';
      b.title = x.p.file + ' · 点击和本组放在一起放大对比';
      b.append(img, '组 ' + x.g.gid + (x.g.single ? '' : ' 的 ' + x.p.label + ' 号') + (kept ? ' ✔' : ' 落选'));
      b.addEventListener('click', () => { b.blur(); compareRefs(g, x.p); });
      box.append(b);
    }
    return box;
  }

  function toggle(g, p) {
    if (D.readonly) return;
    const k = String(g.gid), cur = state[k];
    remember([g]);
    if (cur.has(p.file)) cur.delete(p.file); else cur.add(p.file);
    touched.add(k);
    if (!V.open) last = g.gid;
    persist();
    refreshAll(g);
    stats();
    if (V.open) refreshViewerCaptions();
  }

  function card(g) {
    const k = String(g.gid), cur = state[k], ai = aiSet(g);
    const box = el('section', 'group' + (g.single ? ' single' : ''));
    const head = el('div', 'gh');
    head.append(el('b', null, groupName(g) + g.gid));
    if (!g.single) head.append(el('span', 'muted', g.photos.length + ' 张 · 保留 ' + cur.size + ' 张'));
    head.append(...groupTags(g));
    box.append(head);
    const row = el('div', 'photos');
    for (const p of g.photos) {
      const kept = cur.has(p.file);
      const t = el('div', 'ph' + (kept ? ' keep' : ''));
      const imgbox = el('div', 'imgbox');
      const img = el('img');
      img.loading = 'lazy'; img.src = enc(p.thumb); img.alt = p.file;
      const badges = el('div', 'badges');
      badges.append(el('span', 'b n', String(p.label)));
      if (p.near) badges.append(el('span', 'b d', '相近'));
      if (p.local_keep) badges.append(el('span', 'b l', '本地'));
      if (ai && ai.has(p.file)) badges.append(el('span', 'b a', 'AI'));
      const zoom = el('button', 'zoombtn', '🔍');
      zoom.title = '在本页放大查看(也可以鼠标悬停在照片上按空格)';
      zoom.addEventListener('click', e => { e.stopPropagation(); zoom.blur(); openViewer(g, p); });
      imgbox.append(img, badges, el('div', 'state', kept ? '✔ 保留' : '落选'), zoom);
      const meta = el('div', 'meta');
      const a = el('a', null, p.file);
      a.href = fullUrl(p) || enc(p.thumb); a.target = '_blank';
      a.title = '点击在本页放大查看; Ctrl+点击在新标签页打开';
      a.addEventListener('click', e => {
        e.stopPropagation();
        if (e.ctrlKey || e.metaKey || e.shiftKey) return;
        e.preventDefault(); a.blur(); openViewer(g, p);
      });
      meta.append(a, el('div', 'muted', metaText(g, p)));
      if (p.flags.length) meta.append(el('div', 'flag', '⚠ 疑似问题: ' + p.flags.join(' / ')));
      t.append(imgbox, meta);
      t.addEventListener('mouseenter', () => { hovered = { g: g, p: p }; });
      t.addEventListener('mouseleave', () => { if (hovered && hovered.p === p) hovered = null; });
      if (!D.readonly) t.addEventListener('click', () => toggle(g, p));
      row.append(t);
    }
    box.append(row);
    if (g.ai && g.ai.reason) {
      const r = el('div', 'reason');
      r.append(...reasonNodes(g));
      if (refIds(g).length) r.append(refThumbs(g));
      box.append(r);
    }
    return box;
  }

  function refreshAll(g) {  // 提到这一组的卡片上有它的小图, 一起更新
    for (const x of [g].concat(usedBy[String(g.gid)] || [])) refresh(x);
  }
  function refresh(g) {
    const k = String(g.gid);
    if (!cards[k] || !cards[k].isConnected) return;
    const fresh = card(g);
    cards[k].replaceWith(fresh); cards[k] = fresh;
  }

  function render() {
    const list = $('list');
    list.textContent = '';
    let shown = 0;
    for (const g of D.groups) {
      if (!visible(g)) continue;
      cards[String(g.gid)] = card(g); list.append(cards[String(g.gid)]); shown++;
    }
    if (!shown) list.append(el('p', 'muted', '当前筛选条件下没有组。'));
    stats();
  }

  function stats() {
    let total = 0, kept = 0;
    for (const g of D.groups) { total += g.photos.length; kept += state[String(g.gid)].size; }
    fillFilter();
    $('stats').textContent = '共 ' + D.groups.length + ' 组 / ' + total + ' 张, 当前保留 ' + kept + ' 张'
      + (D.readonly ? '' : ' · 点击照片切换保留/落选') + ' · 点 🔍、文件名或悬停按空格可在本页放大查看'
      + (D.readonly || !HTTP ? '' : ' · 改动会自动存成草稿, 中途退出也不会丢');
  }

  // ---------------- 页内看图层 ----------------
  // 先显示缩略图, 显示尺寸需要更多像素时再加载原图; 并排时几张照片的缩放和平移位置同步, 方便对比细节。
  const V = { open: false, mode: 'compare', pref: null, refs: false, items: [], groups: [], gi: 0, pi: 0, m: 1, cx: 0.5, cy: 0.5, panes: [] };
  const preloaded = [];
  let hovered = null;

  function fullUrl(p) {
    if (/\.(jpe?g|png|webp)$/i.test(p.file)) return enc(D.orig_prefix + '/' + p.at);
    return HTTP ? D.orig_prefix + '/__preview__?f=' + encodeURIComponent(p.at) : null;  // RAW: 由本地服务取内嵌的全尺寸预览
  }
  const curGroup = () => V.groups[V.gi];
  const defaultMode = g => (g.photos.length >= 2 && g.photos.length <= 4 ? 'compare' : 'single');
  const dpr = () => window.devicePixelRatio || 1;
  const refsOn = g => V.refs && refIds(g).length > 0;
  const shownItems = () => (V.mode === 'compare' ? V.items : [V.items[V.pi]]);
  function resetZoom() { V.m = 1; V.cx = 0.5; V.cy = 0.5; V.hundred = false; }

  function enter(gi, p, mode) {  // p: 先看哪一张; mode 省略时自动选
    V.gi = gi;
    const g = curGroup();
    noteLast(g);
    const top = Math.max(...g.photos.map(q => q.label));  // 本组照片用组内编号(和理由里的"2 号"一致), 别的组的接着往下排
    V.items = g.photos.map(q => ({ g: g, p: q, no: q.label }))
      .concat(refsOn(g) ? refItems(g).map((x, i) => ({ g: x.g, p: x.p, no: top + 1 + i })) : []);
    V.pi = Math.max(0, V.items.findIndex(x => x.p === p));
    V.mode = refsOn(g) ? 'compare' : (mode || V.pref || defaultMode(g));
    showViewer();
  }

  function openViewer(g, p, refs) {
    V.groups = D.groups.filter(visible);
    if (V.groups.indexOf(g) < 0) V.groups = [g];
    V.refs = !!refs;
    resetZoom();
    V.open = true;
    $('viewer').hidden = false;
    document.body.style.overflow = 'hidden';
    enter(V.groups.indexOf(g), p);
  }

  function compareRefs(g, p) {
    if (!V.open) { openViewer(g, p, true); return; }
    V.refs = true; resetZoom(); enter(V.gi, p);
  }

  function toggleRefs() {
    const g = curGroup();
    if (!refIds(g).length) return;
    V.refs = !V.refs; resetZoom(); enter(V.gi, V.items[V.pi].p);
  }

  function closeViewer() {
    const c = cards[String(curGroup().gid)];
    V.open = false; V.panes = [];
    $('viewer').hidden = true; $('vPanes').textContent = '';
    document.body.style.overflow = '';
    if (c && c.isConnected) c.scrollIntoView({ block: 'nearest' });
  }

  function bestCols(ps) {
    // 选让每张照片显示面积最大的列数
    const box = $('vPanes'), W = box.clientWidth - 12, H = box.clientHeight - 12;
    const a = (ps[0].tw || 4) / (ps[0].th || 3);
    let best = 1, bestArea = 0;
    for (let c = 1; c <= ps.length; c++) {
      const r = Math.ceil(ps.length / c), w = W / c - 6, h = H / r - 36;
      const iw = Math.max(0, Math.min(w, h * a)), area = iw * iw / a;
      if (area > bestArea + 1) { best = c; bestArea = area; }
    }
    return best;
  }

  function showViewer() {
    const g = curGroup(), items = shownItems(), ps = items.map(x => x.p), multi = V.items.length > 1;
    $('vTitle').textContent = groupName(g) + g.gid + (g.single ? '' : ' · ' + g.photos.length + ' 张')
      + (refsOn(g) ? ' · 对比组 ' + refIds(g).join('、') : '');
    $('vPos').textContent = '第 ' + (V.gi + 1) + ' / ' + V.groups.length + ' 组'
      + (V.mode === 'single' && multi ? ' · 第 ' + (V.pi + 1) + ' / ' + V.items.length + ' 张' : '');
    $('vMode').textContent = V.mode === 'compare' && multi ? '单张查看 (C)' : '并排对比 (C)';
    $('vMode').disabled = !multi;
    $('vRefs').hidden = !refIds(g).length;
    $('vRefs').textContent = V.refs ? '只看本组 (R)' : '和提到的组对比 (R)';
    $('vReason').textContent = '';
    if (g.ai && g.ai.reason) $('vReason').append(...reasonNodes(g));
    const byGroup = V.mode === 'compare' && multi;
    $('vPrev').disabled = V.gi === 0 && (byGroup || V.pi === 0);
    $('vNext').disabled = V.gi === V.groups.length - 1 && (byGroup || V.pi === V.items.length - 1);
    const box = $('vPanes');
    box.textContent = '';
    const cols = bestCols(ps);
    box.style.gridTemplateColumns = 'repeat(' + cols + ', minmax(0,1fr))';
    box.style.gridTemplateRows = 'repeat(' + Math.ceil(ps.length / cols) + ', minmax(0,1fr))';
    V.panes = items.map(makePane);
    V.panes.forEach(pn => box.append(pn.el));
    refreshViewerCaptions();
    layoutAll();
    prefetch();
  }

  function makePane(item) {
    const p = item.p;
    const pn = { g: item.g, p: p, el: el('div', 'vpane'), cap: el('div', 'vcap'), stage: el('div', 'vstage'),
                 img: el('img'), zl: el('span', 'vzoom'), full: fullUrl(p), fullReq: false, hasFull: false,
                 nw: p.tw || 4, nh: p.th || 3 };
    pn.img.alt = p.file; pn.img.draggable = false; pn.img.src = enc(p.thumb);
    pn.stage.append(pn.img, pn.zl);
    pn.el.append(pn.cap, pn.stage);
    bindStage(pn);
    return pn;
  }

  function markCurrent() {
    V.panes.forEach(pn => pn.el.classList.toggle('cur', V.panes.length > 1 && pn.p === V.items[V.pi].p));
  }

  function refreshViewerCaptions() {
    const tags = $('vTags');
    tags.textContent = '';
    tags.append(...groupTags(curGroup()));
    for (const pn of V.panes) {
      const g = pn.g, p = pn.p, kept = state[String(g.gid)].has(p.file), cap = pn.cap, ai = aiSet(g);
      const no = V.items.find(x => x.p === p).no;
      pn.el.classList.toggle('keep', kept);
      cap.textContent = '';
      cap.append(el('span', 'b n', String(no)));
      if (V.refs && V.items.some(x => x.g !== g)) cap.append(el('b', null, '组 ' + g.gid + (g === curGroup() ? '(本组)' : '')));
      if (p.near) cap.append(el('span', 'b d', '相近'));
      if (p.local_keep) cap.append(el('span', 'b l', '本地'));
      if (ai && ai.has(p.file)) cap.append(el('span', 'b a', 'AI'));
      cap.append(el('span', 'vname', p.file), el('span', 'vshot', p.shot || ''), el('span', 'vmeta', metaText(g, p)));
      if (p.flags.length) cap.append(el('span', 'flag', '⚠ ' + p.flags.join(' / ')));
      if (!pn.full) cap.append(el('span', 'vmeta', '(RAW/HEIC 只能显示缩略图; 用 review 命令打开本页可看大图)'));
      const btn = el('button', 'vkeep' + (kept ? ' on' : ''), kept ? '✔ 保留' : '落选');
      btn.title = '切换保留/落选' + (no <= 9 ? ' (数字键 ' + no + ')' : '');
      btn.disabled = !!D.readonly;
      btn.addEventListener('click', e => { e.stopPropagation(); btn.blur(); toggle(g, p); });
      cap.append(btn);
    }
    markCurrent();
  }

  function geom(pn, m) {
    const pw = pn.stage.clientWidth, ph = pn.stage.clientHeight;
    const s = Math.min(pw / pn.nw, ph / pn.nh) * m, W = pn.nw * s, H = pn.nh * s;
    const x = W <= pw ? (pw - W) / 2 : Math.min(0, Math.max(pw - W, pw / 2 - V.cx * W));
    const y = H <= ph ? (ph - H) / 2 : Math.min(0, Math.max(ph - H, ph / 2 - V.cy * H));
    return { pw: pw, ph: ph, s: s, W: W, H: H, x: x, y: y };
  }

  function layoutPane(pn) {
    const q = geom(pn, V.m);
    if (!q.pw || !q.ph) return;
    const im = pn.img;
    im.style.width = pn.nw + 'px';
    im.style.height = pn.nh + 'px';
    im.style.transform = 'translate(' + q.x + 'px,' + q.y + 'px) scale(' + q.s + ')';
    pn.el.classList.toggle('zoomed', V.m > 1.001);
    if (pn.full && !pn.fullReq && q.W * dpr() > pn.nw * 1.05) loadFull(pn);
    const ow = pn.hasFull ? pn.nw : pn.p.ow;
    pn.zl.textContent = ow ? '原图 ' + Math.round(q.W * dpr() / ow * 100) + '%' : '';
  }
  function layoutAll() { V.panes.forEach(layoutPane); }

  function loadFull(pn) {
    pn.fullReq = true;
    pn.el.classList.add('loading');
    const im = new Image();
    im.alt = pn.p.file; im.draggable = false;
    im.onload = () => {
      pn.el.classList.remove('loading');
      if (V.panes.indexOf(pn) < 0) return;
      pn.nw = im.naturalWidth; pn.nh = im.naturalHeight; pn.hasFull = true;
      pn.img.replaceWith(im); pn.img = im;
      if (V.hundred && !pn.p.ow) {  // RAW 的尺寸要加载后才知道, 之前的"100%"是估计的
        V.hundred = false; V.m = target100(pn); clampCenter(pn); layoutAll();
      } else layoutPane(pn);
    };
    im.onerror = () => {
      pn.el.classList.remove('loading');
      if (V.panes.indexOf(pn) >= 0) pn.cap.append(el('span', 'flag', '原图加载失败(文件可能已被移动)'));
    };
    im.src = pn.full;
  }

  function clampCenter(pn) {
    const q = geom(pn, V.m);
    V.cx = q.W <= q.pw ? 0.5 : Math.min(1 - q.pw / (2 * q.W), Math.max(q.pw / (2 * q.W), V.cx));
    V.cy = q.H <= q.ph ? 0.5 : Math.min(1 - q.ph / (2 * q.H), Math.max(q.ph / (2 * q.H), V.cy));
  }

  function target100(pn) {
    // 原图 1 个像素对应屏幕 1 个物理像素时, 相对"适应窗口"的放大倍数
    const pw = pn.stage.clientWidth, ph = pn.stage.clientHeight;
    const ow = pn.hasFull ? pn.nw : (pn.p.ow || pn.nw * 4), oh = pn.hasFull ? pn.nh : (pn.p.oh || pn.nh * 4);
    return Math.max(1.5, Math.max(ow / pw, oh / ph) / dpr());
  }

  function zoomAt(pn, mx, my, newM) {
    // 缩放后让鼠标下的那一点保持不动
    const q0 = geom(pn, V.m);
    const u = Math.min(1, Math.max(0, (mx - q0.x) / q0.W)), v = Math.min(1, Math.max(0, (my - q0.y) / q0.H));
    V.m = Math.min(Math.max(newM, 1), Math.max(4, target100(pn) * 3));
    if (V.m <= 1.001) { resetZoom(); layoutAll(); return; }
    const q1 = geom(pn, V.m);
    V.cx = (q1.pw / 2 - (mx - u * q1.W)) / q1.W;
    V.cy = (q1.ph / 2 - (my - v * q1.H)) / q1.H;
    clampCenter(pn);
    layoutAll();
  }

  function bindStage(pn) {
    const st = pn.stage;
    st.addEventListener('mousedown', e => {
      if (e.button !== 0) return;
      e.preventDefault();
      const i = V.items.findIndex(x => x.p === pn.p);
      if (i >= 0) { V.pi = i; markCurrent(); }
      const r = st.getBoundingClientRect();
      const d = { x: e.clientX, y: e.clientY, cx: V.cx, cy: V.cy, moved: false };
      const move = ev => {
        const dx = ev.clientX - d.x, dy = ev.clientY - d.y;
        if (!d.moved && Math.abs(dx) + Math.abs(dy) < 5) return;
        d.moved = true;
        if (V.m <= 1.001) return;
        const q = geom(pn, V.m);
        V.cx = d.cx - dx / q.W; V.cy = d.cy - dy / q.H;
        clampCenter(pn);
        layoutAll();
      };
      const up = ev => {
        window.removeEventListener('mousemove', move);
        window.removeEventListener('mouseup', up);
        if (d.moved) return;
        if (V.m > 1.001) { resetZoom(); layoutAll(); }
        else { zoomAt(pn, ev.clientX - r.left, ev.clientY - r.top, target100(pn)); V.hundred = !pn.hasFull; }
      };
      window.addEventListener('mousemove', move);
      window.addEventListener('mouseup', up);
    });
    st.addEventListener('wheel', e => {
      e.preventDefault();
      V.hundred = false;
      const r = st.getBoundingClientRect();
      zoomAt(pn, e.clientX - r.left, e.clientY - r.top, V.m * (e.deltaY < 0 ? 1.25 : 0.8));
    }, { passive: false });
  }

  function step(d) {
    if (V.mode === 'compare' && V.items.length > 1) { stepGroup(d); return; }
    const pi = V.pi + d, gi = V.gi + d;
    if (pi >= 0 && pi < V.items.length) { V.pi = pi; showViewer(); return; }  // 同一组内翻看时保持缩放位置, 便于逐张对比同一处细节
    if (gi < 0 || gi >= V.groups.length) return;
    const ps = V.groups[gi].photos;
    resetZoom();
    enter(gi, d < 0 ? ps[ps.length - 1] : ps[0], V.mode);
  }

  function stepGroup(d) {
    const gi = V.gi + d;
    if (gi < 0 || gi >= V.groups.length) return;
    resetZoom();
    enter(gi);
  }

  function toggle100() {
    const pn = V.panes.find(x => x.p === V.items[V.pi].p) || V.panes[0];
    if (V.m > 1.001) { resetZoom(); layoutAll(); }
    else { zoomAt(pn, pn.stage.clientWidth / 2, pn.stage.clientHeight / 2, target100(pn)); V.hundred = !pn.hasFull; }
  }

  function switchMode() {
    if (V.items.length < 2) return;
    V.mode = V.mode === 'compare' ? 'single' : 'compare';
    if (!refsOn(curGroup())) V.pref = V.mode;
    showViewer();
  }

  function prefetch() {
    // 预先加载接下来要看的原图, 翻页时不用等
    const ng = V.groups[V.gi + 1], next = [];
    if (V.mode === 'compare' && V.items.length > 1) {
      const ps = ng ? ng.photos.concat(refsOn(ng) ? refItems(ng).map(x => x.p) : []) : [];
      if (ps.length <= 2) next.push(...ps);
    } else if (V.items[V.pi + 1]) next.push(V.items[V.pi + 1].p);
    else if (ng) next.push(ng.photos[0]);
    for (const p of next) {
      const u = fullUrl(p);
      if (!u || preloaded.some(im => im.dataset.u === u)) continue;
      const im = new Image();
      im.dataset.u = u; im.src = u;
      preloaded.push(im);
      if (preloaded.length > 6) preloaded.shift();
    }
  }

  document.addEventListener('keydown', e => {
    if ((e.ctrlKey || e.metaKey) && !e.altKey && !e.shiftKey && (e.key === 'z' || e.key === 'Z')) {
      e.preventDefault(); undo(); return;
    }
    if (e.ctrlKey || e.altKey || e.metaKey) return;
    const tag = e.target && e.target.tagName;
    if (tag === 'INPUT' || tag === 'TEXTAREA') return;
    if (!V.open) {
      // 鼠标停在照片上时, 即使焦点还在筛选下拉框或按钮上, 空格也用来打开看图层
      if (e.key === ' ' && hovered) {
        e.preventDefault();
        if (document.activeElement && document.activeElement.blur) document.activeElement.blur();
        openViewer(hovered.g, hovered.p);
      }
      return;
    }
    const k = e.key;
    if (k === 'Escape' || k === ' ') closeViewer();
    else if (k === 'ArrowRight') step(1);
    else if (k === 'ArrowLeft') step(-1);
    else if (k === 'ArrowDown' || k === 'PageDown') stepGroup(1);
    else if (k === 'ArrowUp' || k === 'PageUp') stepGroup(-1);
    else if (k === 'Enter') { if (tag === 'BUTTON' || tag === 'A') return; toggle100(); }
    else if (k === 'c' || k === 'C') switchMode();
    else if (k === 'z' || k === 'Z') { resetZoom(); layoutAll(); }
    else if (k === 'r' || k === 'R') toggleRefs();
    else if (k === 'k' || k === 'K') toggle(V.items[V.pi].g, V.items[V.pi].p);
    else if (/^[1-9]$/.test(k)) {
      const x = V.items.find(y => y.no === Number(k));
      if (!x) return;
      toggle(x.g, x.p);
    } else return;
    e.preventDefault();
  });
  const vbtn = (id, fn) => $(id).addEventListener('click', e => { e.currentTarget.blur(); fn(); });
  vbtn('undo', undo);
  vbtn('vUndo', undo);
  vbtn('vPrev', () => step(-1));
  vbtn('vNext', () => step(1));
  vbtn('vRefs', toggleRefs);
  vbtn('vMode', switchMode);
  vbtn('vFit', () => { resetZoom(); layoutAll(); });
  vbtn('vClose', closeViewer);
  window.addEventListener('resize', () => { if (V.open) layoutAll(); });

  $('root').textContent = D.root;
  $('filter').addEventListener('change', e => { filter = e.target.value; render(); });
  $('useAi').addEventListener('click', () => {
    remember(D.groups);
    for (const g of D.groups) { const k = String(g.gid); state[k] = recommended(g); touched.add(k); }
    persist(); render(); msg('已全部采用 AI 推荐(没有 AI 结论的组用本地推荐), 点错了可以撤销');
  });
  $('useLocal').addEventListener('click', () => {
    remember(D.groups);
    for (const g of D.groups) { const k = String(g.gid); state[k] = localSet(g); touched.add(k); }
    persist(); render(); msg('已全部采用本地推荐, 点错了可以撤销');
  });
  $('save').addEventListener('click', async () => {
    const keep = {};
    for (const g of D.groups) keep[String(g.gid)] = [...state[String(g.gid)]];
    if (HTTP) {
      clearTimeout(draftTimer);  // 保存成功后服务就退出, 草稿由它删掉
      try {
        const r = await post('save', keep);
        const res = await r.json();
        if (!res.ok) throw new Error(res.error || ('HTTP ' + r.status));
        clearDraft();
        lock();  // 服务已经退出, 再点选也存不下来
        render();
        msg('已保存, 本页已锁定。下一步: 回命令行运行 apply; 还想改就重新运行 review, 会接着这次的结果', true);
      } catch (e) {
        msg('保存失败: ' + e.message + '(若命令行已退出, 请重新运行 review)', false);
      }
    } else {
      const text = JSON.stringify({ tool: 'shotpick', root: D.root, manifest_created: D.created,
                                    saved_at: new Date().toISOString(), keep: keep }, null, 1);
      const a = document.createElement('a');
      a.href = URL.createObjectURL(new Blob([text], { type: 'application/json' }));
      a.download = 'final_decisions.json';
      document.body.append(a); a.click(); a.remove();
      clearDraft();
      msg('已下载 final_decisions.json 到浏览器下载目录, apply 会自动找到它', true);
    }
  });
  function lock() {
    D.readonly = true;
    document.body.classList.add('readonly');
    ['useAi', 'useLocal', 'undo', 'vUndo', 'resume', 'save'].forEach(id => { $(id).hidden = true; });
  }
  if (D.readonly) { lock(); msg('本页为已执行 copy/move 后的结果, 仅供查看'); }
  else if (resumed) msg('已接着上次没保存的修改');
  else if (D.final) msg('已载入上次保存的决定, 可以继续改, 改完再点一次保存');
  if (!D.readonly && byId[last]) {
    const g = byId[last], b = $('resume');
    b.textContent = '接着上次看: 组 ' + g.gid + ' ›';
    b.hidden = false;
    b.addEventListener('click', () => {
      b.hidden = true;
      if (!visible(g)) { filter = 'all'; render(); }
      cards[String(g.gid)].scrollIntoView({ block: 'center' });
    });
  }
  render();
})();
</script>
</body></html>
"""


# 理由里提到的别的组: "组 27"、"组 19、20"、"组 12–14"、"组 5（P1010234）和组 8"。"每组 3 张"、"本组 2 号"不是
_REF_NUM = r"\d+(?!\d|\.\d|\s*(?:号|张|幅|秒|个|倍|%|％))(?:\s*[（(][A-Za-z_]+\d+[）)])?"
_REF_RANGE = "~～–—至到-"  # 要放进方括号, 减号必须在最后
_GROUP_REF = re.compile(rf"组\s*{_REF_NUM}(?:\s*[、和及与或/{_REF_RANGE}]\s*(?:组\s*)?{_REF_NUM})*")


def split_reason(text: str, gid: int, known) -> Tuple[list, List[int]]:
    """把理由拆成 [文字, [组号, 文字], 文字, ...], 供审阅页把提到的组做成链接; 另返回提到的组号(不含本组, 不重复)。"""
    parts, refs, pos = [], [], 0
    for m in _GROUP_REF.finditer(text):
        prev, prev_end = None, 0
        for n in re.finditer(r"(?:组\s*)?(?<![A-Za-z_\d])(\d+)", m.group()):
            k, start, end = int(n.group(1)), m.start() + n.start(), m.start() + n.end()
            if prev is not None and 0 < k - prev <= 20 and text[prev_end:start].strip() in list(_REF_RANGE):
                refs += range(prev + 1, k)
            if k in known and k != gid:
                parts += [text[pos:start], [k, text[start:end]]]
                pos = end
                refs.append(k)
            prev, prev_end = k, end
    return [p for p in parts + [text[pos:]] if p], [k for k in dict.fromkeys(refs) if k in known and k != gid]


def surviving(picks, g: Group, review_dir: Path) -> List[str]:
    """推荐保留的照片里还在的那些。推荐的都已经删掉时按现在的位置算(不在 review/ 里的就是留着的),
    不能因为推荐的没了就建议把用户留下的也删掉。"""
    here = [p for p in g.photos if p.path.exists()]
    left = [p.path.name for p in here if p.path.name in picks]
    return left if left or not picks else [p.path.name for p in here if p.path.parent != review_dir]


def write_review_html(root: Path, rep_dir: Path, manifest: dict, groups: List[Group],
                      readonly: bool = False, ocfg: Optional[dict] = None) -> Path:
    ai, problems = load_ai_decisions(rep_dir, groups)
    for m in problems:
        print(f"  ! AI 结论文件问题: {m}")
    review_dir = photo_dirs(root, ocfg or DEFAULT_CONFIG["output"])[2]
    keep_n = manifest["keep_per_group"]
    ai_keep = {g.gid: surviving(ai[g.gid]["keep"], g, review_dir) for g in groups if g.gid in ai}
    local = {g.gid: surviving([p.path.name for p in g.photos if is_local_keep(p, keep_n)], g, review_dir) for g in groups}
    groups = [left for g in groups if (left := present(g)).photos]  # 已经删掉的照片不再显示
    names = {g.gid: {p.path.name for p in g.photos} for g in groups}

    def saved_keep(d) -> Optional[dict]:
        if not _belongs(d, manifest):
            return None
        return {str(k): [n for n in d["keep"][str(k)] if n in here] for k, here in names.items() if str(k) in d["keep"]}

    dd = _read_json(rep_dir / DRAFT_FILE)
    final = saved_keep(_read_json(rep_dir / FINAL_FILE))
    draft = saved_keep(dd) if not readonly else None
    last = dd.get("last") if draft is not None else None  # 上次看到哪一组

    def info(p: Photo) -> dict:
        # 缩略图尺寸用于预先排版; 原图尺寸用于"放大到 100%"。RAW 的大图尺寸要等加载后才知道。
        tw, th = image_info(rep_dir / "thumbs" / thumb_name(p.path))[0] or (4, 3)
        size, shot = image_info(p.path)
        ow, oh = size or (None, None)
        return {"tw": tw, "th": th, "ow": ow, "oh": oh, "shot": shot}

    photos = [p for g in groups for p in g.photos]
    with ThreadPoolExecutor(8) as pool:  # 时间都花在等硬盘上, 同时读几个快得多
        infos = dict(zip((p.path for p in photos), pool.map(info, photos)))

    def ai_data(gid: int) -> Optional[dict]:
        d = ai.get(gid)
        if not d:
            return None
        parts, refs = split_reason(d["reason"], gid, names)
        return {"keep": ai_keep[gid], "reason": d["reason"], "source": d["source"],
                "parts": parts, "refs": refs}

    data = {
        "root": manifest["root"],
        "created": manifest["created"],
        "readonly": readonly,
        "final": final,
        "draft": draft,
        "last": last if last in names else None,
        "orig_prefix": Path(os.path.relpath(root, rep_dir)).as_posix(),
        "groups": [{
            "gid": g.gid,
            "single": g.single,
            "versions": g.versions,
            "ambiguous": g.ambiguous,
            "need": g.needs_judgment,
            "ai": ai_data(g.gid),
            "photos": [{
                "file": p.path.name,
                "at": p.path.relative_to(root).as_posix(),
                "label": p.local_rank,
                "near": p.near,
                "thumb": f"thumbs/{thumb_name(p.path)}",
                **infos[p.path],
                "time": p.dt.strftime("%H:%M:%S"),
                "sharpness": round(p.sharpness),
                "exposure": round(p.exposure_penalty, 3),
                "aesthetic": None if p.aesthetic is None else round(p.aesthetic, 2),
                "tech": None if p.tech_quality is None else round(p.tech_quality, 2),
                "flags": p.flags,
                "score": round(p.local_score, 2),
                "local_keep": p.path.name in local[g.gid],
            } for p in g.ranked()],
        } for g in groups],
    }
    payload = json.dumps(data, ensure_ascii=False).replace("<", "\\u003c")  # AI 理由里的 </script>、<!-- 不能提前结束脚本
    out = rep_dir / REVIEW_HTML
    out.write_text(REVIEW_TEMPLATE.replace("__DATA__", payload), encoding="utf-8")
    return out


def serve_review(root: Path, rep_dir: Path, manifest: dict, open_browser: bool, port: int,
                 next_hint: bool = True, ocfg: Optional[dict] = None) -> bool:
    """在 127.0.0.1 上临时开一个只读照片目录的小服务器, 审阅页点"保存"即写入 final_decisions.json。
    返回是否已保存(Ctrl+C 放弃时为 False)。
    网址里带一段随机字符, 不知道它的网页和程序读不到照片, 也不能保存; 同时避免浏览器把上一个文件夹里
    同名照片的缓存拿来显示。"""
    import functools
    import http.server
    import secrets
    import socketserver
    import webbrowser
    from collections import OrderedDict
    from urllib.parse import parse_qs, quote, urlparse

    saved = threading.Event()
    final_path, draft_path = rep_dir / FINAL_FILE, rep_dir / DRAFT_FILE
    dirs = photo_dirs(root, ocfg or DEFAULT_CONFIG["output"])
    write_lock = threading.Lock()
    prefix = "/" + secrets.token_urlsafe(9)
    previews: "OrderedDict[str, bytes]" = OrderedDict()  # 最近生成的 RAW 大图, 来回翻看时不必重新解码
    previews_lock = threading.Lock()

    class Server(http.server.ThreadingHTTPServer):
        # Windows 上开着这个选项时, 两个程序可以同时占用同一个端口, 请求不知道会到哪一个
        allow_reuse_address = sys.platform != "win32"

        def server_bind(self):
            # HTTPServer 会顺便反查本机的域名, 有的 Mac 上要等几秒到几十秒才返回; 这里用不到, 跳过
            socketserver.TCPServer.server_bind(self)
            self.server_name, self.server_port = self.server_address[:2]

        def handle_error(self, request, client_address):
            if isinstance(sys.exc_info()[1], ConnectionError):
                return  # 快速翻页时浏览器会取消还没传完的大图, 不必打印报错
            super().handle_error(request, client_address)

    class Handler(http.server.SimpleHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def inside(self) -> bool:
            """去掉网址里的随机前缀; 前缀不对的一律 404。"""
            if not self.path.startswith(prefix + "/"):
                self.send_error(404)
                return False
            self.path = self.path[len(prefix):]
            return True

        def do_GET(self):
            if not self.inside():
                return
            if self.path.startswith("/__preview__"):
                self.send_raw_preview()
            else:
                super().do_GET()

        def do_HEAD(self):
            if self.inside():
                super().do_HEAD()

        def list_directory(self, path):
            self.send_error(404)

        def send_raw_preview(self):
            """浏览器显示不了 RAW, 实时取出内嵌的全尺寸预览并按方向转正后返回。只接受照片文件夹和 keep/ review/ 里的文件。"""
            name = parse_qs(urlparse(self.path).query).get("f", [""])[0]
            src = Path(os.path.normpath(root / name))
            if src.parent not in dirs or not src.is_file():
                self.send_error(404)
                return
            with previews_lock:
                body = previews.get(name)
            if body is None:
                img = load_preview(src, 100_000)
                if img is None:
                    self.send_error(404)
                    return
                buf = io.BytesIO()
                img.save(buf, "JPEG", quality=92)
                body = buf.getvalue()
                with previews_lock:
                    previews[name] = body
                    while len(previews) > 8:
                        previews.popitem(last=False)
            self.send_response(200)
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "max-age=3600")
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            if not self.inside():
                return
            if self.path not in ("/__save__", "/__draft__"):
                self.send_error(404)
                return
            final = self.path == "/__save__"
            ok = False
            try:
                n = int(self.headers.get("Content-Length", 0))
                data = json.loads(self.rfile.read(n).decode("utf-8"))
                if not _belongs(data, manifest):
                    raise ValueError("数据与当前分析结果不匹配, 请刷新页面")
                with write_lock:
                    if final:
                        old = _read_json(final_path)
                        if _belongs(old, manifest):  # 照片都已删掉的组不在页面上, 保留以前的决定
                            data["keep"] = {**old["keep"], **data["keep"]}
                        _write_json(final_path, data)
                        draft_path.unlink(missing_ok=True)
                    elif not saved.is_set():
                        _write_json(draft_path, data)
                ok = True
                body = {"ok": True, "path": str(final_path if final else draft_path)}
            except Exception as e:
                body = {"ok": False, "error": str(e)}
            raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
            self.send_response(200 if ok else 400)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
            if ok and final:
                saved.set()

    handler = functools.partial(Handler, directory=str(root))
    try:
        httpd = Server(("127.0.0.1", port), handler)
    except OSError as e:
        sys.exit(f"端口 {port} 用不了({e}); 换一个, 或去掉 --port 自动选择")
    rel = Path(os.path.relpath(rep_dir / REVIEW_HTML, root)).as_posix()
    url = f"http://127.0.0.1:{httpd.server_address[1]}{prefix}/{quote(rel)}"
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    print(f"[审阅] {url}")
    print("      在浏览器中点选要保留的照片, 点\"保存最终决定\"后本程序自动结束(Ctrl+C 放弃并退出)")
    if open_browser:
        webbrowser.open(url)
    try:
        while not saved.wait(0.5):
            pass
        time.sleep(0.5)
        print(f"      已保存最终决定: {final_path}")
        if next_hint:
            print(f"      下一步: {self_cmd()} apply \"{root}\" --action move")
        return True
    except KeyboardInterrupt:
        print("\n      已退出, 没有保存最终决定。" + ("改过的选择已存为草稿, 下次运行 review 时接着用。" if (_read_json(draft_path) or {}).get("keep") else ""))
        return False
    finally:
        httpd.shutdown()
        httpd.server_close()


# ---------------------------------------------------------------------------
# 执行: 移动 / 复制 + CSV 记录
# ---------------------------------------------------------------------------
def _dir_id(d: Path) -> Optional[tuple]:
    """目录的身份; 不是目录时为 None。"RAW" 和 "raw" 在 Windows 和 macOS 上是同一个目录, 按路径文字比较分不出来。"""
    try:
        if not d.is_dir():
            return None
        st = d.stat()
        return (st.st_dev, st.st_ino) if st.st_ino else (os.path.normcase(str(d.resolve())),)
    except OSError:
        return None


def find_companions(photo: Photo, root: Path, ocfg: dict, cache: Optional[dict] = None) -> List[Path]:
    """跟着照片一起处理的文件: 同名 RAW, 以及照片或 RAW 的修图记录(IMG_1.xmp、IMG_1.JPG.xmp、IMG_1.RW2.xmp)。
    先找原处(根目录和 RAW/), 再找 keep/ 和 review/(以前 apply 过), 照片自己所在的优先; 前面已找到同名 RAW 时不管后面的,
    那是 copy 出来的副本, 或者碰巧同号的另一张。
    按实际目录列表做大小写无关匹配, 避免 Windows 上 .rw2/.RW2 命中同一文件两次。
    cache: 同一次处理中共用的目录索引; 每个目录只列一次, 否则几千张照片时要把目录重复列几千遍。"""
    cache = {} if cache is None else cache
    stem, name = photo.path.stem.lower(), photo.path.name.lower()
    raws, sidecars = _ext_set(ocfg, "raw_extensions"), _ext_set(ocfg, "sidecar_extensions")
    out: List[Path] = []
    seen_dirs = set()
    bases = photo_dirs(root, ocfg)
    for base in bases[:1] + sorted(bases[1:], key=lambda d: d not in photo.path.parents):
        found = {f.name.lower() for f in out} | (set() if base in photo.path.parents else {name})
        for sub in ["", *ocfg["raw_subdirs"]]:
            d = base / sub if sub else base
            dkey = cache.get(str(d), 0)
            if dkey == 0:
                dkey = _dir_id(d)
                cache[str(d)] = dkey
            if dkey is None or dkey in seen_dirs:
                continue
            seen_dirs.add(dkey)
            if dkey not in cache:
                index: Dict[str, List[Tuple[Path, str]]] = {}  # 主文件名 -> [(文件, 它专属的照片文件名; 空=同名即可)]
                with os.scandir(d) as it:
                    for e in it:
                        stem_, ext = os.path.splitext(e.name.lower())
                        if ext not in raws and ext not in sidecars or not e.is_file():
                            continue
                        owner = ""
                        if ext in sidecars:
                            inner, inner_ext = os.path.splitext(stem_)
                            if inner_ext in raws:  # 不处理 RAW 时, 只有"照片本身就是这个 RAW"才带上它
                                stem_, owner = inner, "" if ocfg["pair_raw"] else stem_
                            elif inner_ext in JPEG_EXTS | HEIF_EXTS:
                                stem_, owner = inner, stem_
                        index.setdefault(stem_, []).append((Path(e.path), owner))
                for hits in index.values():
                    hits.sort(key=lambda x: x[0].suffix.lower() not in raws)  # RAW 排在修图记录前面
                cache[dkey] = index
            for f, owner in cache[dkey].get(stem, []):
                if f == photo.path or owner not in ("", name):  # 只有 RAW 的照片本身就是 RAW, 不能把自己再配对一次
                    continue
                if f.name.lower() in found:  # 同名的修图记录, 只有和要处理的 RAW 放在一起的才算
                    if is_raw(f, ocfg) or f.parent not in {x.parent for x in [*out, photo.path] if is_raw(x, ocfg)}:
                        continue
                out.append(f)
    if not ocfg["pair_raw"]:  # RAW 和 RAW 的修图记录(有 RAW 时 IMG_1.xmp 是 RAW 的)都留在原处
        has_raw = any(is_raw(f, ocfg) for f in out) and not is_raw(photo.path, ocfg)
        out = [f for f in out if not is_raw(f, ocfg) and not (has_raw and f.stem.lower() == stem)]
    return out


def plan_moves(groups: List[Group], root: Path, ocfg: dict, action: str,
               whole: frozenset = frozenset(), stay: frozenset = frozenset()) -> List[List[Tuple[Path, Path]]]:
    """要让文件夹变成最终决定的样子, 每张照片需要移动(复制)哪些文件: [[(现在的位置, 目标位置), ...], ...]。
    保留的: JPG 等成片留在原处(在 keep/ review/ 里的放回根目录), RAW 和 RAW 的修图记录进 keep/。
    落选的: 全部直接放进 review/。已经在目标位置的不列出。
    版本组里只要有一张保留, 原图的 RAW 就还有用, 进 keep/, 不跟着落选的原图走。
    复制时、以及 whole 里的照片, 保留的成片也放进 keep/; stay 里的照片连 RAW 也留在原处。"""
    cache: dict = {}
    root_dir, keep_dir, review_dir = photo_dirs(root, ocfg)
    raw_names = [s for s in ocfg["raw_subdirs"] if s] or ["RAW"]
    claimed = {p.path for g in groups for p in g.photos if p.path.exists()}  # 参与评选的照片和已经分给某张照片的文件, 不再当附带文件

    def raw(f: Path) -> bool:
        return is_raw(f, ocfg)

    def in_place(f: Path) -> Path:
        """留在原处; 以前 apply 进 keep/ 或 review/ 的放回根目录。"""
        moved = any(d in f.parents for d in (keep_dir, review_dir))
        return root_dir if moved else f.parent

    def one(g: Group, p: Photo) -> List[Tuple[Path, Path]]:
        here = p.path.exists()  # 原图已经删掉的版本组, 只剩它的 RAW 要安排
        extra = [f for f in find_companions(p, root, ocfg, cache) if f not in claimed]
        claimed.update(extra)
        raws = [f for f in [p.path, *extra] if raw(f)]
        extra.sort(key=lambda f: (not raw(f), not raws or f.parent != raws[0].parent))  # RAW 旁边的修图记录优先算 RAW 的
        keep = here and p.final_keep
        keep_raw = keep or (g.versions and not p.near and not raw(p.path)
                            and any(q.final_keep and not q.near and q.path.exists() for q in g.photos))
        targets, sidecar_done = [], set()
        for f in ([p.path] if here else []) + extra:
            owner = Path(f.stem)  # IMG_1.RW2.xmp -> IMG_1.RW2; IMG_1.xmp -> IMG_1, 有 RAW 时是 RAW 的
            bare = f != p.path and not raw(f) and not raw(owner) and owner.name.lower() != p.path.name.lower()
            if bare and not raw(p.path) and f.name.lower() in sidecar_done:  # RAW 有自己的一份, 这份是 JPG 的
                bare, of_raw = False, False
            else:
                of_raw = raw(f) or f != p.path and raw(owner) or bare and bool(raws)
            if bare:
                sidecar_done.add(f.name.lower())
            if not here and not of_raw:
                continue
            if p.path in stay:
                d = in_place(f)
            elif keep_raw if of_raw else keep:
                d = keep_dir if of_raw or action == "copy" or p.path in whole else in_place(f)
            else:
                d = review_dir
            targets.append((f, d))
        moves = []
        taken = {str(f).lower() for f, d in targets if f.parent == d}  # 已经在目标位置的不动
        for f, d in targets:
            if f.parent == d:
                continue
            dst = d / f.name
            if str(dst).lower() in taken:  # 根目录和 RAW/ 里各有一个同名文件: 后一个放进 RAW 子文件夹(以后还找得到), 不覆盖
                dst = d / next((s for s in raw_names if s.lower() == f.parent.name.lower()), raw_names[0]) / f.name
            taken.add(str(dst).lower())
            if dst != f:
                moves.append((f, dst))
        return moves

    todo = [(g, p) for g in groups for p in g.photos
            if p.path.exists() or g.versions and not p.near and not raw(p.path)]
    # 同名的两张照片(如 a.jpg 和 a.heic)共用一个 RAW: 只要有一张保留, RAW 就跟着保留的那张, 所以先处理保留的
    todo.sort(key=lambda x: not (x[1].final_keep and x[1].path.exists()))
    return [moves for g, p in todo if (moves := one(g, p))]


def apply_actions(groups: List[Group], root: Path, ocfg: dict, action: str,
                  whole: frozenset = frozenset(), stay: frozenset = frozenset()) -> bool:
    """返回有没有要处理的文件。whole / stay 见 plan_moves(只有以前的植物模式分析的文件夹用到)。"""
    photos = [p for g in groups for p in g.photos]
    missing = sum(not p.path.exists() for p in photos)
    if missing:
        print(f"  ! {missing} 张照片已不在文件夹里(多半已经删掉), 将跳过")
    plan = plan_moves(groups, root, ocfg, action, whole, stay)
    _, keep_dir, review_dir = photo_dirs(root, ocfg)

    def count(d: Optional[Path]) -> int:
        return sum((dst.parent == root) if d is None else (d in dst.parents) for moves in plan for _, dst in moves)

    def leftovers():
        report_unmanaged(unmanaged_files(root, ocfg, [p.path.name for p in photos]),
                         "根目录里另有 {n} 个文件没参与评选, 没有处理")

    what = ", ".join(f"{name} {n} 个文件" for name, n in (
        (f"{keep_dir.name}/", count(keep_dir)), (f"{review_dir.name}/", count(review_dir)), ("放回根目录", count(None))) if n)
    if action == "copy":
        rule = "选中的 -> {k}/ , 落选的 -> {r}/ , 原件不动"
    elif ocfg["pair_raw"]:
        rule = "保留的 JPG 留在原处, RAW -> {k}/ ; 落选的 JPG 和 RAW -> {r}/"
    else:
        rule = "保留的 JPG 留在原处; 落选的 -> {r}/ ; JPG 的同名 RAW 不处理"
    rule = rule.format(k=keep_dir.name, r=review_dir.name)
    demoted = [src for moves in plan for src, dst in moves
               if is_raw(src, ocfg) and keep_dir in src.parents and review_dir in dst.parents]
    if action == "report":
        print(f"[执行] action=report, 只预览不动文件({rule}): {'将移动 ' + what if what else '没有要移动的文件'}")
    else:
        print(f"[执行] {action}: {rule}")
    if demoted:
        print(f"  ! 其中 {len(demoted)} 个 RAW 以前留在 {keep_dir.name}/ 里, 现在跟着落选的照片进 {review_dir.name}/: {describe_files(demoted)}")
    if action == "report" or not plan:
        if action != "report":
            print("      照片都已经在该在的位置, 没有要处理的文件")
        leftovers()
        return bool(plan)
    if action == "copy":
        need = sum(src.stat().st_size for moves in plan for src, dst in moves if not dst.exists())
        free = shutil.disk_usage(root).free
        if need + (64 << 20) > free:
            sys.exit(f"磁盘空间不够: 要复制 {need / 1e9:.1f} GB, 只剩 {free / 1e9:.1f} GB。没有复制任何文件; "
                     "可以改用 --action move, 不占额外空间")
    done, failed = [], 0
    log = _moves_log(root / ocfg["report_dir"]) if action == "move" else None
    if log:
        _write_moves(log, root, plan)  # 先记下打算移动的, 中途断电也能撤销; 结束时改成实际移动了的
    try:
        for moves in plan:
            error = _transfer(moves, action)
            if error:
                failed += 1
                print(f"    ! {moves[0][0].name} 没有处理(同名的其它文件也没有动): {error}")
            else:
                done.append(moves)
    finally:
        if log and done:
            _write_moves(log, root, done)
        elif log:
            log.unlink(missing_ok=True)
    if action == "move":  # 只清理 keep/ review/ 里搬空了的; 用户自己的 RAW/ 不动
        _remove_empty({src.parent for moves in done for src, _ in moves}, [keep_dir, review_dir])
    print(f"      共处理 {sum(map(len, done))} 个文件"
          + (f"; {failed} 张照片没有处理, 原因见上, 解决后再运行一次 apply" if failed else f": {what}"))
    if log and done:
        print(f"      要放回原处: {self_cmd()} undo \"{root}\"")
    leftovers()
    return True


def _remove_empty(folders, inside: List[Path]):
    """删掉 folders 里已经空了的文件夹和空了的上级, 只限 inside(含)以内。"""
    for d in sorted({x for f in folders for x in [f, *f.parents]}, key=lambda x: -len(x.parts)):
        if any(top == d or top in d.parents for top in inside):  # 先删 keep/RAW 再删 keep; 不空的(还有别的文件)留着
            rmdir_if_empty(d)


def _moves_log(rep_dir: Path) -> Path:
    rep_dir.mkdir(exist_ok=True)
    log = rep_dir / f"{MOVES_PREFIX}{datetime.now():%Y%m%d_%H%M%S}.json"
    while log.exists():
        log = log.with_name(log.stem + "_.json")
    return log


def _write_moves(log: Path, root: Path, plan: List[List[Tuple[Path, Path]]]):
    """每张照片一项: [[原位置, 新位置], ...], 都相对于照片文件夹(文件夹改名或换盘后也能撤销)。"""
    def rel(p: Path) -> str:
        return (p.relative_to(root) if root in p.parents else p).as_posix()
    _write_json(log, {"tool": "shotpick", "moves": [[[rel(a), rel(b)] for a, b in moves] for moves in plan]})


def undo_last_move(root: Path, rep_dir: Path) -> bool:
    """把最近一次 apply --action move 移动的文件放回原处, 返回有没有可撤销的记录。再运行一次就撤销更早的一次。
    只放回"新位置还在、原位置空着"的; 已经被移走、改名、删掉的列出来, 不去猜。"""
    logs = _moves_logs(rep_dir)
    if not logs:
        return False
    log = logs[-1]
    items = (_read_json(log) or {}).get("moves")
    if not items:
        sys.exit(f"移动记录读不出来, 没有放回任何文件: {log}")
    back, left, gone = 0, [], []
    for item in items:
        pairs = [(root / new, root / old) for old, new in item]
        gone += [new for new, old in pairs if not new.exists() and not old.exists()]
        error = _transfer([(new, old) for new, old in pairs if new.exists()], "move")  # 原位置有同名文件时整张不动
        if error:
            left.append(item)
            print(f"    ! {pairs[0][0].name} 没能放回: {error}")
        else:
            back += sum(old.exists() for _, old in pairs)
    folders = {(root / new).parent for item in items for _, new in item}
    _remove_empty(folders, [d for d in root.iterdir() if d.is_dir() and any(d == f or d in f.parents for f in folders)])
    print(f"[撤销] {log.stem[len(MOVES_PREFIX):]} 的移动: 已放回 {back} 个文件")
    if gone:
        print(f"      有 {len(gone)} 个文件已不在 keep/ review/ 里(后来移走、改名或删除了), 没有处理: {describe_files(gone)}")
    if left:
        _write_json(log, {"tool": "shotpick", "moves": left})
        print(f"      有 {len(left)} 张没能放回, 解决后再运行一次 undo")
    else:
        os.replace(log, log.with_name("undone_" + log.name))
    return True


def _move(src: Path, dst: Path):
    """同一个盘里只改名。不用 shutil.move: 文件被别的程序占用时, 它会改成先复制再删除, 删不掉就留下一份多余的副本。"""
    try:
        os.rename(src, dst)
    except OSError as e:
        if e.errno != errno.EXDEV:
            raise
        try:  # keep/ 是指向别的盘的链接时
            shutil.copy2(src, dst)
            os.unlink(src)
        except BaseException:
            if src.exists():
                dst.unlink(missing_ok=True)
            raise


def _transfer(moves: List[Tuple[Path, Path]], action: str) -> str:
    """移动或复制一张照片和它的 RAW 等同名文件, 返回错误说明(成功为空)。中途出错就把这一张已经处理的放回去,
    不让 JPG 和 RAW 分家; 目标已存在时不覆盖。"""
    if len({str(dst).lower() for _, dst in moves}) < len(moves):
        return "有两个文件会放到同一个位置"
    for _, dst in moves:
        if dst.exists():
            return f"目标已存在 {dst}"
    done: List[Tuple[Path, Path]] = []
    try:
        for src, dst in moves:
            dst.parent.mkdir(parents=True, exist_ok=True)
            if action == "copy":
                part = dst.with_name(dst.name + ".part")  # 复制完才改成正式名字, 中途断电不会留下看似正常的残缺照片
                done.append((src, part))  # 先记下: 复制到一半失败时, 残缺的副本也要删掉
                shutil.copy2(src, part)
                os.rename(part, dst)
                done[-1] = (src, dst)
            else:
                _move(src, dst)
                done.append((src, dst))
    except BaseException as e:  # 包括 Ctrl+C: 先把这一张放回去再退出
        error = str(e)
        for src, dst in reversed(done):
            try:
                if action == "copy":
                    dst.unlink(missing_ok=True)
                else:
                    _move(dst, src)
            except OSError as e2:
                error += f"; 而且 {dst} 没能放回原处: {e2}"
        if not isinstance(e, OSError):
            raise
        return error
    return ""


def write_csv(rep_dir: Path, groups: List[Group], keep_n: int,
              ai: Dict[int, dict], source: Dict[int, str], action: str) -> Path:
    path = rep_dir / f"cull_{datetime.now():%Y%m%d_%H%M%S}_{action}.csv"
    with open(path, "w", newline="", encoding="utf-8-sig") as f:  # utf-8-sig: Excel 直接打开不乱码
        wr = csv.writer(f)
        wr.writerow(["组号", "编号", "文件名", "拍摄时间", "清晰度", "曝光扣分", "美学分", "技术质量",
                     "疑似问题", "类型", "本地综合分", "本地推荐", "AI推荐", "最终保留", "决定来源", "AI理由"])
        for g in groups:
            dec = ai.get(g.gid)
            for p in g.ranked():
                wr.writerow([g.gid, p.local_rank, p.path.name, p.dt.strftime("%Y-%m-%d %H:%M:%S"),
                             f"{p.sharpness:.1f}", f"{p.exposure_penalty:.3f}",
                             "" if p.aesthetic is None else f"{p.aesthetic:.3f}",
                             "" if p.tech_quality is None else f"{p.tech_quality:.3f}",
                             "/".join(p.flags), "相近" if p.near else ("原图+修图" if g.versions else ""),
                             f"{p.local_score:.3f}",
                             "是" if is_local_keep(p, keep_n) else "",
                             "" if dec is None else ("是" if p.path.name in dec["keep"] else ""),
                             "保留" if p.final_keep else "",
                             source.get(g.gid, ""),
                             "" if dec is None else dec["reason"]])
    return path


def _choose(groups: List[Group], keep_n: int, chosen: Dict[int, List[str]],
            label: str, review_dir: Path) -> Dict[int, str]:
    """按 chosen 设置 final_keep; 没有出现在 chosen 中的组使用本地推荐。返回每组的决定来源。"""
    source = {}
    for g in groups:
        if g.gid in chosen:
            keep = set(chosen[g.gid])
            source[g.gid] = label
        else:
            keep = {p.path.name for p in g.photos if is_local_keep(p, keep_n)}
            source[g.gid] = "本地"
        if source[g.gid] != FINAL_LABEL:
            keep = surviving(keep, g, review_dir)
        for p in g.photos:
            p.final_keep = p.path.name in keep
    return source


def _save_applied(rep_dir: Path, manifest: dict, groups: List[Group], saved_at: Optional[str]):
    """记下这次 apply 实际采用的决定(可能来自 AI、本地推荐或下载目录), 之后再 review 就从现在的样子开始。"""
    keep = {str(g.gid): [p.path.name for p in g.photos if p.final_keep] for g in groups}
    old = _read_json(rep_dir / FINAL_FILE)
    if _belongs(old, manifest):
        if {k: set(v) for k, v in old["keep"].items()} == {k: set(v) for k, v in keep.items()}:
            return
        _archive(rep_dir, (FINAL_FILE,))
    _write_json(rep_dir / FINAL_FILE, {
        "tool": "shotpick", "root": manifest["root"], "manifest_created": manifest["created"], "keep": keep,
        # 和审阅页一样用 UTC, locate_final 按它比较先后
        "saved_at": saved_at or datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")})


def _belongs(d, manifest: dict) -> bool:
    """审阅页保存的决定(或草稿)是不是这个文件夹、这次分析的。只比分析时间不够: 它只精确到秒,
    --subfolders 连着分析几个小文件夹时可能相同。"""
    return (isinstance(d, dict) and isinstance(d.get("keep"), dict)
            and d.get("manifest_created") == manifest["created"] and d.get("root", manifest["root"]) == manifest["root"])


def locate_final(explicit: Optional[str], rep_dir: Path, manifest: dict) -> Tuple[Optional[Path], Optional[dict]]:
    """--decisions 指定的文件; 没指定时在 cull_report/final_decisions.json 和浏览器下载目录里找最新的一份。
    只接受与当前 manifest 匹配的文件, 防止把别的文件夹或旧分析的决定用错。"""
    if explicit:
        p = Path(explicit).expanduser()
        d = _read_json(p)
        if d is None:
            sys.exit(f"无法读取 {p}")
        if not _belongs(d, manifest):
            sys.exit(f"{p.name} 与当前分析结果不匹配(可能来自别的文件夹或旧的分析), 请重新 review")
        return p, d
    cands = [rep_dir / FINAL_FILE]
    downloads = Path.home() / "Downloads"
    if downloads.is_dir():
        cands += sorted(downloads.glob("final_decisions*.json"),
                        key=lambda x: x.stat().st_mtime, reverse=True)
    found = [(str(d.get("saved_at") or ""), p, d) for p in cands
             if p.exists() and _belongs(d := _read_json(p), manifest)]
    if not found:
        return None, None
    _, path, data = max(found, key=lambda x: x[0])  # 两处都有时用后保存的那份(时间相同时用 cull_report 里的)
    return path, data


# ---------------------------------------------------------------------------
# 子命令
# ---------------------------------------------------------------------------
def _root_and_rep(folder: str, cfg: dict) -> Tuple[Path, Path]:
    # cmd 和 PowerShell 5 里写 "D:\照片\" 时, 末尾的 \" 会被当成引号字符, 程序收到的是 D:\照片"
    root = Path(folder.strip().rstrip('"')).expanduser().resolve()
    if not root.is_dir():
        sys.exit(f"目录不存在: {root}")
    return root, root / cfg["output"]["report_dir"]


def _default_judge_mode(cfg: dict) -> str:
    mode = cfg["ai"]["mode"]
    return mode if mode in ("all", "ambiguous") else "ambiguous"


def cmd_sample(args, cfg):
    """从文件夹里均匀抽几十张拼成一张图, 先看看里面大概有什么。只读照片。"""
    root, rep_dir = _root_and_rep(args.folder, cfg)
    files = list_photos(root, cfg["output"])
    if not files:
        no_photos_exit(root, cfg, "sample")
    n = max(1, min(args.n, len(files)))
    pick = [files[int(i * len(files) / n)] for i in range(n)]
    tile, cols = 300, 8
    rows = math.ceil(n / cols)
    sheet = Image.new("RGB", (cols * tile, rows * (tile + 24)), (24, 24, 24))
    draw = ImageDraw.Draw(sheet)
    font = _font(16)
    for i, path in enumerate(pick):
        im = load_preview(path, tile * 2) or Image.new("RGB", (tile, tile * 3 // 4), (90, 90, 90))
        im.thumbnail((tile - 6, tile - 6), Image.LANCZOS)
        r, c = divmod(i, cols)
        x, y = c * tile, r * (tile + 24)
        sheet.paste(im, (x + (tile - im.width) // 2, y + (tile - im.height) // 2))
        draw.text((x + 4, y + tile + 3), f"{path.stem}  {exif_datetime(path):%m-%d %H:%M}",
                  fill=(230, 230, 230), font=font)
    rep_dir.mkdir(exist_ok=True)
    out = rep_dir / "sample.jpg"
    sheet.save(out, "JPEG", quality=85)
    print(f"共 {len(files)} 张, 均匀抽取 {n} 张: {out}")


def cmd_analyze(args, cfg):
    root, rep_dir = _root_and_rep(args.folder, cfg)
    if skip_applied(root, rep_dir, cfg, args):
        return None
    hint = getattr(args, "subdirs_hint", "option")
    result = do_analyze(root, rep_dir, cfg, args.judge or _default_judge_mode(cfg), subdirs_hint=hint)
    if hint == "option":
        print("\n下一步: 让 agent 按 SKILL.md 评判(pending), 或运行 judge 用 API 评判, 然后 review")
    return result


def _pending_state(root: Path, rep_dir: Path, cfg: dict):
    """返回 (manifest, groups, 已有结论, 结论文件问题, 待评判相似组, 待评判单张, 全部相似组, 全部单张)。"""
    manifest, groups = load_manifest(root, rep_dir, cfg["output"])
    decided, problems = load_ai_decisions(rep_dir, groups)
    need = to_judge(groups, manifest["keep_per_group"])
    need_g = [g for g in need if not g.single]
    need_s = [g for g in need if g.single]
    todo_g = [g for g in need_g if g.gid not in decided]
    todo_s = [g for g in need_s if g.gid not in decided]
    return manifest, groups, decided, problems, todo_g, todo_s, need_g, need_s


def cmd_pending(args, cfg):
    if getattr(args, "subfolders", False):
        _pending_subfolders(args, cfg)
        return
    root, rep_dir = _root_and_rep(args.folder, cfg)
    _pending_one(root, rep_dir, cfg, args.limit, f"{self_cmd()} review \"{root}\"")


def _pending_subfolders(args, cfg):
    """--subfolders: 先列出每个文件夹的进度, 再给出第一个还有任务的文件夹的待评判列表。"""
    root, _ = _root_and_rep(args.folder, cfg)
    targets = subfolder_targets(root, cfg, need_manifest=True)
    if not targets:
        sys.exit(f"根目录和一级子文件夹都还没有分析过: {root}\n"
                 f"  先运行: {self_cmd()} analyze \"{root}\" --subfolders")
    rep_name = cfg["output"]["report_dir"]
    print(f"照片文件夹: {root}  (--subfolders: 根目录和一级子文件夹各自独立评判)")
    current = None
    for t in targets:
        _, groups, _, problems, todo_g, todo_s, need_g, need_s = _pending_state(t, t / rep_name, cfg)
        left = len(todo_g) + len(todo_s)
        status = (f"相似组 剩余 {len(todo_g)}/{len(need_g)}, 单张 剩余 {len(todo_s)}/{len(need_s)}"
                  if left else "评判完成")
        nv = sum(1 for g in groups if g.versions)
        print(f"  {_label(t, root)}: {status}" + (f"; 原图+修图 {nv} 组" if nv else "")
              + (f"; 结论文件有 {len(problems)} 处问题" if problems else ""))
        if current is None and (left or problems):
            current = t
    done = {t for t in targets}
    waiting = [(d, n) for d, n in photo_subdirs(root, cfg["output"]) if d not in done]
    if waiting:
        print(f"  未分析的子文件夹: {describe_subdirs(waiting)}(需要时运行 analyze \"<子文件夹>\")")
    review_cmd = f"{self_cmd()} review \"{root}\" --subfolders"
    if current is None:
        print(f"\n全部文件夹评判完成。每个文件夹的 cull_report 里各写一份 {SUMMARY_FILE}。"
              f"\n下一步请用户运行: {review_cmd}")
        return
    print(f"\n===== 当前文件夹: {_label(current, root)} =====")
    _pending_one(current, current / rep_name, cfg, args.limit, review_cmd, more=True)
    print(f"\n(写完这一批后运行: {self_cmd()} pending \"{root}\" --subfolders , 会接着列出本文件夹或下一个文件夹的任务)")


def _label(folder: Path, root: Path) -> str:
    return "(根目录)" if folder == root else folder.name


def _pending_one(root: Path, rep_dir: Path, cfg: dict, limit: int, review_cmd: str, more: bool = False):
    manifest, groups, decided, problems, todo_g, todo_s, need_g, need_s = _pending_state(root, rep_dir, cfg)
    keep_n = manifest["keep_per_group"]
    batch_dir = rep_dir / BATCH_DIR

    print(f"照片文件夹: {root}")
    if old_plant_mode(manifest) and (todo_g or todo_s):
        sys.exit(OLD_PLANT_EXIT)
    if not old_plant_mode(manifest):
        print(f"相似组取舍: 共 {len(need_g)} 组, 剩余 {len(todo_g)} 组; 每组保留 {keep_n} 张(整组都差可以一张不留)")
    print(f"单张复核:   共 {len(need_s)} 张, 剩余 {len(todo_s)} 张")
    nv = sum(1 for g in groups if g.versions)
    if nv:
        print(f"原图+修图:  {nv} 组, 不需要评判(同一张照片的不同版本, 由用户在审阅页决定)")
    for m in problems:
        print(f"! 结论文件问题(请修正): {m}")
    if not todo_g and not todo_s:
        if more:
            print("\n本文件夹评判完成; 修正上面的问题后再运行 pending --subfolders")
        elif problems:
            print("\n每一组都有结论了, 但结论文件还有上面的问题; 修正后再运行一次 pending")
        else:
            print(f"\n全部评判完成。下一步请用户运行: {review_cmd}")
        return

    ensure_sheets(todo_g[:limit] if todo_g else todo_s, groups, rep_dir, cfg["review"])
    nums = [int(m.group(1)) for f in batch_dir.glob("batch_*.json")
            if (m := re.match(r"batch_(\d+)", f.stem))] if batch_dir.is_dir() else []
    next_file = batch_dir / f"batch_{(max(nums) if nums else 0) + 1:03d}.json"
    print(f"\n本批结论写入新文件: {next_file}")
    print('格式: {"source": "模型名", "decisions": {"组号": {"keep": [编号], "reason": "理由"}}}')

    if not todo_g:
        _pending_singles(todo_s, rep_dir, max(limit, 18))
        return

    max_photos = cfg["review"]["max_sheet_photos"]
    todo = todo_g
    for g in todo[: limit]:
        print(f"\n组 {g.gid}  ({len(g.photos)} 张{', 本地难分' if g.ambiguous else ''})  "
              f"拼图: {rep_dir / g.sheet}")
        for p in g.ranked()[:max_photos]:
            aes = "-" if p.aesthetic is None else f"{p.aesthetic:.2f}"
            mark = "  <- 本地推荐" if p.local_rank <= keep_n else ""
            print(f"  {p.local_rank}. {p.path.name}  清晰度 {p.sharpness:.0f}  "
                  f"曝光扣分 {p.exposure_penalty:.3f}  美学 {aes}  {_tech_text(p)}  "
                  f"本地分 {p.local_score:.2f}{mark}")
        if len(g.photos) > max_photos:
            print(f"  (另有 {len(g.photos) - max_photos} 张本地排名靠后, 未放入拼图)")
    if len(todo) > limit:
        print(f"\n(还有 {len(todo) - limit} 组; 写完本批后再运行 pending)")
    elif todo_s:
        print("\n(相似组写完后, 再运行 pending 开始单张复核)")


def _tech_text(p: Photo) -> str:
    t = "" if p.tech_quality is None else f"技术质量 {p.tech_quality:.2f}"
    return t + (f"  ⚠{'/'.join(p.flags)}" if p.flags else "")


def _pending_singles(todo: List[Group], rep_dir: Path, limit: int):
    """单张复核按页列出: 一页内的每张都要写结论(keep [1] 保留, keep [] 建议删除)。"""
    pages: Dict[str, List[Group]] = {}
    for g in todo:
        pages.setdefault(g.sheet, []).append(g)
    shown = 0
    print("单张复核: 默认保留, 只把有硬伤的写成 keep [] 并说明理由; 页内每一张都要写结论")
    for sheet, gs in pages.items():
        if shown and shown + len(gs) > limit:
            break
        print(f"\n复核页: {rep_dir / sheet}  (左上角蓝色数字是组号)")
        for g in gs:
            p = g.photos[0]
            print(f"  组 {g.gid}: {p.path.name}  清晰度 {p.sharpness:.0f}  {_tech_text(p)}")
        shown += len(gs)
    left = len(todo) - shown
    if left > 0:
        print(f"\n(还有 {left} 张; 写完本批后再运行 pending)")


def cmd_judge(args, cfg):
    root, rep_dir = _root_and_rep(args.folder, cfg)
    manifest, groups = load_manifest(root, rep_dir, cfg["output"])
    if old_plant_mode(manifest):
        sys.exit(OLD_PLANT_EXIT)
    if args.rpm is not None:
        cfg["ai"]["requests_per_minute"] = args.rpm
    judge_with_api(groups, cfg, args.provider, rep_dir, manifest["keep_per_group"], redo=args.redo)
    print(f"\n下一步: {self_cmd()} review \"{root}\"")


def cmd_review(args, cfg) -> bool:
    """返回是否已保存最终决定(--subfolders 依次审阅时, 中途放弃就停下)。"""
    root, rep_dir = _root_and_rep(args.folder, cfg)
    manifest, groups = load_manifest(root, rep_dir, cfg["output"])
    nested = getattr(args, "in_batch", False)
    if nested:
        fd = _read_json(rep_dir / FINAL_FILE)
        if _belongs(fd, manifest) and not args.no_serve:
            print(f"      已经保存过最终决定, 跳过(要重新审阅就单独运行: {self_cmd()} review \"{root}\")")
            return True
    photos = [p for g in groups for p in g.photos]
    here = [p for p in photos if p.path.exists()]
    if not here:
        sys.exit(f"分析过的 {len(photos)} 张照片都不在这个文件夹里了: {root}")
    if len(here) < len(photos):
        print(f"      {len(photos) - len(here)} 张照片已不在文件夹里(多半已经删掉), 不再显示")
    if any(p.path.parent != root for p in here):
        print("      这个文件夹已经 apply 过。想改主意就直接改, 保存后再运行一次 apply, 照片会按新的决定重新归位")
    ensure_thumbs(groups, rep_dir, cfg["review"])
    html = write_review_html(root, rep_dir, manifest, groups, ocfg=cfg["output"])
    if args.no_serve:
        print(f"[审阅] 已生成: {html}")
        print("      双击打开; 点\"保存最终决定\"会下载 final_decisions.json, apply 时会自动找到")
        return True
    return serve_review(root, rep_dir, manifest, open_browser=not args.no_browser, port=args.port,
                        next_hint=not nested, ocfg=cfg["output"])


def cmd_apply(args, cfg):
    root, rep_dir = _root_and_rep(args.folder, cfg)
    manifest, groups = load_manifest(root, rep_dir, cfg["output"])
    keep_n = manifest["keep_per_group"]
    ai, problems = load_ai_decisions(rep_dir, groups)
    if args.use == "ai" or old_plant_mode(manifest):  # 植物模式还要用结论里的 kind 决定留在原处还是移走
        for m in problems:
            print(f"  ! AI 结论文件问题: {m}")

    review_dir = photo_dirs(root, cfg["output"])[2]
    saved_at = None
    if args.use == "final":
        path, data = locate_final(args.decisions, rep_dir, manifest)
        draft = _read_json(rep_dir / DRAFT_FILE)
        if _belongs(draft, manifest) and draft["keep"] and (
                not path or str(draft.get("saved_at") or "") > str(data.get("saved_at") or "")):
            print(f"  ! 审阅页里有 {len(draft['keep'])} 组修改还没点\"保存最终决定\", 这次用不上; 要用就重新运行 review 并保存")
        if not path:
            sys.exit("未找到与本次分析匹配的最终决定文件。\n"
                     "  请先运行 review 并保存; 或用 --use ai(直接采用 AI 结论) / --use local(只用本地评分)")
        print(f"使用最终决定: {path}")
        chosen = {int(k): v for k, v in data["keep"].items()}
        source = _choose(groups, keep_n, chosen, FINAL_LABEL, review_dir)
        saved_at = data.get("saved_at")
        lacking = sum(1 for g in groups if g.gid not in chosen and any(p.path.exists() for p in g.photos))
        if lacking:
            print(f"  ! 最终决定中缺少 {lacking} 组, 这些组使用本地推荐")
    elif args.use == "ai":
        source = _choose(groups, keep_n, {gid: d["keep"] for gid, d in ai.items()}, "AI", review_dir)
        lacking = sum(1 for g in groups if g.needs_judgment and g.gid not in ai)
        if lacking:
            print(f"  ! 有 {lacking} 组还没有 AI 结论, 这些组使用本地推荐")
    else:
        source = _choose(groups, keep_n, {}, "本地", review_dir)

    kept = sum(p.final_keep for g in groups for p in g.photos)
    total = sum(len(g.photos) for g in groups)
    print(f"      {total} 张 -> 保留 {kept} 张, 落选 {total - kept} 张")
    whole, stay = frozenset(), frozenset()
    if old_plant_mode(manifest):  # 植物照留在原处, 方便接着用植物鉴定工具处理; 风景照整个进 keep/, 不和植物照混在一起
        scene = {g.gid for g in groups if (ai.get(g.gid) or {}).get("kind") in ("scene", "风景")}
        whole = frozenset(p.path for g in groups for p in g.photos if p.final_keep and g.gid in scene)
        stay = frozenset(p.path for g in groups for p in g.photos if p.final_keep and g.gid not in scene)
        print("      (以前的植物模式分析的: 保留的植物照连同 RAW 都留在原处, 风景照连同 RAW 都进 keep/)")
    if apply_actions(groups, root, cfg["output"], args.action, whole, stay):
        print(f"      记录: {write_csv(rep_dir, groups, keep_n, ai, source, args.action)}")
    if args.action == "move":
        _save_applied(rep_dir, manifest, groups, saved_at)
        if cfg["output"]["clean_after_apply"]:
            clean_report_images(rep_dir)


def cmd_undo(args, cfg):
    root, rep_dir = _root_and_rep(args.folder, cfg)
    if undo_last_move(root, rep_dir):
        print("      选片结论都还在, 可以重新 review 和 apply")
    elif getattr(args, "in_batch", False):
        print("      没有可以撤销的移动记录")
    else:
        sys.exit(f"没有可以撤销的移动记录: {rep_dir}\n(只能撤销 0.2.0 及以后的版本用 apply --action move 移动的文件)")


def _dir_size_mb(d: Path) -> float:
    if not d.is_dir():
        return 0.0
    # Hugging Face 缓存里 snapshots 是指向 blobs 的符号链接, 不能重复计算
    return sum(f.stat().st_size for f in d.rglob("*") if f.is_file() and not f.is_symlink()) / 1024 / 1024


def cmd_models(args, cfg):
    """检查/下载模型权重: 首次使用、换电脑或打包前运行。--dir 把权重下载到指定文件夹, 把这个文件夹
    放到程序旁边或个人配置目录下并命名为 models(见 models_dirs), 程序就会自动用它(不需要联网)。"""
    import warnings
    warnings.filterwarnings("ignore")
    print(f"[模型] 权重位置: {torch_hub_dir()}")
    print(f"                  {hf_hub_dir()}")
    print(f"       需要下载时: Hugging Face 地址 {os.environ.get('HF_ENDPOINT', 'https://huggingface.co')}"
          f"(config.yaml 的 models.hf_endpoint)")
    print(f"       HEIC 支持: {'有' if HEIF_OK else '没有(pip install pillow-heif)'}")
    try:
        import torch
    except ImportError:
        sys.exit("未安装 torch, 模型都用不了: pip install torch pyiqa")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"       计算设备: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device == "cuda" else
                                       " (没有可用的 NVIDIA 显卡, 速度约为显卡的 1/5)"))
    ok = True
    todo = []
    if cfg["scoring"]["use_aesthetic_model"]:
        todo.append(("美学模型", cfg["scoring"]["aesthetic_metric"]))
    if cfg["quality"]["use_tech_model"]:
        todo.append(("技术质量模型", cfg["quality"]["tech_metric"]))
    for what, name in todo:
        t0 = time.time()
        try:
            load_iqa_metric(name, device)
            print(f"  ✔ {what} {name} 可用({time.time() - t0:.0f}s)")
        except ImportError as e:
            ok = False
            print(f"  ✘ {what} {name}: 缺少依赖 {e.name}(pip install pyiqa)")
        except Exception as e:
            ok = False
            print(f"  ✘ {what} {name} 加载失败: {type(e).__name__}: {str(e)[:200]}")
    print(f"       权重目录共占用: {_dir_size_mb(torch_hub_dir()) + _dir_size_mb(hf_hub_dir()):.0f} MB"
          "(含以前用过的其它模型)")
    if not ok:
        print("\n下载失败时: 检查网络或代理; 或改 config.yaml 的 models.hf_endpoint 换下载地址;"
              f"\n或在能下载的电脑上运行 {self_cmd()} models --dir <文件夹>,"
              f" 再把这个文件夹拷成 {models_dirs()[-1]}(或 {models_dirs()[0]})")
        sys.exit(1)


def cmd_run(args, cfg):
    """一步到位: 分析 -> (可选)API 评判 -> 按 output.action 执行, 不经人工审阅。"""
    if args.ai:
        cfg["ai"]["mode"] = args.ai
    if args.rpm is not None:
        cfg["ai"]["requests_per_minute"] = args.rpm
    if args.action:
        cfg["output"]["action"] = args.action
    root, rep_dir = _root_and_rep(args.folder, cfg)
    skip_applied(root, rep_dir, cfg, args)
    mode = cfg["ai"]["mode"]
    if mode != "off":
        try:
            _provider(cfg, args.provider)
        except SystemExit as e:
            sys.exit(f"{e.code}\n一步到位模式要调用 AI; 不用 AI 就加 --ai off, "
                     f"或改用分步流程: {self_cmd()} analyze \"{root}\"")
    manifest, groups = do_analyze(root, rep_dir, cfg, mode)
    keep_n = manifest["keep_per_group"]
    if mode != "off":
        judge_with_api(groups, cfg, args.provider, rep_dir, keep_n)
    else:
        print("[评判] AI 已关闭 (--ai ambiguous / all 可开启)")

    ai, _ = load_ai_decisions(rep_dir, groups)
    source = _choose(groups, keep_n, {gid: d["keep"] for gid, d in ai.items()}, "AI",
                     photo_dirs(root, cfg["output"])[2])
    action = cfg["output"]["action"]
    apply_actions(groups, root, cfg["output"], action)
    csv_path = write_csv(rep_dir, groups, keep_n, ai, source, action)
    now = load_manifest(root, rep_dir, cfg["output"])[1]  # 照片可能已经移动, 重新定位
    html = write_review_html(root, rep_dir, manifest, now, readonly=action in ("copy", "move"), ocfg=cfg["output"])
    kept = sum(p.final_keep for g in groups for p in g.photos)
    total = sum(len(g.photos) for g in groups)
    print(f"      报告: {csv_path}\n            {html}")
    print(f"\n完成: {total} 张 -> 保留 {kept} 张 ({len(groups)} 组)")
    if action == "report":
        print(f"想人工确认后再执行: {self_cmd()} review \"{root}\"  然后  apply")


def run_subfolders(cmd: str, args, cfg):
    """--subfolders: 根目录(有照片或已分析时)和每个一级子文件夹各算一个独立的文件夹, 依次运行同一个子命令。
    更深的子文件夹不处理(一般是已经整理好的)。pending 另有汇总写法, 见 _pending_subfolders。"""
    import copy
    root, _ = _root_and_rep(args.folder, cfg)
    need_manifest = cmd not in ("sample", "analyze")
    targets = subfolder_targets(root, cfg, need_manifest)
    if not targets:
        if need_manifest:
            sys.exit(f"根目录和一级子文件夹都还没有分析过: {root}\n"
                     f"  先运行: {self_cmd()} analyze \"{root}\" --subfolders")
        sys.exit(f"根目录和一级子文件夹里都没有照片: {root}\n"
                 f"(如果已经执行过 apply, 照片在各文件夹的 keep/ 和 review/ 里)")
    print(f"[--subfolders] {root}\n      共 {len(targets)} 个文件夹, 各自独立处理: "
          + "、".join(_label(t, root) for t in targets))
    done, failed, rows = [], [], []
    for i, t in enumerate(targets, 1):
        print(f"\n===== [{i}/{len(targets)}] {_label(t, root)} =====")
        sub = copy.copy(args)
        sub.folder, sub.subfolders, sub.in_batch = str(t), False, True
        sub.subdirs_hint = "none" if t == root else "nested"
        try:
            result = COMMANDS[cmd][0](sub, cfg)
        except SystemExit as e:
            if e.code not in (None, 0):
                print(f"  ! {_label(t, root)}: {e.code}")
                failed.append(_label(t, root))
            continue
        if cmd == "review" and result is False:
            left = [_label(x, root) for x in targets[i:]]
            print(f"\n已停止; 还没审阅: {_label(t, root)}" + (f"、{'、'.join(left)}" if left else "")
                  + f"\n继续时重新运行: {self_cmd()} review \"{root}\" --subfolders(已保存过的会跳过)")
            return
        done.append(t)
        if cmd == "analyze" and result:
            _, groups = result
            rows.append((_label(t, root), sum(len(g.photos) for g in groups),
                         sum(1 for g in groups if g.needs_judgment and not g.single),
                         sum(1 for g in groups if g.needs_judgment and g.single),
                         sum(1 for g in groups if g.versions)))
    print(f"\n[--subfolders] 完成 {len(done)} 个" + (f", 失败 {len(failed)} 个: {'、'.join(failed)}" if failed else ""))
    for name, n, ng, ns, nv in rows:
        print(f"      {name}: {n} 张, 待评判 组 {ng} + 单张 {ns}" + (f", 原图+修图 {nv} 组" if nv else ""))
    nxt = {"analyze": "pending", "judge": "review", "review": "apply"}.get(cmd)
    if nxt and done:
        extra = " --action move" if nxt == "apply" else ""
        print(f"\n下一步: {self_cmd()} {nxt} \"{root}\" --subfolders{extra}")


SUBFOLDER_COMMANDS = ("sample", "analyze", "pending", "judge", "review", "apply", "undo")


# ---------------------------------------------------------------------------
# 入口
# ---------------------------------------------------------------------------
COMMANDS = {
    "models": (cmd_models, "准备: 检查/下载模型权重(首次使用、换电脑或打包前); --dir 下载到指定文件夹"),
    "sample": (cmd_sample, "准备: 均匀抽几十张拼成一张图(cull_report/sample.jpg), 先看看里面有什么"),
    "analyze": (cmd_analyze, "第 1 步: 本地分组评分, 生成缩略图 / 对比拼图 / manifest.json"),
    "pending": (cmd_pending, "第 2 步(agent 用): 列出下一批待评判的组和应写入的批次文件"),
    "judge": (cmd_judge, "第 2 步(API): 调用 config 中的多模态 API 评判, 可中断续跑"),
    "review": (cmd_review, "第 3 步: 打开审阅页, 人工确认后保存最终决定"),
    "apply": (cmd_apply, "第 4 步: 按最终决定整理照片(保留的 JPG 留在原处, RAW 进 keep/; 落选的都进 review/)"),
    "undo": (cmd_undo, "撤销最近一次 apply 的移动, 把照片和 RAW 放回原处"),
    "run": (cmd_run, "一步到位(不经人工审阅); 不写子命令时默认就是它"),
}


def prog_name() -> str:
    if getattr(sys, "frozen", False):
        return Path(sys.executable).name
    return COMMAND_NAME if _installed_command() else "shotpick.py"


def build_parser(cmd: str) -> argparse.ArgumentParser:
    epilog = "子命令:\n" + "\n".join(f"  {k:8s} {v[1]}" for k, v in COMMANDS.items())
    ap = argparse.ArgumentParser(
        prog=prog_name() if cmd == "run" else f"{prog_name()} {cmd}",
        description=COMMANDS[cmd][1], epilog=epilog,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--version", action="version", version=f"shotpick {__version__}")
    if cmd != "models":
        ap.add_argument("folder", help="照片文件夹")
    ap.add_argument("--config", help="config.yaml 路径(默认使用程序旁边的 config.yaml)")
    if cmd in SUBFOLDER_COMMANDS:
        ap.add_argument("--subfolders", action="store_true",
                        help="根目录和每个一级子文件夹各自独立处理(各有各的 cull_report); 更深的子文件夹不处理")
    if cmd == "models":
        ap.add_argument("--dir", help="把权重下载到这个文件夹(之后拷到程序旁边或个人配置目录下, 命名为 models 即可离线使用)")
    if cmd in ("run", "analyze"):
        ap.add_argument("--keep", type=int, help="每组保留张数")
    if cmd == "sample":
        ap.add_argument("--n", type=int, default=40, help="抽取张数(默认 40)")
    if cmd == "analyze":
        ap.add_argument("--judge", choices=["all", "ambiguous", "off"],
                        help="哪些组交给 AI 评判(默认取 config 中 ai.mode, off 时为 ambiguous)")
    if cmd in ("run", "judge"):
        ap.add_argument("--provider", help="AI 平台名(anthropic/openai/qwen/glm/moonshot/openrouter/ollama/gemini)")
        ap.add_argument("--rpm", type=int, help="AI 请求限速(次/分钟), 0=不限速")
    if cmd == "run":
        ap.add_argument("--ai", choices=["off", "ambiguous", "all"], help="API 评判模式")
        ap.add_argument("--action", choices=["report", "copy", "move"], help="文件处理方式")
    if cmd == "judge":
        ap.add_argument("--redo", action="store_true", help="忽略已有结论, 全部重新评判")
    if cmd in ("run", "analyze"):
        ap.add_argument("--redo", action="store_true", help="已经 apply 过的文件夹也重新分析(旧的结论和决定移到归档)")
    if cmd == "pending":
        ap.add_argument("--limit", type=int, default=10, help="每批列出多少组(默认 10)")
    if cmd == "review":
        ap.add_argument("--no-serve", action="store_true", help="只生成 review.html, 不启动本地服务")
        ap.add_argument("--no-browser", action="store_true", help="启动服务但不自动打开浏览器")
        ap.add_argument("--port", type=int, default=0, help="本地服务端口(默认自动选择)")
    if cmd == "apply":
        ap.add_argument("--use", choices=["final", "ai", "local"], default="final",
                        help="final=审阅页保存的最终决定(默认) / ai=直接采用 AI 结论 / local=只用本地评分")
        ap.add_argument("--decisions", help="指定最终决定文件(默认自动查找)")
        ap.add_argument("--action", choices=["move", "copy", "report"], default="move",
                        help="move(默认) / copy / report=只预览")
    return ap


def main():
    argv = sys.argv[1:]
    if not argv:
        build_parser("run").print_help()
        return
    cmd = argv.pop(0) if argv and argv[0] in COMMANDS else "run"
    args = build_parser(cmd).parse_args(argv)

    cfg_path, local_dir = (Path(args.config), None) if args.config else find_config()
    if cfg_path is None:
        print(f"! 没找到配置文件(程序旁边 {app_dir()} 或个人配置目录 {user_config_dir()}), "
              f"本次使用内置默认设置(可用 --config 指定配置文件)")
    elif cfg_path == bundled_config():
        print(f"使用配置: {cfg_path}(随程序安装的默认配置; 要修改请复制到 {user_config_dir() / CONFIG_FILE})")
    else:
        print(f"使用配置: {cfg_path}")
    cfg = load_config(str(cfg_path) if cfg_path else None, local_dir)
    keep = getattr(args, "keep", None)
    if keep is not None:
        if keep < 1:
            sys.exit("--keep 至少为 1")
        cfg["selection"]["keep_per_group"] = keep
    if cmd == "models" and args.dir:
        d = Path(args.dir).expanduser().resolve()
        os.environ["TORCH_HOME"] = str(d / "torch")
        os.environ["HF_HOME"] = str(d / "huggingface")
        os.environ["HF_HUB_CACHE"] = str(d / "huggingface" / "hub")  # 设过这个变量的电脑上, 它比 HF_HOME 优先
    setup_model_env(cfg)  # 要在导入 torch / pyiqa / transformers 之前

    try:
        if getattr(args, "subfolders", False) and cmd != "pending":  # pending 自己汇总各文件夹的进度
            run_subfolders(cmd, args, cfg)
        else:
            COMMANDS[cmd][0](args, cfg)
    except KeyboardInterrupt:
        print("\n已中断。")
        sys.exit(130)


if __name__ == "__main__":
    main()
