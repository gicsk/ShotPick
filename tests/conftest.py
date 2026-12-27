"""合成照片的测试工具: 不需要模型、显卡、API key 和真实照片。"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import shotpick as pc  # noqa: E402


def make_photo(path: Path, scene: int = 0, time: str = "2026:01:01 10:00:00", size=(600, 400), gps: bool = False,
               camera: str = "TestCam", orientation: int = 1, subsec: str = "", shot: dict = None) -> Path:
    """scene 相同的照片几乎一样, 不同的差别很大。"""
    rng = np.random.default_rng(scene)
    blocks = rng.integers(0, 255, (8, 12, 3), dtype=np.uint8)
    im = Image.fromarray(blocks).resize(size, Image.BICUBIC)
    exif = Image.Exif()
    exif[271], exif[272], exif[274], exif[306] = "Maker", camera, orientation, time
    exif[0x8769] = {36867: time, **({37521: subsec} if subsec else {}), **(shot or {})}
    if gps:
        exif[0x8825] = {1: "N", 2: (22.0, 30.0, 0.0)}
    path.parent.mkdir(parents=True, exist_ok=True)
    im.save(path, quality=90, exif=exif)
    return path


@pytest.fixture
def cfg():
    c = json.loads(json.dumps(pc.DEFAULT_CONFIG))
    c["scoring"]["use_aesthetic_model"] = False
    c["quality"]["use_tech_model"] = False
    c["selection"]["keep_per_group"] = 1
    c["ai"].update(requests_per_minute=0, max_retries=0, provider="fake")
    c["ai"]["providers"]["fake"] = {"type": "openai_compatible", "base_url": "http://127.0.0.1:9", "model": "m",
                                    "api_key": "test-key"}
    return c


@pytest.fixture
def burst(tmp_path, cfg):
    """一组 3 张连拍 + 一张单张, 已分析。返回 (文件夹, cull_report, manifest, groups)。"""
    root = tmp_path / "照片 #1"
    for i in range(3):
        make_photo(root / f"IMG_000{i + 1}.JPG", scene=1, time=f"2026:01:01 10:00:0{i}")
    make_photo(root / "IMG_0009.JPG", scene=5, time="2026:01:01 12:00:00")
    rep = root / "cull_report"
    manifest, groups = pc.do_analyze(root, rep, cfg, "all")
    assert [len(g.photos) for g in groups] == [3, 1]
    return root, rep, manifest, groups
