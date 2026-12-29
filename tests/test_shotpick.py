import argparse
import base64
import io
import json
import shutil
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import pytest
import yaml
from PIL import Image, ImageCms

import shotpick as pc
from conftest import make_photo

REPO = Path(pc.__file__).resolve().parent


def names(folder: Path):
    return sorted(p.relative_to(folder).as_posix() for p in folder.rglob("*")
                  if p.is_file() and "cull_report" not in p.parts)


def batch(rep: Path, decisions: dict, name="batch_001.json", encoding="utf-8"):
    (rep / pc.BATCH_DIR).mkdir(exist_ok=True)
    (rep / pc.BATCH_DIR / name).write_text(json.dumps({"source": "agent", "decisions": decisions}), encoding=encoding)


# ---------------------------------------------------------------- 配置
def test_config_yaml_matches_builtin_defaults():
    """config.yaml 里的值就是内置默认值: 删掉任何一行, 结果不变。"""
    diff = []

    def walk(a, b, where=""):
        for k, v in a.items():
            if k not in b:
                diff.append(f"{where}{k}: 内置默认值里没有")
            elif isinstance(v, dict):
                walk(v, b[k], f"{where}{k}.")
            elif v != b[k]:
                diff.append(f"{where}{k}: {v!r} != {b[k]!r}")
    walk(yaml.safe_load((REPO / "config.yaml").read_text(encoding="utf-8")), pc.DEFAULT_CONFIG)
    assert not diff


def test_config_has_no_key():
    def walk(d):
        for k, v in d.items():
            assert k != "api_key", "key 只能放在 config.local.yaml"
            if isinstance(v, dict):
                walk(v)
    walk(yaml.safe_load((REPO / "config.yaml").read_text(encoding="utf-8")))


def test_config_empty_section_and_local_override(tmp_path):
    (tmp_path / "config.yaml").write_text("review:\nai:\n  mode: ambiguous\n", encoding="utf-8")
    (tmp_path / "config.local.yaml").write_text("ai:\n  providers:\n    gemini:\n      api_key: k\n", encoding="utf-8-sig")
    c = pc.load_config(str(tmp_path / "config.yaml"))
    assert c["review"] == pc.DEFAULT_CONFIG["review"]
    assert c["ai"]["mode"] == "ambiguous" and c["ai"]["providers"]["gemini"]["api_key"] == "k"


@pytest.mark.parametrize("text", ["ai:\n\tmode: all\n", "只有一行字"])
def test_config_errors_are_readable(tmp_path, text):
    f = tmp_path / "config.yaml"
    f.write_text(text, encoding="utf-8")
    with pytest.raises(SystemExit) as e:
        pc.load_config(str(f))
    assert str(f) in str(e.value)


# ---------------------------------------------------------------- 读照片
def test_200_megapixel_photo(tmp_path):
    f = tmp_path / "big.jpg"
    Image.new("RGB", (16320, 12240), (120, 90, 60)).save(f, quality=30)
    assert pc.load_preview(f, 1200).size == (1200, 900)


def test_exif_time_and_orientation(tmp_path):
    f = make_photo(tmp_path / "a.jpg", time="2025:12:30 10:07:41", orientation=6)
    assert str(pc.read_exif(f)[0]) == "2025-12-30 10:07:41"
    w, h = pc.load_preview(f, 300).size
    assert w < h and pc.image_info(f)[0] == (400, 600)


def test_raw_exif_and_preview(tmp_path):
    """RW2(改了魔数的 TIFF)读 IFD 里的时间; RAF 一类不是 TIFF 的, 读内嵌预览图里的 EXIF。"""
    jpg = make_photo(tmp_path / "src.jpg", time="2025:12:30 10:07:41")
    with Image.open(jpg) as im:
        tiff = im.getexif().tobytes()[6:]
    rw2 = tmp_path / "a.rw2"
    rw2.write_bytes(b"IIU\x00" + tiff[4:] + jpg.read_bytes())
    raf = tmp_path / "b.raf"
    raf.write_bytes(b"FUJIFILMCCD-RAW " + b"\0" * 100 + jpg.read_bytes())
    for f in (rw2, raf):
        dt, shot = pc.read_exif(f)
        assert str(dt) == "2025-12-30 10:07:41" and "TestCam" in shot, f.name
        assert pc.load_preview(f, 300).size == (300, 200), f.name


@pytest.mark.parametrize("shot, expected", [
    ({33434: 0.003125, 33437: 5.6, 34855: 100, 37386: 35.0}, "1/320 s · f/5.6 · ISO 100 · 35 mm"),
    ({33434: 1.6, 33437: 0.0, 34855: 1600, 37386: 13.0, 41989: 26}, "1.6 s · ISO 1600 · 13 mm(等效 26 mm)"),  # 手动镜头没有光圈
    ({}, "")])
def test_exposure_is_read_from_jpg_and_raw(tmp_path, shot, expected):
    jpg = make_photo(tmp_path / "a.jpg", shot=shot)
    assert pc.image_info(jpg) == ((600, 400), expected)
    with Image.open(jpg) as im:
        tiff = im.getexif().tobytes()[6:]
    order = "little" if tiff[:2] == b"II" else "big"
    raw = tmp_path / "a.nef"
    raw.write_bytes(tiff)
    assert int.from_bytes(tiff[4:8], order) == 8 and pc.image_info(raw) == (None, expected)
    raw.write_bytes(b"not a raw file")
    assert pc.image_info(raw) == (None, "")


def test_wide_gamut_photo_is_converted_to_srgb(tmp_path):
    """用红绿对调的色彩配置代替 Display P3: 不换算就还是红色。"""
    icc = bytearray(ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes())
    r, g = icc.index(b"rXYZ"), icc.index(b"gXYZ")
    icc[r:r + 4], icc[g:g + 4] = b"gXYZ", b"rXYZ"
    icc = bytes(icc).replace("sRGB".encode("utf-16-be"), "test".encode("utf-16-be"))
    red = Image.new("RGB", (60, 40), (220, 30, 30))
    red.save(tmp_path / "plain.png")
    red.save(tmp_path / "wide.png", icc_profile=icc)
    red.save(tmp_path / "broken.png", icc_profile=b"x" * 200)
    r, g, _ = pc.load_preview(tmp_path / "wide.png", 60).getpixel((5, 5))
    assert g > 180 and r < 80
    for name in ("plain.png", "broken.png"):
        assert pc.load_preview(tmp_path / name, 60).getpixel((5, 5)) == (220, 30, 30)


def test_uploaded_image_has_no_exif(tmp_path):
    f = make_photo(tmp_path / "a.jpg", gps=True)
    with Image.open(f) as im:
        assert im.getexif().get_ifd(0x8825)
    with Image.open(io.BytesIO(base64.b64decode(pc.encode_image_b64(f, 300, 80)))) as im:
        assert not im.getexif() and "exif" not in im.info


def test_folder_with_trailing_quote(tmp_path, cfg):
    assert pc._root_and_rep(str(tmp_path) + '"', cfg)[0] == tmp_path.resolve()


# ---------------------------------------------------------------- 分组
def test_edited_copy_is_a_version_group(tmp_path, cfg):
    make_photo(tmp_path / "DSCF4879.JPG", scene=1)
    make_photo(tmp_path / "DSCF4879-2.JPG", scene=1)
    _, groups = pc.do_analyze(tmp_path, tmp_path / "cull_report", cfg, "all")
    assert [g.versions for g in groups] == [True] and not groups[0].needs_judgment
    assert [p.path.name for p in groups[0].ranked()] == ["DSCF4879.JPG", "DSCF4879-2.JPG"]


@pytest.mark.parametrize("subsec, versions", [(("12", "56"), False), (("12", "12"), True), (("", ""), True), (("12", ""), True)])
def test_burst_numbering_is_not_a_version(tmp_path, cfg, subsec, versions):
    """手机连拍 IMG_..._1 / _2 和修图副本的命名一样; 亚秒不同就是两次快门, 照常评选。"""
    for i, sub in enumerate(subsec, 1):
        make_photo(tmp_path / f"IMG_20260501_100001_{i}.jpg", scene=1, subsec=sub)
    _, groups = pc.do_analyze(tmp_path, tmp_path / "cull_report", cfg, "all")
    assert [(g.versions, len(g.photos)) for g in groups] == [(versions, 2)]


def test_manifest_roundtrip(burst):
    root, rep, manifest, groups = burst
    data, loaded = pc.load_manifest(root, rep)
    assert data["created"] == manifest["created"]
    assert [[p.path for p in g.ranked()] for g in loaded] == [[p.path for p in g.ranked()] for g in groups]


# ---------------------------------------------------------------- AI 结论
def test_batch_file_with_bom(burst):
    _, rep, _, groups = burst
    batch(rep, {"1": {"keep": [1], "reason": "好"}}, encoding="utf-8-sig")
    merged, problems = pc.load_ai_decisions(rep, groups)
    assert not problems and len(merged[1]["keep"]) == 1


@pytest.mark.parametrize("keep", [["1号"], [99], [True], [1.5], "1", [None]])
def test_bad_keep_is_reported(burst, keep):
    _, rep, _, groups = burst
    batch(rep, {"1": {"keep": keep}})
    merged, problems = pc.load_ai_decisions(rep, groups)
    assert not merged and len(problems) == 1


@pytest.mark.parametrize("reply, expected", [
    ('{"keep": [2]}', [2]), ('```json\n{"keep": ["2"]}\n```', [2]), ('{"keep": [2.0]}', [2]), ('{"keep": []}', []),
    ('{"keep": ["1号"]}', None), ('{"keep": [99]}', None), ('{"keep": [2, 99]}', None), ("看不清", None), ("[]", None)])
def test_api_keep(burst, cfg, monkeypatch, reply, expected):
    """认不出的编号当作调用失败, 不能变成"整组一张都不留"。"""
    _, rep, _, groups = burst
    monkeypatch.setattr(pc, "_call_provider", lambda *a, **k: reply)
    pc.judge_with_api(groups, cfg, None, rep, 1)
    done = (pc._read_json(rep / pc.AI_FILE) or {"decisions": {}})["decisions"]
    assert (done["1"]["keep"] if "1" in done else None) == expected


def test_api_keep_accepts_file_names(burst, cfg, monkeypatch):
    _, rep, _, groups = burst
    p = groups[0].ranked()[1]
    monkeypatch.setattr(pc, "_call_provider", lambda *a, **k: json.dumps({"keep": [p.path.name]}))
    pc.judge_with_api(groups, cfg, None, rep, 1)
    assert pc._read_json(rep / pc.AI_FILE)["decisions"]["1"]["keep"] == [2]


@pytest.mark.parametrize("drop, dropped", [
    ({"2": "糊"}, True), ({"IMG_0009.JPG": "糊"}, True), ({}, False),
    ({"组2": "糊"}, None), ({"1": "糊"}, None), ({"99": "糊"}, None), (["2"], None)])
def test_api_singles_drop(burst, cfg, monkeypatch, drop, dropped):
    """单张复核: 组号写错时当作调用失败, 不能悄悄当成"全部保留"。"""
    _, rep, _, groups = burst
    monkeypatch.setattr(pc, "_call_provider", lambda *a, **k: json.dumps({"drop": drop, "keep": [1]}))
    pc.judge_with_api(groups, cfg, None, rep, 1)
    d = pc.load_ai_decisions(rep, groups)[0].get(2)
    assert (None if d is None else d["keep"] == []) == dropped


def test_pending_does_not_say_done_while_files_have_problems(burst, cfg, capsys):
    root, rep, _, _ = burst
    batch(rep, {"1": {"keep": [1]}, "2": {"keep": [1]}, "77": {"keep": [1]}})
    pc._pending_one(root, rep, cfg, 10, "review")
    assert "全部评判完成" not in capsys.readouterr().out


def test_judge_singles_and_resume(burst, cfg, monkeypatch):
    _, rep, _, groups = burst
    calls = []

    def reply(pcfg, prompt, images, **k):
        calls.append(prompt)
        return '{"drop": {"2": "糊了"}}' if "drop" in prompt else '{"keep": [1]}'
    monkeypatch.setattr(pc, "_call_provider", reply)
    pc.judge_with_api(groups, cfg, None, rep, 1)
    assert pc.load_ai_decisions(rep, groups)[0][2]["keep"] == [] and len(calls) == 2
    pc.judge_with_api(groups, cfg, None, rep, 1)
    assert len(calls) == 2, "已有结论的组不重复评判"


def test_judge_redo_replaces_agent_batches(burst, cfg, monkeypatch):
    _, rep, _, groups = burst
    batch(rep, {"1": {"keep": [1], "reason": "旧"}})
    monkeypatch.setattr(pc, "_call_provider", lambda *a, **k: '{"keep": [3], "reasons": "新", "drop": {}}')
    pc.judge_with_api(groups, cfg, None, rep, 1, redo=True)
    assert pc.load_ai_decisions(rep, groups)[0][1]["reason"] == "新"
    assert list(rep.glob("archive_*/ai_batches/batch_001.json")), "旧结论只归档, 不删除"


def test_judge_keeps_going_with_broken_decision_file(burst, cfg, monkeypatch):
    _, rep, _, groups = burst
    (rep / pc.AI_FILE).write_text('{"decisions": {"1"', encoding="utf-8")
    monkeypatch.setattr(pc, "_call_provider", lambda *a, **k: '{"keep": [1], "drop": {}}')
    pc.judge_with_api(groups, cfg, None, rep, 1)
    assert set(pc.load_ai_decisions(rep, groups)[0]) == {1, 2} and list(rep.glob("archive_*/ai_decisions.json"))


class Reply:
    def __init__(self, status, body):
        self.status_code, self.text = status, body if isinstance(body, str) else json.dumps(body)

    def json(self):
        return json.loads(self.text)

    def raise_for_status(self):
        if self.status_code >= 400:
            import requests
            raise requests.HTTPError(f"{self.status_code} Client Error", response=self)


def test_judge_stops_at_once_on_a_bad_key(burst, cfg, monkeypatch, capsys):
    import requests
    _, rep, _, groups = burst
    calls = []
    monkeypatch.setattr(requests, "post", lambda *a, **k: calls.append(1) or Reply(401, "bad key test-key"))
    cfg["ai"]["max_retries"] = 3
    pc.judge_with_api(groups, cfg, None, rep, 1)
    out = capsys.readouterr().out
    assert len(calls) == 1 and "API Key 无效" in out and "test-key" not in out


@pytest.mark.parametrize("ptype, body", [
    ("gemini", {"candidates": [{"content": {"parts": [{"text": "想", "thought": True}, {"text": "好"}]}}]}),
    ("anthropic", {"content": [{"type": "thinking", "thinking": "想"}, {"type": "text", "text": "好"}]}),
    ("openai_compatible", {"choices": [{"message": {"content": "好"}}]})])
def test_provider_replies(monkeypatch, ptype, body):
    import requests
    sent = {}
    monkeypatch.setattr(requests, "post", lambda url, **k: sent.update(k, url=url) or Reply(200, body))
    pcfg = {"type": ptype, "base_url": "https://x/", "model": "m", "api_key": "secret"}
    assert pc._call_provider(pcfg, "p", ["aW1n"]) == "好"
    assert "secret" not in sent["url"]


def test_run_checks_key_before_analysing(tmp_path, cfg, monkeypatch):
    make_photo(tmp_path / "a.jpg")
    cfg["ai"]["providers"]["fake"].update(api_key="", api_key_env="SHOTPICK_NO_SUCH_KEY")
    monkeypatch.setattr(pc, "do_analyze", lambda *a, **k: pytest.fail("不该开始分析"))
    args = argparse.Namespace(folder=str(tmp_path), ai="all", rpm=None, action=None, provider=None)
    with pytest.raises(SystemExit) as e:
        pc.cmd_run(args, cfg)
    assert "--ai off" in str(e.value)


def test_write_json_keeps_old_content_when_interrupted(tmp_path, monkeypatch):
    f = tmp_path / "a.json"
    pc._write_json(f, {"a": 1})
    monkeypatch.setattr(Path, "write_text", lambda *a, **k: (_ for _ in ()).throw(KeyboardInterrupt()))
    with pytest.raises(KeyboardInterrupt):
        pc._write_json(f, {"a": 2})
    monkeypatch.undo()
    assert pc._read_json(f) == {"a": 1} and names(tmp_path) == ["a.json"]


# ---------------------------------------------------------------- 移动照片
def decide(groups, keep):
    for g in groups:
        for p in g.photos:
            p.final_keep = p.path.name in keep


def test_apply_moves_raw_and_sidecars_together(burst, cfg):
    root, rep, _, groups = burst
    (root / "RAW").mkdir()
    for f in ("RAW/IMG_0001.RW2", "RAW/IMG_0001.xmp", "RAW/IMG_0002.rw2", "RAW/IMG_0002.RW2.xmp", "IMG_0003.JPG.xmp",
              "RAW/IMG_0777.RW2", "clip.mp4"):
        (root / f).write_bytes(b"x")
    decide(groups, {"IMG_0001.JPG", "IMG_0009.JPG"})
    pc.apply_actions(groups, root, cfg["output"], "report")
    assert len(names(root)) == 11, "report 不动文件"
    pc.apply_actions(groups, root, cfg["output"], "move")
    assert names(root) == sorted([
        "RAW/IMG_0777.RW2", "clip.mp4",
        "IMG_0001.JPG", "IMG_0009.JPG", "keep/IMG_0001.RW2", "keep/IMG_0001.xmp",
        "review/IMG_0002.JPG", "review/IMG_0003.JPG", "review/IMG_0003.JPG.xmp",
        "review/IMG_0002.rw2", "review/IMG_0002.RW2.xmp"])


def test_kept_jpg_stays_with_its_own_sidecars(burst, cfg):
    """保留的 JPG 和 JPG 自己的修图记录留在原处; 有 RAW 时 IMG_1.xmp 是 RAW 的, 没有 RAW 时是 JPG 的。"""
    root, _, _, groups = burst
    for f in ("IMG_0001.RW2", "IMG_0001.xmp", "IMG_0001.JPG.xmp", "IMG_0009.aae"):
        (root / f).write_bytes(b"x")
    decide(groups, {"IMG_0001.JPG", "IMG_0009.JPG"})
    pc.apply_actions(groups, root, cfg["output"], "move")
    assert names(root) == sorted(["IMG_0001.JPG", "IMG_0001.JPG.xmp", "IMG_0009.JPG", "IMG_0009.aae", "keep/IMG_0001.RW2",
                                  "keep/IMG_0001.xmp", "review/IMG_0002.JPG", "review/IMG_0003.JPG"])


def test_same_raw_name_in_root_and_raw_folder(burst, cfg):
    root, rep, _, groups = burst
    (root / "RAW").mkdir()
    for f in ("IMG_0001.RW2", "RAW/IMG_0001.RW2", "IMG_0002.RW2", "RAW/IMG_0002.RW2"):
        (root / f).write_text(f)
    before = names(root)
    decide(groups, {"IMG_0001.JPG"})
    for _ in range(2):  # 再 apply 一次不会再动
        pc.apply_actions(groups, root, cfg["output"], "move")
        assert (root / "keep/IMG_0001.RW2").read_text() == "IMG_0001.RW2"
        assert (root / "keep/RAW/IMG_0001.RW2").read_text() == "RAW/IMG_0001.RW2"
        assert (root / "review/IMG_0002.RW2").read_text() == "IMG_0002.RW2"
        assert (root / "review/RAW/IMG_0002.RW2").read_text() == "RAW/IMG_0002.RW2"
        groups = pc.load_manifest(root, rep)[1]
        decide(groups, {"IMG_0001.JPG"})
    assert pc.undo_last_move(root, rep) and names(root) == before


def test_change_mind_after_apply(burst, cfg, capsys):
    """apply 之后直接改决定再 apply, 照片按新的决定归位; 每次 apply 都能单独撤销。"""
    root, rep, _, groups = burst
    (root / "RAW").mkdir()
    for f in ("RAW/IMG_0001.RW2", "RAW/IMG_0002.RW2"):
        (root / f).write_bytes(b"x")
    before = names(root)
    decide(groups, {"IMG_0001.JPG", "IMG_0009.JPG"})
    pc.apply_actions(groups, root, cfg["output"], "move")
    first = names(root)
    assert first == sorted(["IMG_0001.JPG", "IMG_0009.JPG", "keep/IMG_0001.RW2", "review/IMG_0002.JPG",
                            "review/IMG_0002.RW2", "review/IMG_0003.JPG"])
    groups = pc.load_manifest(root, rep)[1]
    decide(groups, {"IMG_0002.JPG", "IMG_0009.JPG"})
    pc.apply_actions(groups, root, cfg["output"], "move")
    assert names(root) == sorted(["IMG_0002.JPG", "IMG_0009.JPG", "keep/IMG_0002.RW2", "review/IMG_0001.JPG",
                                  "review/IMG_0001.RW2", "review/IMG_0003.JPG"])
    capsys.readouterr()
    groups = pc.load_manifest(root, rep)[1]
    decide(groups, {"IMG_0002.JPG", "IMG_0009.JPG"})
    pc.apply_actions(groups, root, cfg["output"], "move")
    assert "没有要处理的文件" in capsys.readouterr().out
    assert pc.undo_last_move(root, rep) and names(root) == first
    assert pc.undo_last_move(root, rep) and names(root) == before


def test_folder_applied_with_the_old_layout(burst, cfg):
    """0.3.0 及以前: 保留的 JPG 也在 keep/, RAW 在 keep/RAW/。再 apply 一次就变成新的样子。"""
    root, rep, _, _ = burst
    for old, new in (("IMG_0001.JPG", "keep"), ("IMG_0009.JPG", "keep"), ("IMG_0002.JPG", "review"), ("IMG_0003.JPG", "review")):
        (root / new / "RAW").mkdir(parents=True, exist_ok=True)
        (root / old).rename(root / new / old)
    (root / "keep/RAW/IMG_0001.RW2").write_bytes(b"x")
    (root / "review/RAW/IMG_0002.RW2").write_bytes(b"x")
    groups = pc.load_manifest(root, rep)[1]
    decide(groups, {"IMG_0001.JPG", "IMG_0009.JPG"})
    pc.apply_actions(groups, root, cfg["output"], "move")
    assert names(root) == sorted(["IMG_0001.JPG", "IMG_0009.JPG", "keep/IMG_0001.RW2", "review/IMG_0002.JPG",
                                  "review/IMG_0002.RW2", "review/IMG_0003.JPG"])
    assert not (root / "keep/RAW").exists() and not (root / "review/RAW").exists()


def test_raw_stays_when_only_the_edited_copy_is_kept(tmp_path, cfg):
    make_photo(tmp_path / "a.jpg", scene=1, subsec="11")
    make_photo(tmp_path / "a-2.jpg", scene=1, subsec="11")
    for f in ("a.rw2", "a.xmp", "a.jpg.xmp"):
        (tmp_path / f).write_bytes(b"x")
    _, groups = pc.do_analyze(tmp_path, tmp_path / "cull_report", cfg, "off")
    assert groups[0].versions
    decide(groups, {"a-2.jpg"})
    pc.apply_actions(groups, tmp_path, cfg["output"], "move")
    assert names(tmp_path) == ["a-2.jpg", "keep/a.rw2", "keep/a.xmp", "review/a.jpg", "review/a.jpg.xmp"]


def test_copy_then_move(burst, cfg):
    """copy 把选中的整个复制进 keep/, 原件不动; 之后 move 不会把副本当成要跟着走的文件。"""
    root, rep, _, _ = burst
    (root / "IMG_0001.RW2").write_bytes(b"x")
    groups = pc.load_manifest(root, rep)[1]
    before = names(root)
    decide(groups, {"IMG_0001.JPG", "IMG_0009.JPG"})
    pc.apply_actions(groups, root, cfg["output"], "copy")
    copies = ["keep/IMG_0001.JPG", "keep/IMG_0001.RW2", "keep/IMG_0009.JPG", "review/IMG_0002.JPG", "review/IMG_0003.JPG"]
    assert names(root) == sorted(before + copies)
    groups = pc.load_manifest(root, rep)[1]
    decide(groups, {"IMG_0001.JPG", "IMG_0009.JPG"})
    pc.apply_actions(groups, root, cfg["output"], "move")  # 目标位置都有副本了, 不覆盖
    assert names(root) == sorted(before + copies)


def test_locked_file_leaves_no_copy_behind(burst, cfg, monkeypatch):
    """文件被别的程序占用时改名会失败; 不能退而复制一份, 否则以后每次都提示"目标已存在"。"""
    root, rep, _, groups = burst
    (root / "IMG_0001.RW2").write_bytes(b"x")
    before = names(root)
    decide(groups, set())
    rename = pc.os.rename

    def locked(src, dst):
        if str(src).endswith(".RW2"):
            raise PermissionError(13, "文件被占用")
        rename(src, dst)
    monkeypatch.setattr(pc.os, "rename", locked)
    pc.apply_actions(groups, root, cfg["output"], "move")
    monkeypatch.undo()
    assert {"IMG_0001.JPG", "IMG_0001.RW2"} <= set(names(root)) and "review/IMG_0001.RW2" not in names(root)
    groups = pc.load_manifest(root, rep)[1]
    decide(groups, set())
    pc.apply_actions(groups, root, cfg["output"], "move")
    assert names(root) == sorted("review/" + n for n in before)


def test_keep_folder_on_another_drive(tmp_path, monkeypatch):
    def other_drive(src, dst):
        raise OSError(pc.errno.EXDEV, "不在同一个盘")
    monkeypatch.setattr(pc.os, "rename", other_drive)
    (tmp_path / "a").write_text("x")
    pc._move(tmp_path / "a", tmp_path / "b")
    assert (tmp_path / "b").read_text() == "x" and not (tmp_path / "a").exists()
    unlink = pc.os.unlink

    def locked(p, **kw):
        if Path(p).name == "b":
            raise PermissionError("被占用")
        unlink(p, **kw)
    monkeypatch.setattr(pc.os, "unlink", locked)
    with pytest.raises(PermissionError):
        pc._move(tmp_path / "b", tmp_path / "c")
    monkeypatch.undo()
    assert [f.name for f in tmp_path.iterdir()] == ["b"]


def test_jpg_exported_next_to_a_kept_raw_is_not_the_photo(burst, cfg):
    """用户从 keep/ 里的 RAW 导出同名 JPG: 改主意时动的是原来那张, 不是导出的。"""
    root, rep, _, groups = burst
    (root / "IMG_0001.RW2").write_bytes(b"x")
    original = (root / "IMG_0001.JPG").read_bytes()

    def apply(keep):
        groups = pc.load_manifest(root, rep)[1]
        decide(groups, keep)
        pc.apply_actions(groups, root, cfg["output"], "move")
    apply({"IMG_0001.JPG"})
    (root / "keep" / "IMG_0001.jpg").write_bytes(b"export")
    apply(set())
    apply(set())
    assert (root / "review" / "IMG_0001.JPG").read_bytes() == original
    apply({"IMG_0001.JPG"})
    assert (root / "IMG_0001.JPG").read_bytes() == original and (root / "keep" / "IMG_0001.RW2").exists()
    apply(set())
    shutil.rmtree(root / "review")
    apply(set())
    assert (root / "keep" / "IMG_0001.jpg").read_bytes() == b"export"


def test_sidecar_next_to_the_raw_belongs_to_the_raw(burst, cfg):
    root, rep, _, _ = burst
    (root / "RAW").mkdir()
    for f in ("IMG_0001.xmp", "RAW/IMG_0001.RW2", "RAW/IMG_0001.xmp"):
        (root / f).write_text(f)
    for keep in ({"IMG_0001.JPG"}, {"IMG_0001.JPG"}, set(), {"IMG_0001.JPG"}):
        groups = pc.load_manifest(root, rep)[1]
        decide(groups, keep)
        pc.apply_actions(groups, root, cfg["output"], "move")
        where = root / ("keep" if keep else "review")
        assert (where / "IMG_0001.RW2").exists() and (where / "IMG_0001.xmp").read_text() == "RAW/IMG_0001.xmp"
    assert (root / "IMG_0001.xmp").read_text() == "IMG_0001.xmp"


def test_raw_follows_the_edited_copy_after_the_original_is_deleted(tmp_path, cfg):
    make_photo(tmp_path / "a.jpg", scene=1, subsec="11")
    make_photo(tmp_path / "a-2.jpg", scene=1, subsec="11")
    (tmp_path / "a.rw2").write_bytes(b"x")
    rep = tmp_path / "cull_report"
    pc.do_analyze(tmp_path, rep, cfg, "off")
    for keep, expected in (({"a-2.jpg"}, ["a-2.jpg", "keep/a.rw2"]), (set(), ["review/a-2.jpg", "review/a.rw2"])):
        groups = pc.load_manifest(tmp_path, rep)[1]
        decide(groups, keep)
        pc.apply_actions(groups, tmp_path, cfg["output"], "move")
        (tmp_path / "review" / "a.jpg").unlink(missing_ok=True)
        assert names(tmp_path) == expected


def test_unreadable_move_log_is_kept(burst, cfg):
    root, rep, _, groups = burst
    decide(groups, set())
    pc.apply_actions(groups, root, cfg["output"], "move")
    log = next(rep.glob("moves_*.json"))
    text = log.read_text(encoding="utf-8")
    log.write_text(text[:40], encoding="utf-8")
    with pytest.raises(SystemExit, match="读不出来"):
        pc.undo_last_move(root, rep)
    log.write_text(text, encoding="utf-8")
    assert pc.undo_last_move(root, rep)


def test_raw_leaving_keep_is_announced(burst, cfg, capsys):
    root, rep, _, groups = burst
    (root / "IMG_0001.RW2").write_bytes(b"x")
    decide(groups, {"IMG_0001.JPG"})
    pc.apply_actions(groups, root, cfg["output"], "move")
    assert "以前留在" not in capsys.readouterr().out
    groups = pc.load_manifest(root, rep)[1]
    decide(groups, set())
    pc.apply_actions(groups, root, cfg["output"], "report")
    assert "1 个 RAW 以前留在 keep/ 里" in capsys.readouterr().out


def test_empty_folders_are_removed_even_when_read_only(burst, cfg):
    root, rep, _, groups = burst
    before = names(root)
    decide(groups, set())
    pc.apply_actions(groups, root, cfg["output"], "move")
    if pc.sys.platform == "win32":  # OneDrive 里的文件夹带只读属性
        subprocess.run(["attrib", "+R", str(root / "review")], check=True)
    assert pc.undo_last_move(root, rep) and names(root) == before and not (root / "review").exists()


def test_pair_raw_off_still_moves_sidecars(burst, cfg, capsys):
    root, _, _, groups = burst
    for f in ("IMG_0001.RW2", "IMG_0001.xmp", "IMG_0001.RW2.xmp"):
        (root / f).write_bytes(b"x")
    (root / "IMG_0002.xmp").write_bytes(b"x")
    cfg["output"]["pair_raw"] = False
    decide(groups, set())
    pc.apply_actions(groups, root, cfg["output"], "move")
    assert (root / "IMG_0001.xmp").exists(), "有 RAW 时 IMG_1.xmp 是 RAW 的, 和 RAW 一起留下"
    assert (root / "review" / "IMG_0002.xmp").exists()
    assert (root / "IMG_0001.RW2").exists() and (root / "IMG_0001.RW2.xmp").exists()
    assert "没有处理: IMG_0001.RW2" in capsys.readouterr().out


def test_apply_never_splits_or_overwrites(burst, cfg, capsys):
    root, _, _, groups = burst
    for f in ("RAW/IMG_0001.RW2", "RAW/IMG_0002.RW2", "review/IMG_0002.JPG"):
        (root / f).parent.mkdir(exist_ok=True)
        (root / f).write_bytes(b"old")
    decide(groups, {"IMG_0001.JPG"})
    pc.apply_actions(groups, root, cfg["output"], "move")
    left = names(root)
    assert "IMG_0002.JPG" in left and "RAW/IMG_0002.RW2" in left and "keep/IMG_0001.RW2" in left
    assert (root / "review" / "IMG_0002.JPG").read_bytes() == b"old"
    assert "1 张照片没有处理" in capsys.readouterr().out


@pytest.mark.parametrize("action", ["move", "copy"])
def test_apply_puts_photo_back_when_raw_is_locked(burst, cfg, monkeypatch, action):
    root, _, _, groups = burst
    (root / "IMG_0001.RW2").write_bytes(b"x")
    before = names(root)
    decide(groups, set())
    real = {"move": pc._move, "copy2": shutil.copy2}

    def locked(kind):
        def f(src, dst):
            if str(src).endswith(".RW2"):
                raise PermissionError("文件被占用")
            return real[kind](src, dst)
        return f
    monkeypatch.setattr(pc, "_move", locked("move"))
    monkeypatch.setattr(shutil, "copy2", locked("copy2"))
    pc.apply_actions(groups, root, cfg["output"], action)
    after = names(root)
    assert {"IMG_0001.JPG", "IMG_0001.RW2"} <= set(after) and "review/IMG_0001.JPG" not in after
    assert not [f for f in after if f.endswith(".part")]
    if action == "copy":
        assert set(before) <= set(after)


def test_copy_checks_disk_space_first(burst, cfg, monkeypatch):
    root, _, _, groups = burst
    before = names(root)
    decide(groups, {"IMG_0001.JPG"})
    monkeypatch.setattr(shutil, "disk_usage", lambda p: argparse.Namespace(free=1000))
    with pytest.raises(SystemExit, match="磁盘空间不够"):
        pc.apply_actions(groups, root, cfg["output"], "copy")
    assert names(root) == before
    pc.apply_actions(groups, root, cfg["output"], "move")  # 同一个盘内移动不占空间
    assert "review/IMG_0002.JPG" in names(root)


def test_ctrl_c_while_moving_does_not_split_a_pair(burst, cfg, monkeypatch):
    root, _, _, groups = burst
    (root / "IMG_0001.RW2").write_bytes(b"x")
    decide(groups, {"IMG_0002.JPG", "IMG_0003.JPG", "IMG_0009.JPG"})
    move, calls = pc._move, []

    def interrupted(src, dst):
        calls.append(src)
        if len(calls) == 2:
            raise KeyboardInterrupt
        return move(src, dst)
    monkeypatch.setattr(pc, "_move", interrupted)
    with pytest.raises(KeyboardInterrupt):
        pc.apply_actions(groups, root, cfg["output"], "move")
    assert {"IMG_0001.JPG", "IMG_0001.RW2"} <= set(names(root))


@pytest.mark.parametrize("action", ["move", "copy"])
def test_shared_raw_follows_the_kept_photo(tmp_path, cfg, action):
    """a.jpg 和 a.png 共用一个 RAW: 哪张先处理都一样, RAW 跟着保留的那张。"""
    make_photo(tmp_path / "a.jpg", scene=1)
    make_photo(tmp_path / "a.png", scene=1)
    (tmp_path / "a.rw2").write_bytes(b"x")
    _, groups = pc.do_analyze(tmp_path, tmp_path / "cull_report", cfg, "off")
    decide(groups, {"a.png"})
    pc.apply_actions(groups, tmp_path, cfg["output"], action)
    assert {"keep/a.rw2", "review/a.jpg", "a.png" if action == "move" else "keep/a.png"} <= set(names(tmp_path))
    assert "review/a.rw2" not in names(tmp_path)


def test_two_raws_with_the_same_name_are_two_photos(tmp_path, cfg):
    jpg = make_photo(tmp_path / "src" / "x.jpg", scene=1)
    for ext in ("raf", "dng"):
        (tmp_path / f"a.{ext}").write_bytes(b"FUJIFILMCCD-RAW " + jpg.read_bytes())
    _, groups = pc.do_analyze(tmp_path, tmp_path / "cull_report", cfg, "off")
    decide(groups, {"a.raf"})
    pc.apply_actions(groups, tmp_path, cfg["output"], "move")
    assert {"keep/a.raf", "review/a.dng"} <= set(names(tmp_path))


def test_undo_puts_everything_back(burst, cfg, capsys):
    root, rep, _, groups = burst
    (root / "RAW").mkdir()
    for f in ("RAW/IMG_0001.RW2", "RAW/IMG_0002.RW2", "IMG_0002.xmp"):
        (root / f).write_bytes(b"x")
    before = names(root)
    decide(groups, {"IMG_0001.JPG"})
    pc.apply_actions(groups, root, cfg["output"], "move")
    assert names(root) != before
    assert pc.undo_last_move(root, rep) and names(root) == before
    assert not (root / "keep").exists() and not (root / "review").exists()
    assert not pc.undo_last_move(root, rep), "没有更早的记录"
    pc.apply_actions(groups, root, cfg["output"], "move")
    assert (root / "keep" / "IMG_0001.RW2").exists(), "撤销后可以重新 apply"


def test_undo_leaves_conflicts_alone(burst, cfg, capsys):
    root, rep, _, groups = burst
    (root / "IMG_0001.RW2").write_bytes(b"raw")
    decide(groups, {"IMG_0002.JPG"})
    pc.apply_actions(groups, root, cfg["output"], "move")
    (root / "IMG_0001.JPG").write_bytes(b"new")            # 原位置又有了同名文件
    (root / "review" / "IMG_0009.JPG").unlink()            # 用户自己删了一张
    (root / "review" / "note.txt").write_text("x")
    assert pc.undo_last_move(root, rep)
    assert (root / "IMG_0001.JPG").read_bytes() == b"new"
    assert {"review/IMG_0001.JPG", "review/IMG_0001.RW2", "review/note.txt", "IMG_0003.JPG"} <= set(names(root))
    out = capsys.readouterr().out
    assert "IMG_0009.JPG" in out and "1 张没能放回" in out
    (root / "IMG_0001.JPG").unlink()
    assert pc.undo_last_move(root, rep) and (root / "IMG_0001.RW2").exists() and (root / "IMG_0001.JPG").exists()


def test_interrupted_apply_can_be_undone(burst, cfg, monkeypatch):
    root, rep, _, groups = burst
    before = names(root)
    decide(groups, set())
    move, calls = pc._move, []

    def interrupted(src, dst):
        calls.append(src)
        if len(calls) == 3:
            raise KeyboardInterrupt
        return move(src, dst)
    monkeypatch.setattr(pc, "_move", interrupted)
    with pytest.raises(KeyboardInterrupt):
        pc.apply_actions(groups, root, cfg["output"], "move")
    monkeypatch.undo()
    assert len(list((root).glob("*.JPG"))) == 2
    assert pc.undo_last_move(root, rep) and names(root) == before


def test_same_folder_spelled_twice(tmp_path, cfg):
    """raw_subdirs 里的 RAW 和 raw 在 Windows、macOS 上是同一个文件夹, 里面的 RAW 只能算一次。"""
    (tmp_path / "RAW").mkdir()
    (tmp_path / "RAW" / "a.RW2").write_bytes(b"x")
    p = pc.Photo(tmp_path / "a.JPG", pc.datetime.now())
    assert len(pc.find_companions(p, tmp_path, cfg["output"])) == 1


def test_missing_key_message_names_the_file(tmp_path, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    (tmp_path / "config.yaml").write_text("ai:\n  provider: gemini\n", encoding="utf-8")
    c = pc.load_config(str(tmp_path / "config.yaml"), tmp_path / "personal")
    with pytest.raises(SystemExit) as e:
        pc._provider(c, None)
    assert str(tmp_path / "personal" / "config.local.yaml") in str(e.value)


def test_final_decisions_must_match_folder(burst, tmp_path):
    root, rep, manifest, _ = burst
    good = {"manifest_created": manifest["created"], "root": manifest["root"], "keep": {"1": []}}
    f = tmp_path / "final.json"
    f.write_text(json.dumps(good), encoding="utf-8")
    assert pc.locate_final(str(f), rep, manifest)[1] == good
    for bad in (dict(good, root="D:/别的文件夹"), dict(good, manifest_created="x"), {"manifest_created": manifest["created"]}, [1]):
        f.write_text(json.dumps(bad), encoding="utf-8")
        with pytest.raises(SystemExit):
            pc.locate_final(str(f), rep, manifest)


def test_newest_final_decision_wins(burst, tmp_path, monkeypatch):
    """先用 review 保存过一次, 又打开 review.html 重新选并下载: 用后保存的那份。"""
    root, rep, manifest, _ = burst
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    (tmp_path / "Downloads").mkdir()
    base = {"manifest_created": manifest["created"], "root": manifest["root"]}
    old = dict(base, saved_at="2026-12-26T10:00:00.000Z", keep={"1": ["old"]})
    new = dict(base, saved_at="2026-12-26T11:00:00.000Z", keep={"1": ["new"]})
    for in_report, downloaded in ((old, new), (new, old)):
        (rep / pc.FINAL_FILE).write_text(json.dumps(in_report), encoding="utf-8")
        (tmp_path / "Downloads" / "final_decisions (1).json").write_text(json.dumps(downloaded), encoding="utf-8")
        assert pc.locate_final(None, rep, manifest)[1]["keep"] == {"1": ["new"]}


def test_interrupted_download_is_not_offline(tmp_path, monkeypatch):
    """配置文件下完、权重没下完就中断: 下次要能继续联网下载, 不能一直停在离线模式。"""
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path))
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    snap = tmp_path / "models--a--b" / "snapshots" / "x"
    snap.mkdir(parents=True)
    (snap / "config.json").write_text("{}")
    assert not pc.hf_prefer_offline("a/b", "config.json") and "HF_HUB_OFFLINE" not in pc.os.environ
    (snap / "model.safetensors").write_bytes(b"x")
    assert pc.hf_prefer_offline("a/b", "config.json")
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)


# ---------------------------------------------------------------- 审阅页
def test_review_html_escapes_script(burst):
    root, rep, manifest, groups = burst
    batch(rep, {"1": {"keep": [1], "reason": "</script><!--<script>alert(1)"}})
    html = pc.write_review_html(root, rep, manifest, groups).read_text(encoding="utf-8")
    payload = html.split('<script id="data" type="application/json">')[1].split("</script>")[0]
    assert "<" not in payload
    assert json.loads(payload)["groups"][0]["ai"]["reason"] == "</script><!--<script>alert(1)"


@pytest.mark.parametrize("text, refs, links", [
    ("与组 27 是同一面墙", [27], ["组 27"]), ("保留组 19、20", [19, 20], ["组 19", "20"]), ("和组5重复", [5], ["组5"]),
    ("组 12–14 已保留", [12, 13, 14], ["组 12", "14"]), ("组 7-9", [7, 8, 9], ["组 7", "9"]),
    ("与组 5（P1010234）和 8 重复", [5, 8], ["组 5", "8"]), ("和组 5 日落重复", [5], ["组 5"]),
    ("与组 5、2 号更好", [5], ["组 5"]), ("每组 3 张, 本组 2 号更好", [], []), ("组 99 和组 1 都不行", [], []), ("", [], [])])
def test_groups_mentioned_in_a_reason(text, refs, links):
    parts, got = pc.split_reason(text, 1, set(range(1, 60)))
    assert got == refs and [p[1] for p in parts if isinstance(p, list)] == links
    assert "".join(p if isinstance(p, str) else p[1] for p in parts) == text


@pytest.fixture
def server(burst, monkeypatch, capsys):
    root, rep, manifest, groups = burst
    pc.write_review_html(root, rep, manifest, groups)
    monkeypatch.setattr(socket, "getfqdn", lambda *a: time.sleep(60))  # 有的 Mac 上反查域名很慢, 不能依赖它
    box = {}
    t = threading.Thread(target=lambda: box.update(saved=pc.serve_review(root, rep, manifest, False, 0)), daemon=True)
    t.start()
    url, out = None, ""
    for _ in range(100):
        out += capsys.readouterr().out
        if "http://" in out:
            url = out.split("[审阅] ")[1].split()[0]
            break
        time.sleep(0.05)
    assert url
    base = url[:url.index("/cull_report/")]
    yield root, rep, manifest, url, base, t, box
    if t.is_alive():
        post(base + "/__save__", {"manifest_created": manifest["created"], "root": manifest["root"], "keep": {}})
        t.join(5)


def get(url):
    try:
        with urllib.request.urlopen(url, timeout=5) as r:
            return r.status
    except urllib.error.HTTPError as e:
        return e.code


def post(url, data):
    req = urllib.request.Request(url, json.dumps(data).encode(), {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=5) as r:
            return r.status
    except urllib.error.HTTPError as e:
        return e.code


def test_review_server_needs_the_secret_prefix(server):
    root, rep, manifest, url, base, t, box = server
    origin = base[:base.rindex("/")]
    good = {"manifest_created": manifest["created"], "root": manifest["root"], "keep": {"1": []}}
    assert get(url) == 200 and get(base + "/IMG_0001.JPG") == 200 and get(base + "/__preview__?f=IMG_0001.JPG") == 200
    for bad in ("/", "/IMG_0001.JPG", "/cull_report/review.html", "/__preview__?f=IMG_0001.JPG"):
        assert get(origin + bad) == 404, bad
    assert get(base + "/") == 404 and get(base + "/__preview__?f=../x.jpg") == 404
    assert post(origin + "/__save__", good) == 404 and t.is_alive()


def test_review_draft_then_save(server):
    root, rep, manifest, url, base, t, box = server
    msg = {"manifest_created": manifest["created"], "root": manifest["root"], "keep": {"1": ["IMG_0002.JPG"]}}
    assert post(base + "/__draft__", dict(msg, manifest_created="别的")) == 400
    assert post(base + "/__draft__", msg) == 200
    html = pc.write_review_html(root, rep, manifest, pc.load_manifest(root, rep)[1]).read_text(encoding="utf-8")
    data = json.loads(html.split('type="application/json">')[1].split("</script>")[0])
    assert data["draft"] == msg["keep"] and data["last"] is None
    for last, expected in ((2, 2), (99, None)):  # 只记得看到哪一组, 还没改过; 不存在的组不理会
        assert post(base + "/__draft__", dict(msg, keep={}, last=last)) == 200
        html = pc.write_review_html(root, rep, manifest, pc.load_manifest(root, rep)[1]).read_text(encoding="utf-8")
        assert json.loads(html.split('type="application/json">')[1].split("</script>")[0])["last"] == expected
    assert post(base + "/__save__", msg) == 200
    t.join(5)
    assert box == {"saved": True} and not (rep / pc.DRAFT_FILE).exists()
    assert pc.locate_final(None, rep, manifest)[1]["keep"] == msg["keep"]


def page_data(html: Path) -> dict:
    return json.loads(html.read_text(encoding="utf-8").split('type="application/json">')[1].split("</script>")[0])


def test_review_after_apply(burst, cfg, monkeypatch, capsys):
    """apply 之后: 缩略图已清掉, 再 review 时重新生成; 落选的照片删掉后不再显示, 以前对它们的决定还在。"""
    root, rep, manifest, groups = burst
    batch(rep, {"1": {"keep": [1], "reason": "x"}, "2": {"keep": [], "reason": "与组 1 重复"}})
    top = groups[0].ranked()[0].path.name
    raw = Path(top).stem + ".RW2"
    (root / raw).write_bytes(b"x")
    keep = {"manifest_created": manifest["created"], "root": manifest["root"], "keep": {"1": [top], "2": []}}
    (rep / pc.FINAL_FILE).write_text(json.dumps(keep), encoding="utf-8")
    run_cli(monkeypatch, "apply", root)
    assert not (rep / "thumbs").exists() and not (rep / "sheets").exists() and not (rep / pc.REVIEW_HTML).exists()
    assert sorted(f.name for f in root.iterdir() if f.is_file()) == [top] and (root / "keep" / raw).exists()

    run_cli(monkeypatch, "review", root, "--no-serve")
    assert "已经 apply 过" in capsys.readouterr().out and len(list((rep / "thumbs").iterdir())) == 4
    at = {p["file"]: p["at"] for g in page_data(rep / pc.REVIEW_HTML)["groups"] for p in g["photos"]}
    assert at[top] == top and at["IMG_0009.JPG"] == "review/IMG_0009.JPG"

    shutil.rmtree(root / "review")
    run_cli(monkeypatch, "review", root, "--no-serve")
    assert "3 张照片已不在文件夹里" in capsys.readouterr().out
    data = page_data(rep / pc.REVIEW_HTML)
    assert [[p["file"] for p in g["photos"]] for g in data["groups"]] == [[top]] and data["final"] == {"1": [top]}

    box = {}
    _, groups = pc.load_manifest(root, rep)
    t = threading.Thread(target=lambda: box.update(ok=pc.serve_review(root, rep, manifest, False, 0)), daemon=True)
    t.start()
    out = ""
    while "http://" not in out:
        time.sleep(0.05)
        out += capsys.readouterr().out
    base = out.split("[审阅] ")[1].split("/cull_report/")[0]
    assert post(base + "/__save__", dict(keep, keep={"1": []})) == 200  # 页面上只剩组 1, 这次连它也不要了
    t.join(5)
    assert json.loads((rep / pc.FINAL_FILE).read_text(encoding="utf-8"))["keep"] == {"1": [], "2": []}
    run_cli(monkeypatch, "apply", root)
    assert names(root) == sorted([f"review/{top}", f"review/{raw}"]), "RAW 从 keep/ 跟着去 review/"
    assert "缺少" not in capsys.readouterr().out


def test_recommendation_after_the_recommended_photo_is_deleted(burst, cfg, monkeypatch):
    """AI 和本地都推荐 1 号, 用户留了 2 号并删掉 review/: 不能因此把 2 号标成建议删除, 采用推荐时也不能把它扔掉。"""
    root, rep, manifest, groups = burst
    a, b, _ = (p.path.name for p in groups[0].ranked())
    batch(rep, {"1": {"keep": [1], "reason": "x"}, "2": {"keep": [], "reason": "糊"}})
    keep = {"manifest_created": manifest["created"], "root": manifest["root"], "keep": {"1": [b], "2": ["IMG_0009.JPG"]}}
    (rep / pc.FINAL_FILE).write_text(json.dumps(keep), encoding="utf-8")
    run_cli(monkeypatch, "apply", root)
    shutil.rmtree(root / "review")
    run_cli(monkeypatch, "review", root, "--no-serve")
    one, two = page_data(rep / pc.REVIEW_HTML)["groups"]
    assert one["ai"]["keep"] == [b] and one["photos"][0]["local_keep"] and two["ai"]["keep"] == []
    for use in ("ai", "local"):
        run_cli(monkeypatch, "apply", root, "--use", use)
        assert b in names(root), use


def test_review_starts_from_what_was_applied(burst, monkeypatch):
    """决定来自 --use ai 或下载目录时, 之后的审阅也要从实际执行的结果开始; 被替换的旧决定归档。"""
    root, rep, manifest, groups = burst
    batch(rep, {"1": {"keep": [2], "reason": "x"}, "2": {"keep": [], "reason": "糊"}})
    second = groups[0].ranked()[1].path.name
    old = {"manifest_created": manifest["created"], "root": manifest["root"], "saved_at": "2026-12-01T00:00:00.000Z",
           "keep": {"1": [], "2": []}}
    (rep / pc.FINAL_FILE).write_text(json.dumps(old), encoding="utf-8")
    run_cli(monkeypatch, "apply", root, "--use", "ai")
    assert json.loads((rep / pc.FINAL_FILE).read_text(encoding="utf-8"))["keep"] == {"1": [second], "2": []}
    assert len(list(rep.glob("archive_*/" + pc.FINAL_FILE))) == 1
    other = root.parent / "mine.json"
    other.write_text(json.dumps(dict(old, saved_at="2026-12-02T00:00:00.000Z", keep={"1": [], "2": ["IMG_0009.JPG"]})), encoding="utf-8")
    run_cli(monkeypatch, "apply", root, "--decisions", other)
    now = json.loads((rep / pc.FINAL_FILE).read_text(encoding="utf-8"))
    assert now["keep"] == {"1": [], "2": ["IMG_0009.JPG"]} and now["saved_at"] == "2026-12-02T00:00:00.000Z"


def test_analyze_does_not_discard_an_applied_folder(tmp_path, cfg, monkeypatch, capsys):
    conf = tmp_path / "config.yaml"
    conf.write_text(yaml.safe_dump({k: cfg[k] for k in ("scoring", "quality", "selection", "ai")}), encoding="utf-8")
    root = tmp_path / "trip"
    for i in range(2):
        make_photo(root / "day1" / f"P{i}.JPG", scene=1, time=f"2026:01:01 10:00:0{i}")
    run_cli(monkeypatch, "analyze", root, "--subfolders", "--config", conf)
    run_cli(monkeypatch, "apply", root, "--subfolders", "--use", "local", "--config", conf)
    old = (root / "day1/cull_report/manifest.json").read_bytes()
    make_photo(root / "day1" / "NEW.JPG", scene=3)
    make_photo(root / "day2" / "Q.JPG", scene=2)
    capsys.readouterr()
    run_cli(monkeypatch, "analyze", root, "--subfolders", "--config", conf)
    out = capsys.readouterr().out
    assert "已经 apply 过" in out and "1 张没分析过的照片: NEW.JPG" in out
    assert (root / "day1/cull_report/manifest.json").read_bytes() == old and (root / "day2/cull_report/manifest.json").exists()
    for argv in (("analyze", root / "day1"), (root / "day1", "--ai", "off", "--action", "move")):
        with pytest.raises(SystemExit, match="--redo"):
            run_cli(monkeypatch, *argv, "--config", conf)
    run_cli(monkeypatch, "analyze", root / "day1", "--redo", "--config", conf)
    assert (root / "day1/cull_report/manifest.json").read_bytes() != old
    assert len(list((root / "day1/cull_report").glob("archive_*/manifest.json"))) == 1
    run_cli(monkeypatch, "undo", root / "day1", "--config", conf)
    run_cli(monkeypatch, "analyze", root / "day1", "--config", conf)  # 撤销之后可以照常重新分析


def test_nothing_left_to_judge_after_photos_are_deleted(burst, cfg, monkeypatch, capsys):
    root, rep, _, _ = burst
    run_cli(monkeypatch, "apply", root, "--use", "local")
    shutil.rmtree(root / "review")
    capsys.readouterr()
    run_cli(monkeypatch, "pending", root)
    out = capsys.readouterr().out
    assert "相似组取舍: 共 0 组" in out and "单张复核:   共 1 张, 剩余 1 张" in out


@pytest.mark.parametrize("value", ["D:/keep", "/keep", "../keep", "", "."])
def test_keep_folder_must_be_inside_the_photo_folder(tmp_path, value):
    (tmp_path / "config.yaml").write_text(yaml.safe_dump({"output": {"keep_dir": value}}), encoding="utf-8")
    if value == "D:/keep" and pc.sys.platform != "win32":
        return
    with pytest.raises(SystemExit, match="keep_dir"):
        pc.load_config(str(tmp_path / "config.yaml"))


def test_raw_only_photo_can_be_viewed_after_apply(tmp_path, cfg, capsys):
    jpg = make_photo(tmp_path / "src" / "x.jpg", scene=1)
    root = tmp_path / "trip"
    root.mkdir()
    (root / "a.raf").write_bytes(b"FUJIFILMCCD-RAW " + b"\0" * 100 + jpg.read_bytes())
    rep = root / "cull_report"
    manifest, groups = pc.do_analyze(root, rep, cfg, "off")
    decide(groups, {"a.raf"})
    pc.apply_actions(groups, root, cfg["output"], "move")
    assert names(root) == ["keep/a.raf"]
    pc.write_review_html(root, rep, manifest, pc.load_manifest(root, rep)[1])
    capsys.readouterr()
    threading.Thread(target=lambda: pc.serve_review(root, rep, manifest, False, 0), daemon=True).start()
    out = ""
    while "http://" not in out:
        time.sleep(0.05)
        out += capsys.readouterr().out
    base = out.split("[审阅] ")[1].split("/cull_report/")[0]
    assert get(base + "/__preview__?f=keep/a.raf") == 200
    for bad in ("a.raf", "../src/x.jpg", "keep/../../src/x.jpg", "cull_report/manifest.json", str(jpg)):
        assert get(base + "/__preview__?f=" + urllib.parse.quote(bad)) == 404, bad
    assert post(base + "/__save__", {"manifest_created": manifest["created"], "root": manifest["root"], "keep": {}}) == 200


def test_sheets_are_rebuilt_when_needed(burst, cfg, monkeypatch, capsys):
    root, rep, _, groups = burst
    run_cli(monkeypatch, "apply", root, "--use", "local")
    run_cli(monkeypatch, "undo", root)
    assert not (rep / "sheets").exists()
    run_cli(monkeypatch, "pending", root)
    assert [(rep / g.sheet).is_file() for g in groups] == [True, False], "只重建这一批要看的"
    batch(rep, {"1": {"keep": [1], "reason": "x"}})
    run_cli(monkeypatch, "pending", root)
    assert (rep / groups[1].sheet).is_file()


def test_review_port_is_not_shared(burst):
    root, rep, manifest, groups = burst
    pc.write_review_html(root, rep, manifest, groups)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        s.listen()
        with pytest.raises(SystemExit):
            pc.serve_review(root, rep, manifest, False, s.getsockname()[1])


# ---------------------------------------------------------------- 整个流程(命令行入口)
def run_cli(monkeypatch, *argv):
    monkeypatch.setattr("sys.argv", ["shotpick", *map(str, argv)])
    pc.main()


def test_cli_flow(tmp_path, cfg, monkeypatch, capsys):
    conf = tmp_path / "conf" / "config.yaml"
    conf.parent.mkdir()
    conf.write_text(yaml.safe_dump({k: cfg[k] for k in ("scoring", "quality", "selection", "ai")}), encoding="utf-8")
    root = tmp_path / "trip"
    for day in ("day1", "day2"):
        for i in range(2):
            make_photo(root / day / f"P{i}.JPG", scene=1, time=f"2026:01:01 10:00:0{i}")
    run_cli(monkeypatch, "sample", root, "--subfolders", "--config", conf)
    run_cli(monkeypatch, "analyze", root, "--subfolders", "--config", conf)
    run_cli(monkeypatch, "pending", root, "--subfolders", "--config", conf)
    assert "batch_001.json" in capsys.readouterr().out
    for day in ("day1", "day2"):
        batch(root / day / "cull_report", {"1": {"keep": [1], "reason": "x"}})
    run_cli(monkeypatch, "pending", root, "--subfolders", "--config", conf)
    assert "全部文件夹评判完成" in capsys.readouterr().out
    run_cli(monkeypatch, "apply", root, "--subfolders", "--use", "ai", "--action", "move", "--config", conf)
    for day in ("day1", "day2"):
        assert len(list((root / day).glob("*.JPG"))) == len(list((root / day / "review").iterdir())) == 1
    run_cli(monkeypatch, "undo", root, "--subfolders", "--config", conf)
    assert names(root) == ["day1/P0.JPG", "day1/P1.JPG", "day2/P0.JPG", "day2/P1.JPG"]


def test_apply_and_review_say_what_is_not_saved(burst, monkeypatch, capsys):
    root, rep, manifest, _ = burst
    data = {"manifest_created": manifest["created"], "root": manifest["root"], "keep": {"1": ["IMG_0002.JPG"]}}
    (rep / pc.DRAFT_FILE).write_text(json.dumps(dict(data, saved_at="2026-01-02")), encoding="utf-8")
    with pytest.raises(SystemExit):  # 只有草稿, 没有保存过
        run_cli(monkeypatch, "apply", root)
    assert "1 组修改还没点" in capsys.readouterr().out
    (rep / pc.FINAL_FILE).write_text(json.dumps(dict(data, saved_at="2026-01-03")), encoding="utf-8")
    run_cli(monkeypatch, "apply", root, "--action", "report")  # 草稿比保存的旧, 不必提醒
    assert "还没点" not in capsys.readouterr().out
    run_cli(monkeypatch, "review", root, "--no-serve")
    assert "已经 apply 过" not in capsys.readouterr().out
    run_cli(monkeypatch, "apply", root)
    run_cli(monkeypatch, "review", root, "--no-serve")
    assert "已经 apply 过" in capsys.readouterr().out


def test_folder_analysed_with_the_old_plant_mode(burst, monkeypatch, capsys):
    """植物模式已去掉; 以前分析、评判过的文件夹仍能审阅和执行, 植物照留在原处, 风景照进 keep/。"""
    root, rep, manifest, groups = burst
    (rep / pc.MANIFEST).write_text(json.dumps(dict(manifest, profile="plant")), encoding="utf-8")
    for args in (("judge", root), ("pending", root)):
        with pytest.raises(SystemExit, match="植物模式"):
            run_cli(monkeypatch, *args)
    batch(rep, {"1": {"keep": [1, 2], "kind": "plant", "reason": "3 重复"}, "2": {"keep": [1], "kind": "scene"}})
    run_cli(monkeypatch, "pending", root)
    run_cli(monkeypatch, "review", root, "--no-serve")
    assert "全部评判完成" in capsys.readouterr().out
    run_cli(monkeypatch, "apply", root, "--use", "ai")
    dropped = groups[0].ranked()[2].path.name
    kept = [p.path.name for p in groups[0].ranked()[:2]]
    assert [n for n in names(root) if "cull_report" not in n] == sorted(kept + ["keep/IMG_0009.JPG", f"review/{dropped}"])


def test_cli_without_arguments_shows_help(monkeypatch, capsys):
    run_cli(monkeypatch)
    out = capsys.readouterr().out
    assert "analyze" in out and "review" in out
