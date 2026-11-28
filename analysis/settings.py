# -*- coding: utf-8 -*-
"""
用户级设置存储 (User-level settings store)
=============================================================================
把"跨会话需要记住"的少量偏好落盘，避免每次启动重新选择：

- `weights_path`：检测权重 .pt 的绝对路径。打包成 exe 后，权重不在只读的
  `_MEIPASS` 里，必须由用户指定一次，之后所有作业默认使用它。

落盘位置（按优先级）：
1. 显式传入 `path`；
2. Windows：`%LOCALAPPDATA%/CampusMotion/config.json`；
3. 其它平台：`~/.config/campusmotion/config.json`。

写入采用"临时文件 + 原子替换"，避免断电/崩溃留下半截 JSON。
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any, Dict, Optional

APP_DIR_NAME = "CampusMotion"
CONFIG_FILENAME = "config.json"
_MAX_BYTES = 256 * 1024


def user_config_dir() -> Path:
    """返回用户级配置目录（不存在时由调用方按需创建）。"""
    if os.name == "nt":
        base = os.environ.get("LOCALAPPDATA", "").strip()
        if base:
            return Path(base).expanduser() / APP_DIR_NAME
    return Path.home() / ".config" / "campusmotion"


def default_config_path() -> Path:
    return user_config_dir() / CONFIG_FILENAME


def _validate_weight_path(value: Any) -> str:
    """校验权重路径：必须是已存在文件的绝对/可展开路径且后缀为 .pt。"""
    if not isinstance(value, str) or not value.strip():
        raise ValueError("weights_path 必须是非空字符串")
    path = Path(value.strip()).expanduser()
    if path.suffix.lower() != ".pt":
        raise ValueError(f"权重文件必须以 .pt 结尾: {path}")
    if not path.is_file():
        raise ValueError(f"权重文件不存在: {path}")
    return str(path.resolve())


class SettingsStore:
    """极简 JSON 设置存储；读取失败一律退回空设置，绝不因脏文件阻塞启动。"""

    def __init__(self, path: Optional[str | Path] = None) -> None:
        self._path = Path(path).expanduser() if path is not None else default_config_path()

    @property
    def path(self) -> Path:
        return self._path

    def load(self) -> Dict[str, Any]:
        try:
            if self._path.is_file() and self._path.stat().st_size <= _MAX_BYTES:
                with open(self._path, "r", encoding="utf-8") as fh:
                    data = json.load(fh)
                if isinstance(data, dict):
                    return data
        except (OSError, ValueError, UnicodeDecodeError):
            pass
        return {}

    def save(self, data: Dict[str, Any]) -> Dict[str, Any]:
        if not isinstance(data, dict):
            raise ValueError("设置内容必须是 JSON 对象")
        payload = json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True)
        if len(payload.encode("utf-8")) > _MAX_BYTES:
            raise ValueError("设置内容过大")
        self._path.parent.mkdir(parents=True, exist_ok=True)
        handle, tmp_name = tempfile.mkstemp(
            prefix=".config-", suffix=".tmp", dir=str(self._path.parent)
        )
        try:
            with os.fdopen(handle, "w", encoding="utf-8", newline="\n") as fh:
                fh.write(payload)
                fh.write("\n")
            os.replace(tmp_name, self._path)
        except BaseException:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise
        return data

    # ------------------------------------------------------------------ 权重
    def get_weights_path(self) -> Optional[str]:
        """返回已保存的权重路径；文件已被删除时返回 None（不自动清理，避免隐藏副作用）。"""
        value = self.load().get("weights_path")
        if isinstance(value, str) and value.strip() and Path(value).expanduser().is_file():
            return value
        return None

    def set_weights_path(self, value: Optional[str]) -> Dict[str, Any]:
        """保存或清除默认权重；传 None / 空串表示清除。"""
        data = self.load()
        if value is None or (isinstance(value, str) and not value.strip()):
            data.pop("weights_path", None)
            self.save(data)
            return {"weights_path": None}
        resolved = _validate_weight_path(value)
        data["weights_path"] = resolved
        self.save(data)
        return {"weights_path": resolved}

    def describe(self) -> Dict[str, Any]:
        """给前端/诊断用的摘要信息。"""
        stored = self.load()
        saved = stored.get("weights_path")
        return {
            "config_path": str(self._path),
            "weights_path": saved if isinstance(saved, str) else None,
            "weights_available": self.get_weights_path(),
        }
