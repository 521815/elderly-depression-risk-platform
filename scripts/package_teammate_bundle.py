#!/usr/bin/env python3
"""Create a teammate-ready source and portable desktop application bundle."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import stat
import subprocess
import zipfile
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]
CHARLS_SOURCE = (
    PROJECT.parent
    / "中国健康与养老追踪调查数据库（2011-2020官网原始数据初步清洗后）"
)
CMDC_SOURCE = PROJECT.parent / "新数据集1"
TOP_LEVEL_FILES = [
    ".env.example",
    ".gitignore",
    "AGENTS.md",
    "COLLABORATION.md",
    "Dockerfile",
    "README.md",
    "docker-compose.yml",
    "requirements.txt",
]
SOURCE_DIRS = [
    "backend_api",
    "collaboration",
    "prompts",
    "scripts",
    "src",
    "tests",
    "webapp",
]
PUBLIC_DATA_FILES = [
    "data/README.md",
    "data/dialogue_intent_seeds.json",
    "data/dialogue_intent_seeds_extra.json",
    "data/medical_kb/README.md",
    "data/medical_kb/medlineplus_topics.json",
    "data/research_dialogues/README.md",
    "data/research_dialogues/dialogue_sessions_template.csv",
]
PUBLIC_OUTPUT_FILES = [
    "output/AppIcon.icns",
    "output/dialogue_intent_model.pkl",
    "output/dialogue_intent_report.json",
    "output/dialogue_response_policy.pkl",
    "output/dialogue_response_policy_report.json",
]
IGNORE_NAMES = {
    ".DS_Store",
    ".git",
    ".pytest_cache",
    "__pycache__",
    ".venv",
}
IGNORE_SUFFIXES = {".pyc", ".pyo", ".log", ".docx", ".pptx"}
PRIVATE_DATA_NAMES = {
    "auth.sqlite",
    "user_records.sqlite",
    "账号清单.txt",
    "账号密码记录.txt",
    "user_records",
}
PRIVATE_OUTPUT_NAMES = {
    "archive",
    "desktop_app.lock",
    "desktop_backend.log",
    "desktop_webapp.log",
    "frontend_main.png",
    "jobs_history.jsonl",
    "webapp.log",
}


def _ignore(directory: str, names: list[str]) -> set[str]:
    ignored = set()
    for name in names:
        path = Path(directory) / name
        if name in IGNORE_NAMES or path.suffix in IGNORE_SUFFIXES:
            ignored.add(name)
    return ignored


def _write_executable(path: Path, content: str) -> None:
    path.write_text(content, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


def _copy_source(destination: Path) -> None:
    destination.mkdir(parents=True)
    for name in TOP_LEVEL_FILES:
        source = PROJECT / name
        if source.exists():
            shutil.copy2(source, destination / name)

    for name in SOURCE_DIRS:
        source = PROJECT / name
        if not source.exists():
            continue
        target = destination / name
        shutil.copytree(source, target, ignore=_ignore)

    docs = destination / "docs"
    docs.mkdir()
    for source in sorted((PROJECT / "docs").glob("*.md")):
        shutil.copy2(source, docs / source.name)

    for relative in PUBLIC_DATA_FILES + PUBLIC_OUTPUT_FILES:
        source = PROJECT / relative
        if source.exists():
            target = destination / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)

    (destination / ".streamlit").mkdir(exist_ok=True)
    streamlit_config = PROJECT / ".streamlit" / "config.toml"
    if streamlit_config.exists():
        shutil.copy2(streamlit_config, destination / ".streamlit" / "config.toml")

    (destination / "data").mkdir(exist_ok=True)
    (destination / "output").mkdir(exist_ok=True)
    (destination / "paper").mkdir(exist_ok=True)
    (destination / "browse").mkdir(exist_ok=True)


def _link_or_copy(source: str, destination: str, **_: object) -> str:
    try:
        os.link(source, destination)
    except OSError:
        return shutil.copy2(source, destination)
    return destination


def _copy_authorized_data(destination: Path) -> None:
    target_data = destination / "data"
    target_data.mkdir(exist_ok=True)
    for source in sorted((PROJECT / "data").iterdir()):
        if source.name in PRIVATE_DATA_NAMES:
            continue
        target = target_data / source.name
        if source.is_dir():
            shutil.copytree(
                source,
                target,
                copy_function=_link_or_copy,
                ignore=_ignore,
                dirs_exist_ok=True,
            )
        else:
            _link_or_copy(str(source), str(target))

    legacy_charls = target_data / "charls" / "legacy"
    if CHARLS_SOURCE.exists() and not legacy_charls.exists():
        shutil.copytree(
            CHARLS_SOURCE,
            legacy_charls,
            copy_function=_link_or_copy,
            ignore=_ignore,
        )
    cmdc = target_data / "cmdc"
    if CMDC_SOURCE.exists() and not cmdc.exists():
        shutil.copytree(
            CMDC_SOURCE,
            cmdc,
            copy_function=_link_or_copy,
            ignore=_ignore,
        )

    target_output = destination / "output"
    target_output.mkdir(exist_ok=True)
    for source in sorted((PROJECT / "output").iterdir()):
        if source.name in PRIVATE_OUTPUT_NAMES or source.suffix == ".log":
            continue
        target = target_output / source.name
        if source.is_dir():
            shutil.copytree(
                source,
                target,
                copy_function=_link_or_copy,
                ignore=_ignore,
            )
        else:
            _link_or_copy(str(source), str(target))


def _requirements_for_teammates() -> str:
    """Keep the teammate setup install lighter than optional research extras."""
    required = []
    for line in (PROJECT / "requirements.txt").read_text(encoding="utf-8").splitlines():
        text = line.strip()
        if not text or text.startswith("#"):
            continue
        if text.split(">=", 1)[0].lower() in {"shap", "transformers", "sentencepiece"}:
            continue
        required.append(text)
    return "\n".join(required) + "\n"


def _setup_script(include_authorized_data: bool = False) -> str:
    data_append = ""
    if include_authorized_data:
        data_append = (
            "printf '\\nCHARLS_ROOT=%s\\nCMDC_ROOT=%s\\nMPDD_ROOT=%s\\n' "
            '"$PROJECT/data/charls/legacy" "$PROJECT/data/cmdc" '
            '"$PROJECT/data/mpdd" >> "$PROJECT/.env"'
        )
    return r"""#!/bin/bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
PROJECT="$ROOT/source"
cd "$PROJECT"

PYTHON_BIN="${PYTHON_BIN:-}"
if [ -z "$PYTHON_BIN" ]; then
  for candidate in python3 /usr/local/bin/python3 /opt/homebrew/bin/python3; do
    if command -v "$candidate" >/dev/null 2>&1; then
      PYTHON_BIN="$(command -v "$candidate")"
      break
    fi
  done
fi

if [ -z "$PYTHON_BIN" ]; then
  osascript -e 'display dialog "未找到 Python 3。请先安装 Python 3.11 或更高版本。" buttons {"好"} default button 1 with icon stop'
  exit 1
fi
if ! "$PYTHON_BIN" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 11) else 1)'; then
  osascript -e 'display dialog "Python 版本过低，请安装 Python 3.11 或更高版本。" buttons {"好"} default button 1 with icon stop'
  exit 1
fi

if [ ! -x "$PROJECT/.venv/bin/python" ]; then
  "$PYTHON_BIN" -m venv "$PROJECT/.venv"
fi

"$PROJECT/.venv/bin/python" -m pip install --upgrade pip
"$PROJECT/.venv/bin/python" -m pip install -r "$ROOT/requirements-runtime.txt"

if [ ! -f "$PROJECT/.env" ]; then
  ADMIN_PASSWORD="$(osascript -e 'text returned of (display dialog "请设置管理员密码（至少8位，包含大小写字母）" default answer "" with hidden answer buttons {"取消", "确定"} default button 2)' 2>/dev/null || true)"
  USER_PASSWORD="$(osascript -e 'text returned of (display dialog "请设置普通用户体验账号密码（至少8位，包含大小写字母）" default answer "" with hidden answer buttons {"取消", "确定"} default button 2)' 2>/dev/null || true)"
  if [ -z "$ADMIN_PASSWORD" ] || [ -z "$USER_PASSWORD" ]; then
    osascript -e 'display dialog "未设置密码，配置已取消。" buttons {"好"} default button 1 with icon stop'
    exit 1
  fi
  if ! ADMIN_PASSWORD="$ADMIN_PASSWORD" USER_PASSWORD="$USER_PASSWORD" \
    "$PROJECT/.venv/bin/python" -c 'import os, re, sys; p=[os.environ["ADMIN_PASSWORD"], os.environ["USER_PASSWORD"]]; sys.exit(0 if all(len(x) >= 8 and re.search("[a-z]", x) and re.search("[A-Z]", x) for x in p) else 1)'; then
    osascript -e 'display dialog "密码至少8位，并且同时包含大写和小写字母。" buttons {"好"} default button 1 with icon stop'
    exit 1
  fi
  PROJECT="$PROJECT" ADMIN_PASSWORD="$ADMIN_PASSWORD" USER_PASSWORD="$USER_PASSWORD" \
    "$PROJECT/.venv/bin/python" -c 'import os; from pathlib import Path; Path(os.environ["PROJECT"]).joinpath(".env").write_text("\n".join(["DEFAULT_ADMIN_USERNAME=mintz", "DEFAULT_ADMIN_PASSWORD=" + os.environ["ADMIN_PASSWORD"], "DEFAULT_USER_USERNAME=careuser01", "DEFAULT_USER_PASSWORD=" + os.environ["USER_PASSWORD"], ""]), encoding="utf-8")'
  AUTHORIZED_DATA_APPEND
  chmod 600 "$PROJECT/.env"
fi

osascript -e 'display dialog "环境配置完成。以后可直接双击“老年抑郁风险筛查.app”。" buttons {"好"} default button 1 with icon note'
""".replace("AUTHORIZED_DATA_APPEND", data_append)


def _launch_script() -> str:
    return r"""#!/bin/bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
PROJECT="$ROOT/source"
PYTHON="$PROJECT/.venv/bin/python"

if [ ! -x "$PYTHON" ]; then
  osascript -e 'display dialog "请先双击“首次配置运行环境.command”完成安装。" buttons {"好"} default button 1 with icon stop'
  exit 1
fi

if [ ! -f "$PROJECT/.env" ]; then
  osascript -e 'display dialog "缺少账号配置，请先运行“首次配置运行环境.command”。" buttons {"好"} default button 1 with icon stop'
  exit 1
fi

export PATH="$(dirname "$PYTHON"):/usr/bin:/bin:/usr/sbin:/sbin"
export ELDERLY_APP_BUNDLE_ID="com.elderly.depression.teammate"
exec "$PYTHON" "$PROJECT/scripts/desktop_app.py"
"""


def _edit_env_script() -> str:
    return r"""#!/bin/bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
PROJECT="$ROOT/source"

if [ ! -f "$PROJECT/.env" ]; then
  osascript -e 'display dialog "账号配置尚未创建。请先双击“首次配置运行环境.command”。" buttons {"好"} default button 1 with icon note'
  exit 1
fi

open -e "$PROJECT/.env"
"""


def _app_launcher() -> str:
    return r"""#!/bin/bash
set -euo pipefail

APP_BUNDLE="$(cd "$(dirname "$0")/../.." && pwd)"
ROOT="$(cd "$APP_BUNDLE/.." && pwd)"
PROJECT="$ROOT/source"
PYTHON="$PROJECT/.venv/bin/python"

if [ ! -x "$PYTHON" ]; then
  osascript -e 'display dialog "这是首次运行。请先双击包内的“首次配置运行环境.command”。" buttons {"好"} default button 1 with icon note'
  exit 1
fi
if [ ! -f "$PROJECT/.env" ]; then
  osascript -e 'display dialog "缺少账号配置，请先运行“首次配置运行环境.command”。" buttons {"好"} default button 1 with icon stop'
  exit 1
fi

export PATH="$(dirname "$PYTHON"):/usr/bin:/bin:/usr/sbin:/sbin"
exec "$PYTHON" "$PROJECT/scripts/desktop_app.py"
"""


def _build_app(package_root: Path) -> Path:
    app = package_root / "老年抑郁风险筛查.app"
    macos = app / "Contents" / "MacOS"
    resources = app / "Contents" / "Resources"
    macos.mkdir(parents=True)
    resources.mkdir(parents=True)
    _write_executable(macos / "launcher", _app_launcher())
    info = PROJECT / "scripts" / "native_app" / "Info.plist"
    shutil.copy2(info, app / "Contents" / "Info.plist")
    subprocess.run(
        [
            "plutil",
            "-replace",
            "CFBundleIdentifier",
            "-string",
            "com.elderly.depression.teammate",
            str(app / "Contents" / "Info.plist"),
        ],
        check=True,
    )
    subprocess.run(
        [
            "plutil",
            "-replace",
            "CFBundleDisplayName",
            "-string",
            "老年抑郁风险筛查",
            str(app / "Contents" / "Info.plist"),
        ],
        check=True,
    )
    icon = PROJECT / "output" / "AppIcon.icns"
    if icon.exists():
        shutil.copy2(icon, resources / "AppIcon.icns")
    return app


def _readme(include_authorized_data: bool = False) -> str:
    data_text = (
        "包含 CHARLS、MPDD、CMDC、MODMA 授权数据和当前可运行模型。"
        if include_authorized_data
        else "不包含 CHARLS、MPDD、CMDC、MODMA 原始数据。"
    )
    return f"""# 老年抑郁风险预测大模型：组员交付包

## 包内内容

- `source/`：完整程序源码、前端、后端、对话 Agent、测试和公开文档
- `老年抑郁风险筛查.app`：便携桌面入口
- `首次配置运行环境.command`：一次性安装 Python 依赖并创建本地账号
- `编辑账号配置.command`：打开隐藏的 `.env` 配置
- `启动程序.command`：源码方式启动，便于开发调试
- `requirements-runtime.txt`：运行桌面程序所需依赖
- 授权数据：{data_text}

## 首次运行

1. 解压整个压缩包，不要只把 `.app` 单独拖出来。
2. 双击 `首次配置运行环境.command`。
3. 按提示设置管理员密码和普通用户体验账号密码。
4. 配置完成后，双击 `老年抑郁风险筛查.app`。

`.env` 是隐藏的文本配置文件，不需要双击，也不能把 `.env.example` 直接改后缀当成配置。首次配置脚本会自动创建它；以后需要查看配置，双击 `编辑账号配置.command`。

如果 macOS 提示来源未知，请在 Finder 中右键 App，选择“打开”。

## 数据与隐私

本交付包仅供项目组内部使用。{data_text} 不包含项目负责人的账号库、API Key 和个人对话记录，也不包含论文、导师汇报材料。

## 开发启动

```bash
cd source
source .venv/bin/activate
python scripts/desktop_app.py
```

## 主要目录

- `backend_api/`：Flask API 与对话 Agent
- `webapp/`：Streamlit 桌面界面与本地客户端
- `src/elderly_depression/`：数据、模型、风险评分、对话策略
- `prompts/`：运行时 Prompt
- `tests/`：单元测试与回归测试
- `docs/`：系统说明、数据边界和更新日志
"""


def _zip_tree(source: Path, archive: Path) -> None:
    if Path("/usr/bin/ditto").exists():
        archive.unlink(missing_ok=True)
        subprocess.run(
            [
                "/usr/bin/ditto",
                "-c",
                "-k",
                "--sequesterRsrc",
                "--keepParent",
                str(source),
                str(archive),
            ],
            check=True,
        )
        return
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as handle:
        for path in sorted(source.rglob("*")):
            if path.is_dir():
                continue
            relative = path.relative_to(source)
            if "__pycache__" in relative.parts or path.name == ".DS_Store":
                continue
            handle.write(path, relative)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        default=str(Path.home() / "Desktop" / "老年抑郁风险预测大模型_组员交付包_20261203.zip"),
    )
    parser.add_argument(
        "--include-authorized-data",
        action="store_true",
        help="Include CHARLS/MPDD/CMDC/MODMA and runnable model artifacts",
    )
    args = parser.parse_args()
    output = Path(args.output)
    build_root = Path("/tmp") / "elderly-depression-teammate-package"
    package_name = "老年抑郁风险预测大模型_组员交付包"
    package_root = build_root / package_name
    if build_root.exists():
        shutil.rmtree(build_root)
    package_root.mkdir(parents=True)

    _copy_source(package_root / "source")
    if args.include_authorized_data:
        _copy_authorized_data(package_root / "source")
    (package_root / "requirements-runtime.txt").write_text(
        _requirements_for_teammates(),
        encoding="utf-8",
    )
    _write_executable(
        package_root / "首次配置运行环境.command",
        _setup_script(args.include_authorized_data),
    )
    _write_executable(
        package_root / "编辑账号配置.command",
        _edit_env_script(),
    )
    _write_executable(package_root / "启动程序.command", _launch_script())
    (package_root / "README_组员使用说明.md").write_text(
        _readme(args.include_authorized_data),
        encoding="utf-8",
    )
    app = _build_app(package_root)
    subprocess.run(["codesign", "--force", "--deep", "--sign", "-", str(app)], check=True)
    _zip_tree(package_root, output)
    included = [
        "source code",
        "portable desktop app",
        "setup and launch scripts",
        "public docs",
        "dialogue runtime models",
    ]
    excluded = [
        "account databases",
        "API keys",
        "personal dialogue records",
        "papers",
    ]
    if args.include_authorized_data:
        included.append("authorized CHARLS/MPDD/CMDC/MODMA data and model artifacts")
    else:
        excluded.append("authorized research data and licensed model weights")
    manifest = {
        "archive": str(output),
        "size_bytes": output.stat().st_size,
        "source_files": sum(
            1
            for path in (package_root / "source").rglob("*")
            if path.is_file()
        ),
        "included": included,
        "excluded": excluded,
    }
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
