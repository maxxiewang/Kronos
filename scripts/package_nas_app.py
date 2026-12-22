"""Package the NAS application independently of the CPU Docker runtime image."""
import argparse
import hashlib
import json
import subprocess
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "outputs/nas-deploy"
LOCAL_IMAGE = "ghcr.io/maxxiewang/kronos:latest"


def application_files():
    files = [ROOT / "LICENSE", ROOT / "nas/seed.json", ROOT / "nas/requirements.txt"]
    for folder in ("model", "scripts", "nas"):
        files.extend(sorted((ROOT / folder).glob("*.py")))
    for folder in ("nas/templates", "nas/static"):
        files.extend(sorted(path for path in (ROOT / folder).rglob("*") if path.is_file()
                            and not path.name.startswith(".")))
    return files


def package(output, revision, runtime_image):
    output.mkdir(parents=True, exist_ok=True)
    path = output / f"kronos-local-app-{revision}.zip"
    compose = (ROOT / "nas/compose.local.yaml").read_text()
    local = compose.replace("${KRONOS_RUNTIME_IMAGE:-" + LOCAL_IMAGE + "}", LOCAL_IMAGE)
    fixed = compose.replace("${KRONOS_RUNTIME_IMAGE:-" + LOCAL_IMAGE + "}", runtime_image)
    hashes = {}
    with ZipFile(path, "w", ZIP_DEFLATED, compresslevel=9) as archive:
        for file in application_files():
            relative = file.relative_to(ROOT).as_posix()
            data = file.read_bytes()
            hashes[relative] = hashlib.sha256(data).hexdigest()
            archive.writestr("kronos-app/" + relative, data)
        archive.writestr("compose-local-app.yaml", local)
        archive.writestr("compose-fixed-runtime.yaml", fixed)
        archive.writestr("kronos-app.sha256.json", json.dumps(hashes, indent=2))
        archive.writestr("README.md", f"""# Kronos NAS 本地程序包 {revision}

当前与未来应用更新均使用 `state/kronos-app/`，容器只读挂载到 `/app`。

- NAS 已有 `ghcr.io/maxxiewang/kronos:latest` 本地镜像时，使用 `compose-local-app.yaml`，两个容器仍使用本地缓存的旧镜像作为运行环境。
- 全新安装或已经在 NAS 中准备好固定版本运行镜像时，使用 `compose-fixed-runtime.yaml`，镜像为 `{runtime_image}`。

将 ZIP 解压至原项目的 `state/` 目录，确认 `state/kronos-app/nas/seed.json` 存在。首次使用时导入相应 Compose 配置，保留原模型、数据库目录、端口和代理设置。Compose 中两个服务均使用 `pull_policy: never`，启动之前应已拥有相应本地镜像。如果绿联部署页面额外提供拉取或更新镜像的选项，请选择本地镜像。

后续更新只需停止两个现有容器、覆盖 `state/kronos-app` 中的程序文件，然后启动它们。无需重新创建项目或拉取应用镜像。数据库 `state/kronos.sqlite3` 和 `pretrained` 权重目录保持原样。
""")
    with ZipFile(path) as archive:
        assert archive.testzip() is None
        for name, digest in hashes.items():
            assert hashlib.sha256(archive.read("kronos-app/" + name)).hexdigest() == digest
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--revision", default=None)
    parser.add_argument("--runtime-image", required=True)
    args = parser.parse_args()
    revision = args.revision or subprocess.check_output(
        ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()
    path = package(args.output, revision, args.runtime_image)
    print(f"{path} ({path.stat().st_size / 1024:.1f} KiB)")


if __name__ == "__main__":
    main()
