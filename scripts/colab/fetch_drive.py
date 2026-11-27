#!/usr/bin/env python3
"""在 Colab runtime 上按需拉 Drive 里的某个子目录。

两种模式：

1. 列目录（本地机器用，能过 Drive 的目录页）：

    python3 fetch_drive.py <drive_folder_url> <远端前缀> <本地目录>

2. 按 manifest 的 file id 下载（**Colab 上只能用这个**）：

    python3 fetch_drive.py --manifest ckpt_manifest.json <本地目录>

为什么要 manifest：Colab 的数据中心 IP 会被 Drive 限流，列目录直接 404
（gdown 的 FAQ 里就写着 "or have had many accesses"），但按单个 file id 下载是通的。
manifest 是 `{"文件名": "file_id"}`，在本地机器上生成。

不用 `gdown --folder <url>` 全量下载的原因：父目录 `agentic_rl` 有 710 项，
含上百 GB 的 FSDP 分片，全拉既慢又会把盘塞满。
"""

from __future__ import annotations

import json
import pathlib
import sys


def _download(dest: pathlib.Path, entries: dict[str, str]) -> int:
    import gdown

    dest.mkdir(parents=True, exist_ok=True)
    fetched = 0
    for name, file_id in entries.items():
        target = dest / name
        if target.exists() and target.stat().st_size > 0:
            print(f"skip {name} ({target.stat().st_size // 1024} KiB)")
            continue
        gdown.download(id=file_id, output=str(target), quiet=True)
        size = target.stat().st_size if target.exists() else 0
        if size == 0:
            print(f"!! {name} 下载失败", file=sys.stderr)
            return 1
        print(f"got  {name} ({size // 1024 // 1024} MiB)", flush=True)
        fetched += 1
    print(f"完成：{len(entries)} 个文件，本次新下 {fetched} 个 → {dest}")
    return 0


def main(argv: list[str]) -> int:
    if len(argv) >= 4 and argv[1] == "--manifest":
        entries = json.loads(pathlib.Path(argv[2]).read_text())
        return _download(pathlib.Path(argv[3]), entries)

    if len(argv) < 4:
        print(__doc__)
        return 2
    url, prefix, dest = argv[1], argv[2].strip("/") + "/", pathlib.Path(argv[3])

    import gdown

    files = [f for f in gdown.download_folder(url, skip_download=True, quiet=True) if f.path.startswith(prefix)]
    if not files:
        print(f"!! Drive 里找不到前缀 {prefix}", file=sys.stderr)
        return 1
    return _download(dest, {pathlib.Path(f.path).name: f.id for f in files})


def build_manifest(url: str, prefix: str, out: str) -> int:
    """在本地机器上生成 manifest（Colab 上列目录会 404，所以必须本地生成）。"""
    import gdown

    prefix = prefix.strip("/") + "/"
    files = [f for f in gdown.download_folder(url, skip_download=True, quiet=True) if f.path.startswith(prefix)]
    if not files:
        print(f"!! Drive 里找不到前缀 {prefix}", file=sys.stderr)
        return 1
    manifest = {pathlib.Path(f.path).name: f.id for f in files}
    pathlib.Path(out).write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"{len(manifest)} 个文件 → {out}")
    for name in manifest:
        print("  ", name)
    return 0


if __name__ == "__main__":
    if len(sys.argv) >= 5 and sys.argv[1] == "--build-manifest":
        raise SystemExit(build_manifest(sys.argv[2], sys.argv[3], sys.argv[4]))
    raise SystemExit(main(sys.argv))
