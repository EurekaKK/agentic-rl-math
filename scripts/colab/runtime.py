#!/usr/bin/env python3
"""Colab runtime 的运维小工具（Day 42）：建卡、传文件、拉结果。

为什么不用 MCP 的 `create_runtime` / `execute_code`：

- `create_runtime` 失败时只回一句 `Precondition check failed.`。真实原因（`NO_RUNTIMES`
  这类）藏在 Operation 里，而 Operation 在 **v1**、`v1beta` 下查是 HTML 404。
- `execute_code` 单次约 170s 就会被网络掐断，大文件也不该走 tool call 塞进上下文。

凭据从 `~/.pi/agent/mcp.json` 里 `colab` 的 oauth 段读，仓库里不留任何密钥。

    python3 scripts/colab/runtime.py list
    python3 scripts/colab/runtime.py create A100/STANDARD
    python3 scripts/colab/runtime.py delete <runtime>
    python3 scripts/colab/runtime.py upload <runtime> <本地文件> <远端路径>
    python3 scripts/colab/runtime.py download <runtime> <远端路径> <本地文件>
    python3 scripts/colab/runtime.py run <runtime> '<shell 命令>'   # 一次性前台执行
"""

from __future__ import annotations

import base64
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path

API = "https://colaboratory.googleapis.com"
MCP_CONFIG = Path.home() / ".pi" / "agent" / "mcp.json"
AUTH_FILE = Path.home() / ".pi" / "agent" / "mcp-auth.json"
SERVER_NAME = "colab"
SERVER_URL = "https://colaboratory.googleapis.com/mcp"
# 同一个 session 的执行是串行的，多个 agent/定时任务一起打还会互相打断（表现为「只回一个
# session 名、stdout 全空」）。默认沿用 pi，需要隔离时用 COLAB_SESSION 指定自己的。
SESSION_NAME = os.environ.get("COLAB_SESSION", "pi")
# mcp-auth.json 的键是 `mcp__<server>|<url>`（pi 的 mcpNamespace 命名），不是服务器名本身。
STORE_KEY = f"mcp__{SERVER_NAME}|{SERVER_URL}"

# 实测：eligible=true 不等于「现在有机器」。2026-11-26 只有 A100/STANDARD 与 T4 两种能落地。
DEFAULT_SPEC = {"variant": "VARIANT_GPU", "accelerator": "A100", "shape": "SHAPE_STANDARD"}


def parse_spec(value: str) -> dict:
    """``A100/STANDARD`` → runtimeSpec；``CPU/STANDARD`` 也能用（accelerator 变 NONE）。"""
    accel, _, shape = value.partition("/")
    accel = accel.strip().upper() or DEFAULT_SPEC["accelerator"]
    shape = (shape.strip().upper() or "STANDARD")
    if not shape.startswith("SHAPE_"):
        shape = "SHAPE_" + shape
    if accel in {"CPU", "NONE"}:
        return {"variant": "VARIANT_CPU", "accelerator": "NONE", "shape": shape}
    return {"variant": "VARIANT_GPU", "accelerator": accel, "shape": shape}


def describe_operation(op: dict) -> str:
    """把 Operation 压成一行可读结论。失败原因在 details[].reason 里。"""
    if not op.get("done"):
        return "运行中"
    error = op.get("error")
    if not error:
        runtime = (op.get("response") or {}).get("name", "?")
        return f"成功 {runtime}"
    reason = "?"
    for detail in error.get("details") or []:
        if isinstance(detail, dict) and detail.get("reason"):
            reason = detail["reason"]
            break
    message = (error.get("message") or "")[:160]
    hint = {
        "NO_RUNTIMES": "该加速器分配池当前没机器 → 过几分钟重试，或换规格",
        "RUNTIME_LIMIT": "活跃 runtime 太多 → 先删掉不用的",
        "QUOTA_EXCEEDED": "计算单元用光 → 等下个月刷新或换账号",
    }.get(reason, "")
    return f"失败 reason={reason} {message}" + (f"  ({hint})" if hint else "")


def _oauth_client() -> tuple[str, str]:
    config = json.loads(MCP_CONFIG.read_text())
    entry = config["mcpServers"][SERVER_NAME]
    oauth = entry["oauth"]
    client_id = oauth["clientId"]
    client_secret = oauth.get("clientSecret", "")
    if not client_secret:
        raise SystemExit(f"{MCP_CONFIG} 里 {SERVER_NAME} 没有 clientSecret")
    return client_id, client_secret


def access_token() -> str:
    states = json.loads(AUTH_FILE.read_text())
    state = states.get(STORE_KEY)
    if not state:
        raise SystemExit(f"{AUTH_FILE} 里没有 {SERVER_NAME} 的登录状态，先跑 `pi mcp login colab`")
    refresh = state.get("tokens", {}).get("refresh_token")
    if not refresh:
        raise SystemExit("没有 refresh_token，需要重新登录")
    client_id, client_secret = _oauth_client()
    basic = base64.b64encode(f"{client_id}:{client_secret}".encode()).decode()
    request = urllib.request.Request(
        "https://oauth2.googleapis.com/token",
        data=urllib.parse.urlencode({"grant_type": "refresh_token", "refresh_token": refresh}).encode(),
        headers={
            "Authorization": f"Basic {basic}",
            "Content-Type": "application/x-www-form-urlencoded",
        },
    )
    return json.load(urllib.request.urlopen(request))["access_token"]


def _request(method: str, path: str, token: str, body: dict | None = None, version: str = "v1beta"):
    request = urllib.request.Request(
        f"{API}/{version}/{path}",
        data=json.dumps(body).encode() if body is not None else None,
        headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
        method=method,
    )
    try:
        return json.load(urllib.request.urlopen(request))
    except urllib.error.HTTPError as exc:  # 保留 body，否则只能看到 404
        return {"_http": exc.code, "_body": exc.read().decode()[:400]}


def list_runtimes(token: str) -> list[dict]:
    return _request("GET", "runtimes", token).get("runtimes", [])


def create_runtime(spec: dict, token: str, *, timeout: float = 180, poll: float = 4) -> str:
    runtime_id = "rt-" + uuid.uuid4().hex[:10]
    query = urllib.parse.urlencode({"runtimeId": runtime_id, "requestId": str(uuid.uuid4())})
    started = time.time()
    operation = _request("POST", f"runtimes?{query}", token, {"runtimeSpec": spec})
    if "name" not in operation:
        return f"提交就失败：{json.dumps(operation, ensure_ascii=False)[:200]}"
    while time.time() - started < timeout:
        time.sleep(poll)
        status = _request("GET", operation["name"], token, version="v1")
        if status.get("done"):
            return describe_operation(status)
    return f"超过 {timeout:.0f}s 还没落地（operation {operation['name']}）"


def _proxy(runtime: str, token: str) -> tuple[str, str]:
    info = _request("GET", runtime, token)["connectionInfo"]
    return info["url"].rstrip("/"), info["token"]


UPLOAD_CHUNK_BYTES = 8 * 1024 * 1024  # 文档要求单次请求 <50 MB 的文件数据；base64 会膨胀 4/3


def upload(runtime: str, local: str, remote: str, token: str) -> None:
    """上传文件。超过一个分块就按 chunk=1,2,... 分段，最后一段用 chunk=-1。

    不分块会直接死在 3 GB 以上的权重上（单次 PUT 有 50 MB 限制）。
    """
    url, proxy_token = _proxy(runtime, token)
    data = Path(local).read_bytes()
    total = len(data)
    if total <= UPLOAD_CHUNK_BYTES:
        chunks = [(data, None)]
    else:
        chunks = []
        for index, start in enumerate(range(0, total, UPLOAD_CHUNK_BYTES), start=1):
            piece = data[start : start + UPLOAD_CHUNK_BYTES]
            last = start + UPLOAD_CHUNK_BYTES >= total
            chunks.append((piece, -1 if last else index))

    for index, (piece, chunk) in enumerate(chunks, start=1):
        body: dict = {"type": "file", "format": "base64", "content": base64.b64encode(piece).decode()}
        if chunk is not None:
            body["chunk"] = chunk
        request = urllib.request.Request(
            f"{url}/api/contents/{remote}",
            data=json.dumps(body).encode(),
            headers={"X-Colab-Runtime-Proxy-Token": proxy_token, "Content-Type": "application/json"},
            method="PUT",
        )
        # 3.2 GB 的权重走 30 MB 一块时实测在 377 MB 处 BrokenPipe（2026-11-30），
        # 小块 + 每块重试能明显降低失败率；仍然失败就报错退出，不要留下截断文件。
        last_error: Exception | None = None
        for attempt in range(1, 4):
            try:
                with urllib.request.urlopen(request, timeout=300) as response:
                    status = response.status
                break
            except Exception as exc:  # noqa: BLE001 - 网络抖动都重试
                last_error = exc
                if attempt == 3:
                    raise SystemExit(f"上传 {remote} 第 {index}/{len(chunks)} 块失败：{exc}")
                print(f"  ! chunk {index}/{len(chunks)} 重试（{type(exc).__name__}）")
        else:  # pragma: no cover
            raise SystemExit(f"上传 {remote} 失败：{last_error}")
        if len(chunks) > 1:
            print(f"  chunk {index}/{len(chunks)} ({len(piece) // 1024 // 1024} MiB) → {status}", flush=True)
    print(f"upload {remote} ({total // 1024 // 1024} MiB, {len(chunks)} 块)")


def download(runtime: str, remote: str, local: str, token: str) -> None:
    url, proxy_token = _proxy(runtime, token)
    request = urllib.request.Request(
        f"{url}/files/{remote}", headers={"X-Colab-Runtime-Proxy-Token": proxy_token}
    )
    Path(local).parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(request) as response:
        Path(local).write_bytes(response.read())
    print(f"download → {local} ({Path(local).stat().st_size} bytes)")


def run(runtime: str, command: str, token: str) -> None:
    """在 runtime 上跑一段 shell，打印 stdout/stderr。

    **复用固定的 session**：传 `runtime` 时 MCP 会为每次调用新建一个 session 并且一直开着
    （官方文档："The result's session names it; reuse it as the session target, or close it"）。
    这样几十次调用就攒出几十个内核，内存吃紧后创建 session 直接失败——
    表现为「每个命令都 RemoteDisconnected」，2026-11-28 连磷两次在启动训练那一刻炸。
    """
    body = json.dumps(
        {
            "method": "tools/call",
            "jsonrpc": "2.0",
            "id": 1,
            "params": {
                "name": "execute_code",
                "arguments": {
                    "session": f"{runtime}/sessions/{SESSION_NAME}",
                    "code": f"import subprocess\n_r = subprocess.run(['bash','-lc',{command!r}],\n"
                    "                      capture_output=True, text=True,\n"
                    "                      errors='replace', timeout=300)\n"
                    "print(_r.stdout)\n"
                    "print(_r.stderr, file=__import__('sys').stderr)\n",
                },
            },
        }
    ).encode()
    # MCP 的 execute_code 会偶发 `RemoteDisconnected`（实测装环境的高负载期间尤其容易），
    # 而这条路径在轮询里被高频调用，所以必须自带重试，否则长流程会被一次抖动打断。
    last: Exception | None = None
    attempts = 6
    for attempt in range(1, attempts + 1):
        request = urllib.request.Request(
            SERVER_URL,
            data=body,
            headers={
                "Authorization": f"Bearer {token}",
                "Content-Type": "application/json",
                "Accept": "application/json, text/event-stream",
            },
        )
        try:
            payload = _mcp_json(urllib.request.urlopen(request, timeout=180).read().decode())
            result = payload.get("result", {}).get("structuredContent") or payload
            # stdout 和 stderr 都要打：远端 python 报错时只有 stderr 有内容，
            # 只打 stdout 会让失败看起来像「什么都没干」（2026-11-27 踩过）。
            out = result.get("stdout") or ""
            if out.lstrip().startswith('{"session"'):
                # 内核忙/被打断时只回一个 session 名（2026-11-29：调用方把这段
                # JSON 当成 ckpt 号，险些把权重合并到 global_step_{"session"...}）。
                raise RuntimeError(f"只回了 session 名（内核忙）：{out.strip()[:120]}")
            print(out)
            if result.get("stderr"):
                print(result["stderr"], file=sys.stderr)
            if result.get("executionError"):
                print(json.dumps(result["executionError"], ensure_ascii=False)[-600:], file=sys.stderr)
            if not result.get("stdout") and not result.get("stderr"):
                # 只回来一个 session 名 = 这段代码压根没跑（内核里的执行被打断/取消），
                # 不能当成功返回，否则调用方会把「什么都没发生」当成正常结果。
                raise RuntimeError(f"空结果（执行被打断？）：{json.dumps(result, ensure_ascii=False)[:200]}")
            return
        except Exception as exc:  # noqa: BLE001 - 网络/连接抖动都该重试
            last = exc
            if attempt < attempts:
                # 429 是 Colab 侧的执行配额（多个 agent / 高频轮询一起打就会撞上），
                # 退避要比网络抖动长得多：3s 级别的重试只会在十几秒内连撞 4 次然后放弃。
                throttled = isinstance(exc, urllib.error.HTTPError) and exc.code == 429
                time.sleep(min(120, (30 if throttled else 3) * attempt))
    raise SystemExit(f"execute_code 连续 {attempts} 次失败：{last}")


def _mcp_json(raw: str) -> dict:
    """MCP 有时回普通 JSON，有时回 SSE（`data: {...}` 多行）。两种都要能解。"""
    raw = raw.strip()
    if raw.startswith("{"):
        return json.loads(raw)
    for line in reversed(raw.splitlines()):
        if line.startswith("data:"):
            return json.loads(line[5:].strip())
    raise SystemExit(f"看不懂的 MCP 响应：{raw[:200]}")


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        print(__doc__)
        return 2
    command = argv[1]
    token = access_token()
    if command == "list":
        for runtime in list_runtimes(token):
            spec = runtime["runtimeSpec"]
            print(
                f"{runtime['name']:32s} {spec['accelerator']}/{spec['shape']}"
                f"  exp {runtime['connectionInfo'].get('expireTime', '')}"
            )
        return 0
    if command == "create":
        print(create_runtime(parse_spec(argv[2] if len(argv) > 2 else "A100/STANDARD"), token))
        return 0
    if command == "delete":
        print(_request("DELETE", argv[2], token))
        return 0
    if command == "upload":
        upload(argv[2], argv[3], argv[4], token)
        return 0
    if command == "download":
        download(argv[2], argv[3], argv[4], token)
        return 0
    if command == "run":
        run(argv[2], argv[3], token)
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
