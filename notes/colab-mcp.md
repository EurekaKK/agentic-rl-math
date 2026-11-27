# Colab MCP（pi 里直接调用 Colab runtime）

装机记录，2026-11-26。以后重装机器或换账号时照这个做。

## 配置

`~/.pi/agent/mcp.json`（600 权限）里登记了 `colab`：

- 端点：`https://colaboratory.googleapis.com/mcp`（streamable HTTP，Google 官方的 Colab API MCP）
- 工具：`create_runtime` / `create_session` / `execute_code` / `get_runtime` / `list_runtimes` /
  `list_runtime_specs` / `list_sessions` / `delete_session` / `delete_runtime` / `get_subscription`
- exposure：`hidden` + `toolExposure`。`execute_code`、`list_runtimes`、`get_runtime` 是 `direct`
  （常用，模型直接看到）；其余走 `codemode`
- `timeout: 660`：`execute_code` 服务端 600s 才超时

## 认证（唯一麻烦的地方）

Colab MCP 的 protected-resource 元数据在
`https://colaboratory.googleapis.com/.well-known/oauth-protected-resource/mcp`，
授权服务器是 `https://accounts.google.com/`，scope 是
`https://www.googleapis.com/auth/colaboratory`。

**Google 的 MCP 服务不支持 DCR 和 CIMD**（官方 Limitations），所以 pi 的自动登录一定失败，
必须自己注册 OAuth client：

1. GCP 项目 `llm1-515816`，启用 Colab API（`colab.googleapis.com`）
2. OAuth 同意屏幕：External + 自己的账号加进 Test users（Testing 状态够用）
3. 创建凭据 → **Desktop app** → client id / secret 填进 `mcp.json` 的 `oauth`
   - Desktop 类型不用登记 redirect URI，Google 对 loopback 任意端口放行；
     pi 用 `http://127.0.0.1:8790/callback`（`callbackPort: 8790`）
4. 登录：见下面「坑」

登录成功后凭据存在 `~/.pi/agent/mcp-auth.json`，key 是 `mcp__colab|https://colaboratory.googleapis.com/mcp`，
里面有 `refresh_token`（已验证 `client_secret_basic` 刷新可用），所以不用每小时重新登录。

### 坑：`pi mcp login colab` 说 "Already signed in"

Colab MCP 的 `initialize` / `tools/list` **不鉴权**，只有 `tools/call` 返 401。
`pi mcp login` 先连一次，连上就认为已登录，直接退出，永远不会走 OAuth。
Workaround：在 TUI 里 `/mcp` → 选 colab → Sign in（交互路径不先检查连接）；
或者用 pi 自己的 `signInMcpServer`（`dist/extensions/mcp/oauth.js`）写脚本跑一遍。

## 账号能力（2026-11-26，Pro+）

`list_runtime_specs` 返回全部 eligible：

- GPU：A100（STANDARD/HIGHMEM）、H100、L4、G4、T4
- CPU：STANDARD/HIGHMEM；TPU：V5E1、V6E1

注意：Colab runtime 是单卡、临时、闲置会被回收、`/content` 不保证持久，且受 fair-use 限制；
长训练/多卡 FSDP 还是得用租的 2×4090。适合冒烟测试、评测、单卡小实验。

## 实测（2026-11-26，T4 / SHAPE_STANDARD）

`create_runtime` 4 秒就绪（Pro+ 没排队），`execute_code` 首次调用约 20 秒（含 import torch）。

- Tesla T4，15.3 GB 显存；2 vCPU / 12.7 GiB RAM / `/content` 剩余 236 GB
- Python 3.13.16，torch 2.14.1+cu130，transformers 5.22.1，numpy 2.4.6，datasets 4.8.5，peft 0.21.1
- **没有 vllm、trl**（要自己 pip install，T4 装 vllm 意义也不大）
- fp16 2048³ matmul 连乘约 24 TFLOP/s（参考：租的 4090 大约 3 倍以上）

用法：`create_runtime` 拿 `runtimes/<id>` → `execute_code` 传 `runtime` 或 `session`（同 session 共享变量）→
完事 `delete_runtime`，`list_runtimes` 返回 `{}` 才算干净。

### STANDARD vs HIGHMEM（同为 T4）

| | STANDARD | HIGHMEM |
|---|---|---|
| 系统内存 | 12.7 GiB | **51.0 GiB** |
| vCPU | 2 | **8** |
| 显存 / 磁盘 | 15.3 GB / 236 GB | 同 |

`SHAPE_HIGHMEM` 对 T4 和 A100 eligible，**L4、H100 只有 STANDARD**——所以用 H100 训练时要盯内存。

### 两个 API 坑

1. **`create_runtime` 失败后复用同一个 `requestId` 会立即返回同一个失败结果**（idempotency 缓存）。
   重试要换新的 UUID；官方说的“重复相同调用”只适用于 `DEADLINE_EXCEEDED`（那时 runtime 还在创建）。
2. 创建过程中长轮询可能直接 `fetch failed`（网络抖动），这时先 `list_runtimes` 确认是不是其实没建，
   再决定要不要重试。
3. 短时间内反复 create/delete 会撞 `FAILED_PRECONDITION: Precondition check failed.`（配额/冷却），
   等几分钟就好。
