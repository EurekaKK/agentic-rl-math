# Day 18：Python 沙箱（子进程 + 资源限制 + 输出截断）

## 今天做了什么

把「模型生成的 Python 代码」关进一个子进程里跑，限制时间、内存、输出和文件大小。

| 文件 | 作用 |
|---|---|
| `src/agentic_rl/sandbox/python_exec.py` | `run_python(code, timeout_s=..., memory_mb=..., max_output_chars=...)`：临时目录写 `main.py` → 起子进程 → 超时 `killpg` → 读回并截断输出 |
| `src/agentic_rl/sandbox/_launcher.py` | 子进程启动器：先 `setrlimit`，再 `runpy.run_path` 执行代码 |
| `src/agentic_rl/config.py` | 新增 `SANDBOX_TIMEOUT_S=5.0`、`SANDBOX_MEMORY_MB=1024`、`MAX_TOOL_OUTPUT_CHARS=1200`，签名默认值引用它们 |
| `tests/test_sandbox.py` | 12 个测试：退出码、超时杀进程组（含孙进程）、断电清理、截断头尾、traceback 尾部、临时目录、环境变量清洗、Linux-only 内存上限 |
| `scripts/sandbox_demo.py` | 5 个片段肉眼确认行为 |

```text
68 passed, 1 skipped     # 唯一 skip：test_memory_limit，macOS 不支持 RLIMIT_AS
```

### 调用链

```text
run_python(code)
  -> 临时目录 sandbox-xxxx/ 里写 main.py
  -> python -I -u -B -X utf8 _launcher.py main.py <memory_mb> <cpu_s> <file_bytes>
       -I 隔离模式：不读 PYTHON* 环境变量、不把 cwd 加进 sys.path
       -u 不缓冲：被 SIGKILL 时已写出的内容不会丢
  -> _launcher：setrlimit(CPU/AS/DATA/FSIZE/CORE) -> runpy.run_path(main.py)
  -> 父进程 proc.wait(timeout)：超时 -> os.killpg(pgid, SIGKILL)
  -> 读回 stdout.txt / stderr.txt，保留头尾截断到 max_output_chars
```

## 四层限制，各自拦什么

| 威胁 | 具体例子 | 这一层怎么拦 | 本地能验证吗 |
|---|---|---|---|
| 卡住 | `while True: pass` | 墙钟 5s → 杀进程组；`RLIMIT_CPU` 兜底 | 能 |
| 进程泄漏 | `subprocess.Popen([...sleep(30)])` | `start_new_session` + `killpg`，正常退出后也清一次 | 能（两条测试） |
| 内存/磁盘 | `bytearray(2*1024**3)`、无限 `print` | `RLIMIT_AS`（仅 Linux）、输出落盘 + `RLIMIT_FSIZE` | 磁盘能，内存不能 |
| 信息泄漏 | 读 `~/.netrc`、`os.environ['HF_TOKEN']` | HOME/TMPDIR 指向临时目录、env 只传白名单、`-I` | 能 |
| 上下文爆炸 | `print('x' * 100000)` | `max_output_chars` 截断 | 能 |

## 今天想清楚的几个问题

### 1. 为什么不能 `exec()` 直接跑模型代码

`exec()` 跑在训练进程里，模型代码和训练代码共享同一个解释器、同一个文件系统、同一个环境变量：

- `while True` 卡死 rollout，父进程连超时的机会都没有；
- `os._exit(0)` / `sys.exit()` 直接带走训练进程，连 tmux 里的日志都断在半截；
- 代码能读 `HF_TOKEN`、写任意路径、起 100 个子进程。

沙箱的每一层都是在把「一个进程能做的事」收窄：时间（墙钟 + CPU）、内存（AS）、磁盘（FSIZE）、
进程（进程组）、文件（临时目录）、环境（env 白名单）。**没有一层能单独用**，但叠起来就够
「跑数学题代码」这个场景了。

### 2. 为什么必须杀进程组

只 `proc.kill()` 的话，模型代码里 `subprocess.Popen` 出来的孙进程会变成孤儿继续跑。
多轮 rollout 每步上千次调用，一次泄漏几个进程，几小时就是几百个空转的 Python——既占 CPU
（和 vLLM 抢核），又让 `nvidia-smi` 看起来正常但其实在漏。

`start_new_session=True` 让子进程成为新进程组组长（`pgid == pid`），`killpg` 一次清完。
两条测试钉住这个行为：超时后孙进程要消失，正常退出后后台进程也要消失。

### 3. 为什么输出走文件，不用 `capture_output=True`

`subprocess.run(..., capture_output=True)` 用管道，管道缓冲默认 64KB：

- 父进程在 `wait()`、子进程在写管道，写满 64KB 后子进程阻塞，父进程等它退出 → 死锁；
  （`communicate()` 会开线程排空管道，但我们自己在做 `wait(timeout)`，不适用。）
- 就算读得过来，`print('x' * 10**9)` 的内容全进父进程内存，训练进程被一个工具调用干爆。

写文件后：内容由内核写盘，`RLIMIT_FSIZE`（1MB）超了给 `EFBIG`，父进程只读回需要的几百字符。
代价是每次调用多两次文件 IO，几十微秒，可忽略。

### 4. 为什么 `setrlimit` 放子进程里，不用 `preexec_fn`

`preexec_fn` 在 `fork()` 之后、`exec()` 之前执行 Python 代码，这个窗口里内存分配和锁都可能
死锁——多线程进程里 fork 本来就是雷（verl 的 rollout 跑在 asyncio 里，vLLM 有自己的线程池）。

改成「先正常 exec 起 Python，启动器自己 `setrlimit`，再 `runpy.run_path`」。代价是限制生效前
解释器已经启动（约 15MB RSS、30ms），对数学题代码无所谓；好处是子进程里没有任何 fork 窗口。

### 5. 截断为什么保留头尾，而不是只留开头

实测三种情况：

| 场景 | 长度 | 只留开头会怎样 |
|---|---|---|
| `1/0` | 601 字符 | 没到上限，无影响 |
| 60 层递归 `RecursionError` | 1180 字符 | Python 3.12 会把重复帧折叠成 `[Previous line repeated 57 more times]`，碰不到 1200 上限 |
| `sympy.solve('x +')` | **2801 字符** | 1200 处正好切在 `During handling of the above exception...`，模型看到 `SyntaxError`，真正的 `SympifyError: could not parse 'x +'` 被切掉 |

第三种是真实会发生的：模型写的表达式语法错误、sympy 报错，模型看到半个报错就只能瞎改。
而且「程序算出的答案」也总在输出末尾（先 print 中间结果，最后 print 答案），只留开头等于
把结果扔了。

所以 `_truncate` 保留开头 1/3、结尾 2/3，中间换成 `...[truncated N chars]...`。
标记本身也算在 `max_output_chars` 里，保证总长度不超预算。测试：
`test_truncation_keeps_both_ends`（`'A' + 'x'*5000 + 'Z'` 要能同时看到 A 和 Z）、
`test_long_traceback_keeps_the_tail`。

### 6. macOS 上内存限制真的设不了

一开始以为「macOS 上 `RLIMIT_AS` 行为不同」，实测是根本设不上：

```text
RLIMIT_NOFILE: 设置成功    RLIMIT_NPROC: 设置成功    RLIMIT_FSIZE: 设置成功
RLIMIT_CPU:    设置成功    RLIMIT_CORE:  设置成功    RLIMIT_STACK: 设置成功
RLIMIT_AS:     失败 ValueError: current limit exceeds maximum limit
RLIMIT_DATA:   失败 ValueError: current limit exceeds maximum limit
```

同一个进程里其他 rlimit 都能改，只有 AS/DATA 报 EINVAL，所以是 Darwin 不支持这两个资源，
不是环境限制（shell 的 `ulimit -v` 也一样报 Invalid argument）。结论：**内存上限只在 Linux 生效**，
本地这条测试 skip，Day 20 上云第一件事就是跑它 + 一段 sympy 冒烟，确认 `memory_mb=1024`
不会把合法的 sympy 代码误杀。

## 三个预算怎么定的

都收进 `config.py`，评测（Day 19/20）和 rollout（Day 29）共用——和 `TEMPERATURE` 同一个理由：
两边不一致，工具失败分布就不同，四组对比不可比。

| 参数 | 值 | 定它的依据 | 太小的后果 | 太大的后果 |
|---|---|---|---|---|
| `SANDBOX_TIMEOUT_S` | 5.0 | 空调用 20–40ms、`import sympy` + 化简 288ms，合法计算在百毫秒级 | 合法 sympy 被误杀，模型学会少调工具 | 死循环烧计费时长：每 step ~1000 次调用，5% 超时 × 5s ≈ 250s/step |
| `SANDBOX_MEMORY_MB` | 1024 | 空解释器 RSS 15MB、numpy 28MB、sympy 57MB；`RLIMIT_AS` 算虚拟地址空间，比 RSS 大 | `import sympy` 就崩，环境问题伪装成模型错误 | 拦不住一次分配几十 GB，OOM killer 可能端掉训练进程 |
| `MAX_TOOL_OUTPUT_CHARS` | 1200 | ≈300 token/轮；4 轮 ≈1200 token，给回答留出空间（每轮上限 1024） | 报错和结果被切，模型重复算 | 4000 字符 × 4 轮 ≈4000 token，超出 `max_model_len=2048` |

两条还没验证的：超时率（Day 24 冒烟后看 `duration_s` 分布）、Linux 上的真实内存占用（Day 20）。
**不要凭感觉调这三个数**，用日志里的 `timed_out`、`duration_s`、输出长度分布回填。

顺带记一笔：`max_output_chars=1200` 要求 rollout 的 `max_model_len` 至少 4096
（4 轮 × (回答 ≤1024 + 工具输出 ≈300) + 题面）。Day 29 接 verl 时要把这条写进配置。

## 还没做的

| 缺口 | 风险 | 什么时候处理 |
|---|---|---|
| 网络隔离 | 模型代码能 `socket` 出去，把数据带出去（内网环境风险低） | 容器级隔离时一起做，Day 29 之后按需 |
| 文件系统只读 | 代码能读系统文件；现在只保证了 HOME/TMPDIR 在临时目录 | 同上 |
| fork bomb | 没有 `RLIMIT_NPROC`：macOS 上它是整用户计数，设了会波及父进程；Linux 上可以加 | 如果 Day 31 冒烟看到进程数异常 |
| 内存限制本地不可验证 | 只能在 Linux 上确认 | Day 20 上云第一件事 |
| 每次调用 ~30ms 启动开销 | 4 轮 × 每 step 1000 次 ≈ 40s 纯工具时间（串行） | 可接受，不优化；除非 Day 24 发现 step time 被工具拖住 |

## 明天（Day 19）

ReAct 多轮循环：模型写代码 → `run_python` → 结果拼回对话 → 下一轮。要用 `run_python`
的返回值拼结果，所以今天定的三件事直接影响它：

1. **错误反馈格式**：`exit_code` + `stdout` + `stderr` 怎么拼成一段给模型看的 observation？
   建议带 `timed_out` 标记（超时和报错是两种失败，模型要能区分）。
2. **最大轮数**（先定 4）和停止条件（模型不再输出代码块，或给出 `\boxed{}`）。
3. **上下文预算**：4 轮 × 300 token 工具输出 + 4 轮回答，Day 19 本地跑 0.5B 时先按 4096 看。

本地用 `Qwen2.5-0.5B-Instruct` 在 MPS 上调通循环逻辑，不用等云 GPU。
