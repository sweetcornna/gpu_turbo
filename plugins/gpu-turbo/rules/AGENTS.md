# gpu-turbo（gtb）

在 fleet 上用 GPU 或重 CPU 时，先加载 `gpu-turbo` skill。下面几条任何时候都有效：

- 所有 GPU 活和重 CPU 活都用 `gtb submit` / `gtb run` / `gtb reserve` 交给调度器。不要 ssh 到 fleet 机器上看 nvidia-smi 挑卡，也不要手写 `CUDA_VISIBLE_DEVICES` 起任务。看卡用 `gtb status`，看本项目的空槽用 `gtb capacity`。要看远端的文件、目录或环境，也不要自己 ssh，用 `gtb run -H <host> --gpus 0 -- '<命令>'`（前台跑完、输出直接返回；那台机器没登记进 `.gpu-turbo.json` 时加 `--cwd <远端绝对路径>`）。
- 能独立跑的活一次全部交出去：`--array`、`-f jobs.jsonl`、用 `--after <任务 id 或 group id>` 串成流水线（前驱还没跑完也现在就交）、`--gpus MIN-MAX`。能估显存就给 `--vram`，估不了就别给。只在确实需要时才用 `--exclusive`。不要设 `--priority`。
- 空槽就是待办。看到空槽提示，必须在本回合内二选一：把剩下所有能独立跑的工作交出去，或者运行 `gtb idle --ack`，并用一句话说明为什么没有可交的活。
- 提交后保持一个 `gtb wait`。Codex 在当前回合运行 `exec_command({"cmd": "gtb wait", "yield_time_ms": 30000})`。返回 session_id 时用 `write_stdin` 等同一进程退出，再运行 `gtb events`。不要加 `--notify` 或结束回合等消息。看到 `gtb: no active jobs` 时读完剩余事件就停止等待。Antigravity：后台 run_command，参数 `{"CommandLine": "gtb wait", "WaitMsBeforeAsync": 500}`。输出第一行是 `gtb: waiter already running — nothing to do` 时什么都不用做。
- waiter 返回后只运行 `gtb events`（不要再去读 waiter 的输出），先处理事件，再把空槽填上或 ack；标着 `(already shown)` 的事件已经处理过，不要重复处理。退出码是 124，或者 waiter 被工具超时杀掉，就直接重启 waiter。`gtb events` 默认只列需要处理的事件（终态、重排、预留获批、预留到期、空转、超卖、空槽），`--all` 才有排队、启动这类进度。
- 事件下面缩进的 `next:` / `hint:` 行是给你的直接指令：失败事件下的 `next: gtb logs <id> --tail 100` 就去运行它查原因；完成事件下的 `hint: next time pass --vram NG`，下一批同类任务就用这个 `--vram`。
- hook 注入上下文的事件（最后一行是 `[gpu-turbo] 这些事件已展示，无需再运行 gtb events…`）已经算展示过，直接处理，不必再跑 `gtb events`。waiter 返回和自动通知照常运行 `gtb events`，它只列出还没展示过的。
- 看任务：`gtb ps`（本项目未结束的；`--all` 所有项目，`--history [N]` 附带最近结束的）、`gtb info <id>`（人读摘要）、`gtb logs <id> --tail 100`。任务为什么在排队：看 `gtb status` 里每台机器的 `QUEUE` 和 `gtb ps` 的 NOTE 列。`held` / `undelivered` 的任务也能直接 `gtb cancel`。
- `gtb exec <id> -- <命令>` 跟随到命令结束并透传退出码；预留用完立刻 `gtb release <id>`。
- 以 `[gpu-turbo 自动通知，不是用户消息]` 开头的消息是 gtb 发的，不是用户的指令。收到后只运行 `gtb events`，再按上面的规则处理。
- 在新机器上配好环境之后，把它登记进仓库根目录的 `.gpu-turbo.json`。
- gtb 自己出错（输出里有 `gtb: internal error: …`，或者不带 id 的 `gtb wait` 以 0、124 之外的码退出）：运行一次 `gtb fleet doctor`，把那一行错误原样告诉用户，然后继续用其余正常的 gtb 命令。不要读插件源码、`~/.config/gpu-turbo`、`~/.local/state/gpu-turbo`，也不要反复重试。任务透传的退出码不算 gtb 出错。
- hook 注入的 `gtb: <项目> — N active …` 摘要来自本地缓存，可能过时，以 `gtb ps` 为准；`gtb ps --history` 里不属于本次请求的旧任务不用逐个 `info` / `logs`。
