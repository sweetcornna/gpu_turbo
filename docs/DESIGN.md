# gpu-turbo 设计稿 v0.3.7

> 状态：已合并两轮对抗评审（Astra + Opus）。§4–§7 已冻结。标识符、命令、JSON 字段一律英文；其余中文。
> 本文是实现契约：CLI、退出码、事件、环境变量、RPC、目录归属以这里为准。

## 0. 一句话

宿主机权威（host-authoritative）的轻量 GPU/CPU 调度器，外加 Claude Code / Codex / Antigravity 的薄包装。agent 只声明“要什么资源、跑什么命令”，调度器负责选机选卡、共卡、挤卡、排队、启动、记账、回收、通知，并且**主动**把空闲算力推给 agent。

## 1. 目标与非目标

| # | 现象 | 根因 | 对策 |
|---|---|---|---|
| P1 | 两个 agent 同时看到“空卡”同时起任务，OOM | 看 nvidia-smi 到显存真正被占之间有窗口，没有预留 | 每机一个授予者，授予即记账，事务化 |
| P2 | 强调“最大化用算力”后 agent 仍闲置大量算力 | 串行习惯、只盯一台机器、整卡独占、等任务时空转、卡空了忘记接着用、没人告诉它有空卡 | §2 |
| P3 | 卡被占着不干活 | 服务忘关、任务挂死、预留不用 | 认领 TTL、idle-timeout、空转事件 |
| P4 | 不知道谁在用哪张卡、用了多少 | 没有账本 | 每卡租户表 + 租约账本（记卡） |
| P5 | 共享机器上有别人的进程 | 不受控 | 只观测、绝不触碰；按驱动实报的可用显存加余量挤卡 |

非目标（v1 不做）：抢占或驱逐正在跑的任务；显存硬隔离（例外：开启 MPS 的主机上，声明了 `--vram` 的单卡任务由 MPS 按预留封顶，见 §8.5）；代码快照；多 unix 账号之间的协调（每台机器只有一个账号用 gpu-turbo，其他账号一律视为外部）；Web UI；把 Mac 当计算节点；接管（adopt）非 gtb 起的进程。

## 2. 利用率驱动（P2，一等目标）

原则：**并行度、选机、选卡的决定权不在 agent 手里**。agent 只负责把所有能独立跑的活一次交出来，其余由调度器决定并主动催促。

1. **批量与依赖**：`gtb submit` 支持 `--array`、`-f jobs.jsonl`、`--after <job>`。整条流水线（训练 → 评测）和整个 sweep 一次入队，后继任务在前驱成功后自动解锁，不需要 agent 回来接力。
2. **并行度由调度器定**：`--gpus 1-4` 表示“给多少用多少”，授予时取当下能给的最大值，实际卡数经环境变量下发。
3. **跨机自动落位 + 搬迁**：项目档案（§9.2）让任务成为 floating。提交时 controller 在各机快照上用同一份 kernel 模拟分发；之后别的机器先空出来就搬过去（§8.4）。
4. **默认共卡；不知道多大就先占后让**：声明了 `--vram` 按声明记账；没声明的先用画像，没有画像就拿走一张卡当时的全部可用显存，稳定后把预留缩到实测峰值附近（§6.4）。
5. **授予即启动**：batch 任务自带命令，卡空出来直接起。只有 reserve 需要 agent 认领，认领有 TTL。
6. **主动推送**（§10.2）：每条 gtb 输出的末尾带一行“你的项目现在还能用的空槽”；会话级 `gtb wait` 在会话文件中登记进程号、启动时间和心跳。心跳超过 90 秒视为失效。已有等待进程时返回 `gtb: waiter already running — nothing to do`，退出码为 0。收到 SIGTERM 或正常退出时清除登记。默认超时为 25 分钟，超时退出码为 124。已提交的作业全部处理完，且没有待投递或延后展示的结果时，等待进程可以直接返回 `gtb: no active jobs`。

等待进程只保存待处理事件，进度事件推进游标，完整历史可用 `gtb events --all` 查询。未读事件和游标一起提交。前台读过的终态、本会话主动取消或释放的终态、hook 已展示的批次不再提醒。`gtb events` 输出成功后清空已展示的批次。没有未读事件时重印最近一批并标记 `(already shown)`。空槽按签名去重，冷却 30 分钟，本会话确认后暂停提示至下次提交。

Codex 默认在当前回合等待。保留旧参数 `--notify codex` 和它的无默认超时行为。桌面端直接向终端返回事件。交互式终端显式请求唤醒时，每个会话保留一个未读提醒，下一次成功执行 `gtb events` 后允许再次唤醒。
7. **占而不用自动回收**：§6.6。
8. **公平但不留空**：同优先级内按项目轮转，工作守恒（§7.1）。
9. **账本暴露浪费**：`gtb report` 给出“队列为空时的空闲 GPU 小时”“预留显存 vs 峰值显存”，任务结束事件带 `reserved / peak` 和下次该填的 `--vram`。

## 3. 架构

```
 Mac（无权威状态）                         每台服务器（权威）
┌───────────────────────────┐   ssh    ┌────────────────────────────────────────┐
│ gtb CLI  ── controller    │ ───────► │ node rpc   （每次请求一个短进程）        │
│   · 落位规划（复用 kernel）│  JSON    │    │ SQLite (WAL)                       │
│   · pump：补投、搬迁、缓存 │ stdin/   │ node daemon（常驻，每机唯一，flock）     │
│   · deploy / fleet 配置   │ stdout   │    · probe → reconcile → schedule 循环  │
│ 各 agent 的薄包装          │          │ supervisor（每个 run 一个）              │
└───────────────────────────┘          └────────────────────────────────────────┘
```

宿主机权威的理由：3090 / l40 / 4090x4 上有不经调度器起的进程，真实状态只在宿主机上；Mac 睡眠时队列必须照常推进；任意有 ssh 权限的机器都能当 controller，彼此不需要协调。

- **kernel**：纯函数，无 IO。数据模型、可用量、选卡、排序、状态机。daemon 与 controller 共用。
- **node**：`rpc` / `daemon` / `supervise` / `ensure` 四个入口。Python 3.8+ 纯标准库，打成单文件 `gpu_turbo.pyz`。
- **controller**：CLI、ssh 传输、部署、fleet 配置、项目档案、落位规划、pump、会话状态。
- **薄包装**：skill 文本 + 各平台支持的 hook。

## 4. 硬不变量（每条都要有测试）

- **I1 单一授予者**：每台机器只有一个 daemon（持有 `daemon.lock` 的 flock）。只有 daemon 授予。一次授予是一个 `BEGIN IMMEDIATE` 事务，以 `state='queued'` 为条件更新，影响 0 行就跳过；batch 任务的 run 记录在同一事务里创建；预留量从提交那一刻起计入。真实 GPU 只对应一个状态目录：`GPU_TURBO_HOME` 只有在同时指定了假 `nvidia-smi`（测试）时才允许改。
- **I2 容量**：授予时对每张被选的卡 `free(g) >= need`，其中
  `free(g) = memory.free(g) − Σ_lease max(0, reserved − observed) − margin(g)`。
  `memory.free` 取驱动实报值（不是 total − used，驱动自己还保留几百 MiB）；容量每卡实时读，不按型号写死。
- **I3 只会多算**：归不到 lease 的显存都已经体现在 `memory.free` 里，同时该 lease 的 `observed` 记 0，预留全额再扣一次。探测顺序固定为“进程 → 整卡 → 进程”，每个进程的 `observed` 取前后两次读数的较小值：进程在两次读数之间无论是增长还是释放，都不会让可用量被高估。
- **I4 绝不碰不是自己起的进程**：supervisor 只向**自己的直接子进程**发信号（它是 subreaper，孤儿子孙会过继给它，逐轮收割）。supervisor 已死时，只在用户显式 cancel 时处理遗留进程，由 daemon 执行（daemon 唯一会发信号的路径）：经 pidfd 打开 → 核对 environ 中本次 run 的 nonce → `pidfd_send_signal`；拿不到 pidfd 就只报告不杀。rpc 进程从不发信号。同 uid 不等于归属（`ucloud`、`me` 是多人共用账号）。
- **I5 主机策略**：`gpus_allowed` 之外的卡永不授予（l40 的 GPU3）；干净卡至少留 `reserve_empty` 张，只有任务等待超过 `reserve_patience_s` 才可动用（3090 的 2 张）；优先级不能绕过保留；大文件目录用主机策略给出的 `scratch`（4090x4 只用 `/dev/shm`）。宿主机本地的 `local.json` 可以再限制同时持有 gtb 租约的卡数（可随空卡数在设定范围内增减），或替换推送来的 `gpus_allowed`（见 §主机策略末段）。
- **I6 写操作幂等**：每个写 RPC 带客户端生成的 `req_id`，宿主机按 `req_id` 去重并重放原结果。任务 id、run id 由客户端生成。首次投递前把完整请求（含 `req_id` 与目标机器）写进本地 outbox，确认后删除；重试只发往同一台机器。宿主机上 id 已存在的 submit 一律是 duplicate。
- **I7 lease 一定会结束**：run 的进程全部消失、显式释放、认领超时三者之一。supervisor 死了而进程还在 → orphaned，继续记账直到进程消失。
- **I8 任务不丢**：被接受的任务要么处于可见的非终态，要么进入终态；事件至少投递一次。
- **I9 有序**：排序键见 §7.1。任务因缺 GPU 放不下、而同一轮里排在它后面的**占 GPU 的**任务却被授予，称为“被越过”（纯 CPU 任务的授予不算）；从首次被越过起超过 `starvation_after_s` 仍未启动的任务成为饥饿任务：排在同优先级所有任务之前，并独占它的排空卡，其他任何任务不得落在这些卡上。每台机器同一时刻至多一个饥饿任务（最早入队者）。饥饿任务需要的 CPU 与内存同样受保护：排在它后面的任务不得把可用 CPU / 内存压到它的需求以下。大小相同的积压任务彼此不构成越过，不会因为等得久而变成饥饿任务。
- **I10 崩溃安全**：daemon 在任意点崩溃，重启后经 reconcile 恢复一致。一个 run 的命令最多被执行一次：supervisor 拿到 `run.lock` 后先确认 `started.json` 与 `exit.json` 都不存在（否则直接退出），再原子写 `started.json`，然后 exec；有 `started.json` 就永不补起。
- **I11 搬迁只前滚、每跳换新 id**：迁出方记下目标机器和后继 id 后不回滚；任何 controller 看到 `migrating` 只做一件事——用记录的后继 id 向记录的目标幂等补交，然后确认（§8.4）。没有任何机器会被要求接受一个它见过的 id。

## 5. 数据模型

### 5.1 Job

```jsonc
{
  "id": "j-3k9x2m7q",
  "prev": null,                      // 搬迁前的 id（每跳换新 id）
  "group": "g-8f2c1a0b",             // 数组/批次，可为 null
  "array_index": 3,
  "name": "sweep-lr3e-4",
  "project": "demo-proj",
  "profile": "demo-proj/sweep-lr",     // 画像键；默认 project + "/" + name 去掉末尾数字；没给 name 时用“命令里的数字替换成 # 后的哈希”
  "owner": {"session": "…", "agent": "claude-code", "controller": "my-mac"},
  "kind": "batch",                   // batch | reserve
  "command": "python train.py --lr 3e-4",
  "variants": {                      // 每台可选机器上的落地方式；非 floating 只有一项
    "3090": {"cwd": "/data/me/demo-proj", "setup": "source …/activate llm", "env": {}}
  },
  "after": [],                       // 依赖的 job id（宿主机上只含同机依赖；跨机依赖由 controller 持有，见 §9.3）
  "res": {
    "gpus": [1, 1],                  // [min, max]；[0, 0] = 纯 CPU
    "vram_mib": null,                // null 或 0 按历史估值，缺少历史时见 §6.4
    "fixed_vram": false,             // true = 全程保留指定的每卡显存
    "exclusive": false,              // 整张干净卡，之后也不许别人进
    "light": false,                  // 计算轻（常驻服务），优先合卡
    "mps": true,                     // false = 不走主机的每卡 MPS（§8.5）；只在开启 MPS 的主机上有作用
    "cpus": 8,
    "fixed_cpus": false,             // true = 全程保留指定核数
    "mem_mib": 32000,
    "fixed_mem": false               // true = 全程保留指定主机内存
  },
  "tags": ["fp8"],                   // 主机标签约束（全部满足）
  "priority": 50,                    // low=20 normal=50 high=80
  "time_limit_s": null,
  "idle_timeout_s": null,
  "retries_oom": 2,
  "claim_ttl_s": 600,                // 仅 reserve
  "enqueued_at": 1796462400.0        // 首次入队时间，搬迁和重试都保留
}
```

### 5.2 状态机

```
held ──依赖全部 succeeded──► queued          依赖以非成功的最终终态结束 ──► cancelled(dep_failed)   （oom 后重排不是终态）
queued ──grant──► starting ──started.json──► running ──► succeeded | failed | oom | timeout | cancelled | lost
queued ──► cancelled
queued ──migrate_out──► migrating ──migrate_done──► moved          （迁出方终态，带去向与后继 id）
running ──supervisor 死、进程仍在──► orphaned ──进程消失──► lost
oom 且可重试 ──► queued（新 run，保留 enqueued_at）
reserve：queued ──grant──► granted ⇄ running（每次 exec 一个 run）──► released | expired
```

### 5.3 Run 与 Lease

- **run** = 一次命令执行（batch 的每次尝试、reserve 的每次 exec）：`(run_id, job_id, n, command, nonce, state, started_at, ended_at, exit_code, reason)`。
- **lease** = 任务在一张卡上的记账：`(job_id, gpu_uuid, gpu_index, reserved_mib, exclusive, elastic, observed_mib, peak_mib, peak_at, granted_at, released_at)`。释放后保留，作为账本。CPU / 内存记在 job 上。

### 5.4 宿主机存储

SQLite 表：`meta`、`requests`（req_id 去重，保留 24 h）、`jobs`、`runs`、`leases`、`events`（自增 id）、`profiles`（每个键保留最近 5 次完整运行的峰值）、`host_day`（每天的 GPU 秒计数器：total / leased / external / idle / idle_while_queue_empty）。

路径：

- 代码：`~/.local/share/gpu-turbo/gpu_turbo.pyz`。
- 状态：`~/.local/state/gpu-turbo/`：`state.db`、`daemon.lock`、`daemon.log`、`policy.json`、可选的 `local.json`、`wake`、`runs/<run_id>/{run.lock,started.json,exit.json,cancel}`。
- 日志：`<log_dir>/<run_id>.log`，`log_dir` 来自主机策略。终态 run 的日志与 run 目录保留 `log_retention_days`（默认 7）天后由 daemon 清理。

## 6. 资源记账

### 6.1 探测（每个 tick，按这个顺序）

1. `nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv,noheader,nounits`
2. `nvidia-smi --query-gpu=index,uuid,name,memory.total,memory.used,memory.free,utilization.gpu --format=csv,noheader,nounits`
3. 再跑一次第 1 条；每个 (pid, 卡) 的显存取两次的较小值，只出现一次的按 0
4. `nvidia-smi pmon -c 1 -s u`（每进程 GPU 利用率；取不到的记为未知）
5. `/proc/meminfo`、`/proc/stat`、相关 pid 的 `/proc/<pid>/environ` 与 `/proc/<pid>/stat`

每条命令默认超时 10 秒。设备编号或 UUID 冲突、显存读数超出容量、利用率越界、行损坏时，本轮暂停向涉事卡授予任务。整条 GPU 查询失败时保留已有 lease，暂停新的 GPU 授予。CPU 任务、认领到期和任务收尾照常进行。

### 6.2 归因

计算进程带有活跃 run 的 `GPU_TURBO_NONCE` 时，其显存归到该 run 在这张卡上的 lease。vLLM 等程序的 worker 改写进程名后，标记可能从 `/proc/<pid>/environ` 消失。对环境可读但没有标记的计算进程，沿同一 UID 的父进程查找最近的标记，并核对父子关系和进程启动时间。遇到旧标记、GTB 服务进程或无法核实的父子关系时停止。无法归到本卡 lease 的显存计作外部占用。祖先进程的标记只用于设备记账，孤儿进程的识别和发信号仍须核对进程自身的标记。

例外：本机 daemon 起的 MPS server（environ 里的 `CUDA_MPS_PIPE_DIRECTORY` 在 `mps_dir` 之下）是调度器自己的开销（每卡约 30 MiB），不算外部占用，也不从 `memory.used` 里算成未归因显存；这张卡在快照里带 `mps: true`。MPS 客户端（同样带这个 pipe 变量，但进程名不是 `nvidia-cuda-mps-server`）是任务进程，显存照常按 nonce 归因；`pmon` 把 MPS 的计算都记在 server 上、客户端一栏为 `-`，所以客户端的利用率取整卡利用率作为上限：卡闲时能判定空转，卡忙时不判定。

### 6.3 可用量与卡的分类

- `external(g)` = 外部进程显存之和 + max(0, memory.used − Σ 全部进程显存)。
- `margin(g) = vram_margin_mib`；`external(g) > clean_threshold_mib` 时再加 `foreign_headroom_mib`。
- 卡的分类（每轮计算一次）：
  - **closed**：策略禁用 / 本轮探测失败 / 有 exclusive lease / `free < 0`（超卖）/ 是别的任务的排空卡。
  - **clean**：没有 lease 且 `external <= clean_threshold_mib`。
  - **own**：有 lease 且 `external <= clean_threshold_mib`。
  - **ext**：`external > clean_threshold_mib`。
- CPU 可排核数为 `ncores − cpu_reserve − max(busy, busy_ema) − reserved_unused`。`busy` 是最近一个整机采样区间的忙核数，`busy_ema` 是平滑值。`reserved_unused` 只累计仍须保留的未用核数。可借用的未用核数记作 `elastic_unused`，已体现在可排量里。
- 主机内存的未用量为各活跃任务的 `max(0, mem_mib − observed_rss_mib)`。其中可借用的合计记作 `elastic_unused_mib`，仍需保留的合计记作 `reserved_unused_mib`。未测到有效常驻内存（RSS）时按零抵扣，并保留完整请求。
- 以 MiB 为单位，记物理内存为 T，策略系统预留为 R。所有满足条件的任务合计最多借出 `floor(T / 20)`，其余未用额度继续保留。`headroom_mib = max(floor(T / 10), R + elastic_unused_mib)`。即使全部借出额度同时被原任务用回，仍为系统保留至少 R。
- `committed_mib = Σ max(申请量, RSS)`。所有活跃任务都参加总量检查，包括按固定额度运行、启动中和失去监管的任务。按实测计费的 `managed_mib = Σ RSS + reserved_unused_mib`，与 `elastic_unused_mib` 相加等于 `committed_mib`。
- `commit_limit_mib` 取物理预算 `T − max(floor(T / 10), R)` 与可选的 `cgroup_limit_mib` 中较小值。控制端落位和节点授予使用同一预算。
- `free_mib` 取 `MemAvailable − headroom_mib − reserved_unused_mib`、`commit_limit_mib − committed_mib`、可选的 `mem_limit_mib − managed_mib` 及下述控制组余量中最小值。可排量不为正时停止新增授予，包括零内存申请。已有任务继续运行。

**控制组。** 宿主机按调度进程的 PID 读取 `/proc/<pid>/cgroup`，沿 `/sys/fs/cgroup` 可见的 v2 层级逐级检查。每级取有限的 `memory.high` 和 `memory.max` 中较小值作为 C。GTB 把系统的节流线也作为新任务排布边界，文件语义见 [Linux cgroup v2 内存控制器](https://docs.kernel.org/admin-guide/cgroup-v2.html#memory)。

父组用量已含子组。以下各项分别跨层取最小值，换算成 MiB 向下取整。

- 总额度 `cgroup_limit_mib` 取 C，约束任务承诺总量。
- 即时余量 `cgroup_free_mib` 取 `C − memory.current`。文件缓存也占用这部分额度。
- `cgroup_growth_mib` 取 `C − anon − shmem`，包含同组其他进程对匿名内存和共享内存的占用。再减去所有活跃任务尚未用到的申请量，给后期增长留出空间。两项用量来自 `memory.stat`，缺项时用 `memory.current` 代替两者之和。

没有读到有限额度时沿用整机和策略检查。后期增长按估值预留，文件缓存未必可及时回收。进程超出申请、其他负载增长或任务迁入另一控制组仍可能导致内存压力。

### 6.4 一个任务要多少显存

普通任务显式填 `--vram 0` 时按未声明估值处理，已有队列沿用同一规则。`--fixed-vram` 要求正数。

| 情形 | 需要 | 预留 | 之后 |
|---|---|---|---|
| `--vram V` | `free >= V` | V | 普通任务默认弹性 |
| 未声明，有过实测峰值 | `free >= est`，`est = ceil(max(最近峰值) × 1.15) + 512` | est | 普通任务默认弹性 |
| 未声明，无有效历史 | `free >= 0.5 × total` | 该卡当时的全部 free | 普通任务默认弹性 |
| `--fixed-vram V` | `free >= V` | V | 本次运行全程保留 V，超额已用仍计入物理占用 |
| `--exclusive` | clean 卡 | 该卡当时的全部 free，卡关闭 | 不缩 |

- **稳定后释放余量。** 普通批任务运行至少 `settle_min_s`（默认 180 秒），每张卡的实测峰值连续 `settle_window_s`（默认 300 秒）没有增长，且本次采样仍能归属到正的显存用量时，可将高出的预留降到「本次该卡峰值与同一画像最近五次峰值的最大值 + 512 MiB」，上限为物理卡容量。交互式 `reserve/exec`、独占任务、OOM 重试、标记为 `no_shrink` 的画像和设了 `elastic: false` 的主机保留原额度。升级后正在跑的任务沿用各自已记录的峰值和时间。
- **峰值回升。** 超出预留时，自动记账的任务临时扩到 `max(ceil(实测 × 1.15), 实测 + 512 MiB)`，上限为物理卡容量。已释放过余量的弹性任务再创新高且进入 512 MiB 余量时也会这样扩容。再次稳定后可以继续释放。可排量为负时关闭共卡并发一次 `gpu.overcommit` 通知；已运行的任务继续执行。
- **一次出事即收回**：某张卡上有 run 以 `oom` 结束 → 该卡上所有瘦过身的 lease 立即恢复为整卡预留（卡关闭，直到它们结束）并取消 elastic，对应画像标记为不再瘦身。
- 已经开始共卡后，新阶段仍可能出现历史中没有的显存尖峰。已知后期有大峰值、且必须保证其额度的任务可以用 `--fixed-vram`。

### 6.5 OOM

run 非零退出且日志尾部 64 KB 命中 **CUDA 显存** OOM 特征（如 `CUDA out of memory`、`torch.OutOfMemoryError`、`CUDA_ERROR_OUT_OF_MEMORY`、`CUBLAS_STATUS_ALLOC_FAILED`；主机内存不足不算）→ `oom`。若还有重试次数，且它出事时不是独自占着一张干净卡 → 重新入队：`vram := max(本次申请量, 预留, 峰值) × 1.3`（封顶为本机非 ext 卡里 `free + used − external − margin` 的最大值，即一张卡清空后真正给得出的量）、不再 elastic、保留 `enqueued_at`；下一次不进 ext 卡，也不回出事的那张卡（除非它已经是 clean）。独占干净卡仍 OOM → 终态，不重试。

### 6.6 空转与回收

- reserve：没有活跃 run 且距 `max(granted_at, 上一个 run 结束)` 超过 `claim_ttl_s` → `expired`。
- 每进程 GPU 利用率 <3% 持续 `idle_warn_s`（900）→ `job.idle` 事件（利用率未知的进程不判定）。任务设了 `idle_timeout_s` 则到时终止（没有默认值）。orphaned 的 run 不自动终止，只响应显式 cancel。
- `time_limit_s` 到期 → 终止，状态 `timeout`。
- 终止的做法只有一种：daemon 在 run 目录写 `cancel` 文件（含原因），supervisor 轮询到后对直接子进程 SIGTERM，宽限 30 s 后 SIGKILL。走 MPS 的 run 在信号之前先结束 GPU 工作，见 §8.5“取消与结束”。

### 6.7 账本（记卡）

- 实时：`gtb status` 每卡一行：容量 / 驱动可用 / 可调度，租户（job、项目、会话、预留、实用、峰值、利用率、起始时间），外部占用（用户、pid、显存）。
- 历史：lease 表（谁、哪张卡、何时到何时、预留、峰值）+ `host_day` 计数器。`gtb report`：各项目 GPU 小时、预留 vs 峰值、排队等待时间、队列为空时的空闲 GPU 小时。

## 7. 调度内核

### 7.1 队列顺序

`share(p)` = 项目 p 在本机运行中 lease 的 `reserved / total` 之和（纯 CPU 任务按 `cpus / ncores`），含本轮已授予的。排序键：

`(−priority, 饥饿任务在前, share(project), last_grant_at(project), enqueued_at)`

工作守恒：只要有任务放得下就放。

### 7.2 一轮调度

```
pass(now):
  snap = probe()
  reconcile(snap)            # run 收尾、依赖解锁、认领到期、observed/peak、瘦身、越界、空转、host_day
  classify cards; compute free
  # 第一阶段：按顺序给每个任务它的下限
  for job in ordered(queued):
      cands = 可用卡（按 §7.3 排好序），去掉 closed 和别人的排空卡
      if len(cands) >= gpus.min and cpu/mem 放得下:
          grant(job, cands[:gpus.min])   # 事务，state='queued' 为条件；随即更新 free、卡的分类、项目份额
      else:
          记录 blocked_reason；若原因是缺 GPU，标记本轮“放不下”
  # 第二阶段：给本轮授予的区间任务（gpus.max > gpus.min）补卡
  for job in 本轮授予的区间任务（按顺序）:
      只从非保留的 clean 卡里补，直到 gpus.max 或没有卡
  # 越过与饥饿
  对每个“放不下”的任务：本轮有排在它后面的任务被授予 → 若还没有 skipped_since 则记为 now
  若本机当前没有饥饿任务：在 now − skipped_since >= starvation_after_s 的任务里取最早入队的一个，
      标为饥饿并圈定排空卡（粘性；排空卡不再可行时重选）
  为新授予的 batch 任务创建 run（与授予同一事务）并拉起 supervisor
```

多卡任务必须在同一台机器上一次给齐下限。排空卡的选法：取 `gpus.min` 张；候选是“扣掉 external 和 margin 后容量足够”的卡（整卡任务的候选还要求 `external <= clean_threshold_mib`），取受管 lease 占用最少的。凑不出就不圈卡，也不标饥饿。

### 7.3 候选卡顺序

| 任务 | 顺序 |
|---|---|
| 普通（计算型） | clean（保留名额之外）→ own（利用率低者先，其次 best-fit）→ ext（同前；需 `squeeze_foreign`）→ 保留的 clean（需等待 >= `reserve_patience_s`） |
| `light`，或队列里有被阻塞的整卡任务时 | own → ext → clean → 保留的 clean |
| `exclusive` | clean → 保留的 clean |
| 未声明显存且无画像 | clean → `free >= 0.5 × total` 的 own / ext 卡 → 保留的 clean |
| OOM 重试 | 同普通，但跳过 ext |

“保留名额之外”：取走后剩余 clean 卡数 >= `reserve_empty`。保留卡的耐心值从任务到达本机的时间算起（搬迁来的任务不能立刻动用保留卡）。卡多时铺开（两个重计算任务挤一张卡各跑一半速度），卡紧时合卡；3090 上“优先留 2 张空卡，必要时挤一挤”即 ext 排在保留卡之前。

### 7.4 CPU

任务实测核数取同一次运行累计 CPU 时间的增量除以采样间隔。先按运行标记汇总各进程的 `utime + stime + cutime + cstime`，再加入该次运行的 supervisor 回收子进程的时间。子进程被回收时，已采过的时间从子进程转到父进程，只计一次。supervisor 自身的 CPU 和 RSS 不计入任务。

连续两次采样至少要匹配一个 PID、启动时间和运行标记都相同的进程。子进程消失和父进程回收可能分属两次采样，累计值至少按持续存活进程的自身增量前进。遇到旧版快照、supervisor 身份变化或累计跳变超出整机能力时，按已匹配进程的自身增量计一次并重建基线。未携带标记的子进程可能要到回收时才能计入，短窗口仍会有波动。整机忙核数独立读取 /proc/stat。

纯 CPU 任务只过 CPU / 内存检查，环境里 `CUDA_VISIBLE_DEVICES=""`。GPU 任务默认 `cpus = min(8, ncores // ngpus)`，同样记账；这个默认值是**软请求**：授予时取 `min(默认值, 当前可用核数)`、下限 1，可用核数不足不会让 GPU 任务排队（CPU 可压缩，让卡闲着的代价更大；机器上别人的进程占满 CPU 是常态）。显式 `--cpus` 与纯 CPU 任务仍是硬约束；软请求同样服从饥饿任务的 CPU 保护。线程数经 `OMP_NUM_THREADS` 等环境变量下发，不绑核。

普通批任务启动满 30 秒后，同一运行的进程在连续两次采样中可识别，整机忙核数也可测时，GTB 将未用的 CPU 额度开放给其他任务。首次采样、启动期、无法确认用量、失去监管、交互式预留及 `--fixed-cpus N` 都按完整授予量记账，已计入整机负载的任务用量从预留中抵扣。禁用主机策略 `elastic` 也会保留完整额度。升级前提交的普通任务在满足相同条件时自动生效。运行中的任务仍可增加线程用量，多个任务同时忙起来时由操作系统分配 CPU 时间。

每个任务启动时都要满足完整的主机内存请求，同一轮授予也按全额扣减。普通批任务使用 `--mem` 时，运行满 30 秒、连续两次采样识别到同一进程（PID、启动时间和运行标记一致）且当前 RSS 为正，才允许按 §6.3 借出部分余额。每轮按最新用量重算，采样丢失时恢复预留。等待依赖或排队时不占用运行额度，饥饿任务的队列保护维持原规则。`--fixed-mem`、交互式 `reserve/exec`、关闭 `elastic` 和未满足采样条件的任务都保留完整额度。CPU 和内存可独立指定固定预留。旧批任务默认参与，`GPU_TURBO_MEM_MIB` 始终保留原请求值。

单项申请达到 32 GiB 或 T 的 10% 时，若已有大任务刚获授、正在启动或启动未满 30 秒，后续大任务排队，其他任务仍按剩余额度判断。系统可用内存不超过 `max(floor(T / 10), R)` 时暂停新授予。可用内存低于该值的两倍且 Linux 内存 PSI 的 `full avg10` 达到 5% 时也暂停。内核 `oom_kill` 计数增加后暂停 60 秒，再次增加会重新计时。缺少 PSI 或 OOM 计数器时其余约束仍生效，首次读取历史计数不触发暂停。

RSS 按可归属的进程相加，共享页可能多计，未携带运行标记的子进程或独立的共享内存文件可能漏计。整机 `MemAvailable` 仍反映系统内存压力。GTB 不会强制收回已借出的内存，多个任务在采样间隔内同时增长仍有 OOM 风险。后期才大量分配内存的任务可用 `--fixed-mem`。

## 8. 宿主机运行时

### 8.1 daemon

- 常驻。任何 rpc 发现 `daemon.lock` 没被持有就拉起一个（双 fork + setsid）；`node ensure` 做同样的事，供 cron 调用（`gtb fleet deploy` 默认安装带 `# gpu-turbo` 标记的 `@reboot` 与 `*/5` 两行 crontab，`--no-autostart` 跳过，`gtb fleet autostart off` 移除；这样 Mac 离线时 daemon 被误杀或机器重启后队列仍能恢复）。
- tick：有 queued / starting 任务时 2 s，否则（含只有 held 任务时）15 s；rpc 写入后 touch `wake`，daemon 在 0.2 s 内醒来。
- 升级：controller 部署新 pyz 后发 `shutdown`，daemon 跑完当前轮退出，下一次 rpc 拉起新版本。supervisor 只通过 run 目录里的文件与 daemon 交互，文件格式稳定，新旧版本可以共存。
- reconcile 对每个 starting / running 的 run：
  - `run.lock` 被持有 → 存活（有 `started.json` 则置 running）。
  - 锁空闲、有 `exit.json` → 收尾。
  - 锁空闲、有 `started.json`、无 `exit.json` → 还有带该 nonce 的进程则 orphaned，否则 lost。
  - 锁空闲、无 `started.json`、已超过 30 s → 重新拉起 supervisor（命令确定没跑过）。
- `boot_id` 变了（机器重启过）→ 所有 starting / running / orphaned 记 lost，lease 释放，队列保留。

### 8.2 supervisor（每个 run 一个进程）

拿 `run.lock`（拿不到就退出）→ `started.json` 或 `exit.json` 已存在就退出 → 设为 subreaper → 原子写 `started.json` → fork 出子进程：`setsid`，stdout / stderr 直接追加到日志文件，exec `bash -c 'cd <cwd> && <setup> && <command>'` → 每 0.5 s：`waitpid(-1, WNOHANG)` 收割、检查 `cancel` 文件 → 主子进程退出后，对剩余直接子进程 SIGTERM、宽限、SIGKILL，循环到没有子进程 → 原子写 `exit.json` → 退出。cwd 不存在等启动失败 → `failed`，原因写明。

下发的环境变量：

```
CUDA_DEVICE_ORDER=PCI_BUS_ID
CUDA_VISIBLE_DEVICES=0,2          # nvidia-smi index；CPU 任务为空串
NVIDIA_VISIBLE_DEVICES=0,2
GPU_TURBO_JOB  GPU_TURBO_RUN  GPU_TURBO_NONCE  GPU_TURBO_GROUP  GPU_TURBO_ARRAY_INDEX  GPU_TURBO_ATTEMPT
GPU_TURBO_HOST  GPU_TURBO_GPUS  GPU_TURBO_NUM_GPUS  GPU_TURBO_GPU_UUIDS
GPU_TURBO_VRAM_MIB                # 每卡预留
GPU_TURBO_VRAM_FRACTION           # 预留 / 卡容量，给 vLLM --gpu-memory-utilization 用
GPU_TURBO_CPUS  GPU_TURBO_MEM_MIB  GPU_TURBO_SCRATCH
TMUX_TMPDIR=<run 目录>            # 任务里起的 tmux server 用私有 socket，不与同账号其他人共用
OMP_NUM_THREADS / MKL_NUM_THREADS / OPENBLAS_NUM_THREADS / NUMEXPR_NUM_THREADS   # 仅当 spec 未自带
GPU_TURBO_MPS=0|1                 # 本次是否走主机的每卡 MPS（§8.5）
```

走 MPS 的 run 另有：`CUDA_VISIBLE_DEVICES=<GPU UUID>`（MPS server 只看得见自己那张卡，物理编号在客户端解析不到；`GPU_TURBO_GPUS` 仍是 nvidia-smi 编号）、`CUDA_MPS_PIPE_DIRECTORY`、`CUDA_MPS_LOG_DIRECTORY`，声明了 `--vram` 时还有 `CUDA_MPS_PINNED_DEVICE_MEM_LIMIT=0=<预留>M`。

### 8.3 rpc

启动标记与当前系统一致时，读请求直接使用 SQLite WAL 中已提交的数据。首次初始化或重启恢复才需要在写事务内再次核对启动标记。并发的 `watch` 无需排在调度写事务之后。

`ssh <alias> python3 ~/.local/share/gpu-turbo/gpu_turbo.pyz node rpc` 从标准输入读取一个请求，向标准输出写一个响应。下方依次示意查询请求、成功响应和协议版本错误响应。

```jsonl
{"v": 1, "op": "events", "args": {"cursor": 40}, "client": {"version": "0.2.25"}}
{"ok": true, "result": {"events": [], "cursor": 40}}
{"ok": false, "error": {"code": "version_mismatch", "message": "…"}}
```

| op | 作用 |
|---|---|
| `hello` | 版本、策略哈希、daemon 是否存活 |
| `status` | 完整快照（足够喂给 kernel 做模拟）+ 租户 + 队列；快照超过 5 s 就现场探测 |
| `submit` | 一批 job spec；逐个返回 accepted / duplicate / rejected(原因)。id 已存在即 duplicate。带 `after` 的任务：前驱必须在本机且不是 migrating / moved（否则 rejected，并返回前驱去向），同一事务里把前驱标为 pinned（不可搬迁） |
| `list` / `info` | 查询；moved 的任务返回去向 |
| `cancel` | 按 id / group；queued、held 直接置 cancelled，运行中的写 cancel 文件，orphaned 的按 I4 处理 |
| `exec` / `release` | 在已授予的 reserve 里新建 run（客户端给 run_id，重复即 duplicate）；释放。exec 与认领到期在事务里争同一个 `granted` 状态，只有一个生效 |
| `wait` | 长轮询（<= 50 s）：给定任务到达某状态、或游标之后有匹配事件时返回 |
| `watch` | 一次最多检查 256 个任务状态或会话事件游标，最多等 5 秒。只返回就绪条件的位置，保持既有 `wait` 接口兼容 |
| `events` | 游标之后的事件，按 session / project 过滤 |
| `logs` | 按字节 offset 读取。首段支持 `tail` 指定末尾行数，节点从文件尾按 64 KiB 分块定位，后续按返回的绝对 offset 续读。旧节点忽略该字段时由客户端截取 |
| `migrate_out` / `migrate_done` | §8.4 |
| `set_policy` / `shutdown` / `report` | 策略、升级、账本聚合 |

同一控制目录下的等待进程按主机和配置分组，在 `watch/` 发布持锁的临时等待条件。每组同时只有一个进程调用 `watch`。就绪时各等待者按自己的任务或游标读取详情，迁移和退出码仍以节点为准。进程退出会释放文件锁，后续等待者可清理失效条件并接手。没有额外守护进程。

同一控制端同一目标的 SSH 及 rsync 共用文件锁限流，备用别名不增加额度。最多 2 条长轮询、4 条普通读通道和 2 条额外控制通道。写请求和元数据查询也可使用空闲读通道。等锁用时计入 SSH 调用的超时预算。新版本使用单独的复用套接字，升级时旧等待者可按原协议结束。

版本规则：只升不降。`hello` 返回宿主机 pyz 的版本与内容哈希；客户端版本**严格高于**宿主机 → 自动部署（上传后先校验哈希再原子替换）并 `shutdown` 旧 daemon 后重试一次；版本相同而哈希不同 → 不自动部署，只在 `fleet doctor` / `status` 里提示，由显式的 `gtb fleet deploy` 覆盖；内容哈希只覆盖在宿主机上运行的代码（`kernel/`、`node/`、包入口），controller、CLI 文案与包装层的改动不影响它（否则插件缓存副本与仓库检出副本会互相覆盖、反复重启 daemon）；客户端版本低于宿主机且协议号 `v` 不同 → 报错“请升级 gtb”，不覆盖。版本按数字段比较。策略哈希不一致 → 推策略后重试一次。

### 8.4 跨机搬迁（只前滚，每跳换新 id）

对 queued、未 pinned 的 floating 任务 j（在 A），若可选机器 B 现在就能起它（在本次 pump 取到的 B 的快照上用 kernel 模拟——每台机器每次 pump 只取一次快照，同一次 pump 里先前的搬迁决定计入后续模拟；快照之后 B 被别人占满属于可接受的竞态：任务在 B 排队，满 60 s 后重新评估，且 B 的队列里没有排在它前面、会用到同一批卡的任务），且 j 入队本机已超过 60 s：

1. `A.migrate_out(j, to=B, successor=j2)`：以 `state='queued'` 为条件 → `migrating`，记录 `to=B` 与后继 id `j2`（controller 新生成），返回完整 spec。
2. `B.submit(spec, id=j2, prev=j)`：幂等；保留 `enqueued_at`、group、array_index、优先级。
3. `A.migrate_done(j)` → `moved(to=B, successor=j2)`。

恢复：任何 controller 的 pump 看到 A 上的 `migrating`，就用记录的 `j2` 和 `B` 执行第 2、3 步；B 不可达就保持 `migrating`。没有回滚路径。`info` / `wait` 遇到 `moved` 沿后继链跟到当前所在机器；展示时写作 `j2 (was j)`。

### 8.5 每卡 MPS（主机策略 `mps`，默认开）

gtb 默认让多个任务共卡，但不同进程在同一张卡上是分时运行的，小 kernel 的任务互相等。CUDA MPS 让同一张卡上的多个进程真正并发，还能给每个客户端设显存上限。0.2.13 起默认开启（不想要的主机设 `mps: false`），宿主机 daemon 给每张需要的卡起一个属于本账号的 MPS control daemon，单卡任务都接进去。

- **谁走 MPS**：主机 `mps: true`，且任务是单卡、非 `--exclusive`、没有 `--no-mps`。多卡任务不走（一个 MPS server 跨多卡、NCCL / CUDA IPC 在 MPS 下的行为尚未验证），`--exclusive` 整卡独占也不需要。CPU 任务不涉及。
- **起停**：派发时如果这张卡的 control daemon 没在应答，就在 `<mps_dir>/<UUID 前 8 位>/{pipe,log}` 下用 `nvidia-cuda-mps-control -d` 起一个（`CUDA_VISIBLE_DEVICES=<UUID>`，环境同 daemon 的服务环境，不带任务的 nonce）。它的 `PATH` 补上 control 所在目录和 `/usr/sbin`、`/usr/bin`、`/usr/local/cuda/bin`：control daemon 按 `PATH` 找 `nvidia-cuda-mps-server`，Debian 把它装在普通用户 `PATH` 之外的 `/usr/sbin`，找不到时 server 一起就以 1 退出、不留日志，所有客户端报 CUDA error 805。卡上没有未结束的 MPS run 满 `mps_idle_stop_s`（默认 600 s）后发 `quit`；`quit` 会等残留客户端退出。主机关掉 `mps` 后，空闲的 control daemon 在下一轮停掉。control daemon 独立于 daemon 存活：daemon 升级、重启后按 pipe 目录收养已在跑的那个，不重起；`fleet uninstall` 会让它们全部 `quit`。
- **起不来就不用**：找不到 `nvidia-cuda-mps-control` 或 `nvidia-cuda-mps-server`、启动失败或 5 s 内不应答，或者（0.2.23）这张卡需要新起 MPS server、本机驱动把 server 的共享内存放在 `/dev/shm`、而 `/dev/shm` 余量不足 64 MiB → 这次 run 改回普通方式启动（去掉 MPS 变量，`CUDA_VISIBLE_DEVICES` 换回物理编号，`GPU_TURBO_MPS=0`），并发一条 `mps.unavailable` 事件（含原因）。已经写出 `launch.json` 的 run（重新拉起 supervisor 的情形）不改启动方式。`/dev/shm` 一条的来历：UCloud 4090 的 550 驱动给每个 MPS server 在 `/dev/shm` 建一个 4 KiB 的命名区域，`/dev/shm` 写满时 server 刚起就退出，control daemon 反复重起，客户端一律报 CUDA error 805（12-14 4090x4 实测）；580、595 驱动用匿名共享内存，不受影响。驱动用哪种，从各卡 `server.log` 最后记下的那种区域判断，查不到时按命名区域处理；卡上已有 server 在服务时，新客户端直接接入，不检查。
- **显存上限。** 主机开启 `mps_mem_limit`（默认 false）、且任务填写了 `--vram` 或 `--fixed-vram` 时，GTB 设置 `CUDA_MPS_PINNED_DEVICE_MEM_LIMIT=0=<reserved_mib>M`，客户端超出即 CUDA OOM（按 §6.5 处理）。上限包括客户端自己的 CUDA context（实测约 200–500 MiB），与 nvidia-smi 按进程记的口径一致。MPS 上限在启动时定下，后续调度预留变化只影响共卡记账。
- **前提**：卡的 compute mode 是 Default（不是 Exclusive Process）；同一张卡上本账号以外的进程、别人的 MPS 不受影响，实测可以共存。
- **取消与结束（0.2.22）**：NVIDIA 不支持在 MPS 客户端还有 GPU 工作时用信号结束它，server 可能因此进入致命错误，把同卡所有客户端一起结束。3090、l40 上出现过 5 次：取消一个任务，同卡别的项目跑了 10 多小时的任务随之报 CUDA 错误退出。所以 supervisor 每次发信号前，先找出本 run 进程树里会被这个信号直接杀死的进程：SIGKILL 是全部进程；SIGTERM 是没有捕获、也没有忽略它的进程。再经该卡的 control daemon 查 `get_server_list` / `get_client_list`，对其中属于这些进程的客户端调用 `terminate_client <server> <client>`。该客户端之后的 CUDA 调用报 `cudaErrorMpsClientTerminated`，随后照常发信号；同卡其他客户端不受影响。自己处理 SIGTERM 的进程不受这一步影响，仍可在宽限期内存检查点、正常退出；宽限期满仍在的进程，在 SIGKILL 前再处理一次。每个进程只查一次，结果追加到 `runs/<rid>/terminate.json`（信号、查过的进程数、每个 server 的客户端数、已结束和失败的客户端）。查询或终止失败只记录，信号照发。supervisor 已死、用户显式 cancel 的 orphaned run 由 daemon 按同样规则处理，对象是核对过 nonce 的遗留进程。已在跑的 run 仍由启动时的 supervisor 代码管理，升级后启动的 run 才会这样结束。
- **观测**：`gtb status` 在开着 MPS 的卡和走 MPS 的 lease 后面标 `mps`；快照字段见附录 A.1。

| 主机策略 | 默认 | 含义 |
|---|---|---|
| `mps` | true | 开启每卡 MPS |
| `mps_idle_stop_s` | 600 | 卡上没有 MPS run 多久后停掉 control daemon |
| `mps_mem_limit` | false | 有 `--vram` 时按预留设 `CUDA_MPS_PINNED_DEVICE_MEM_LIMIT` |
| `mps_dir` | `<状态目录>/mps` | pipe 与日志目录的根；Unix socket 路径限 ~107 字节，过长就改短 |

## 9. controller（控制端）

### 9.1 fleet 配置 `~/.config/gpu-turbo/fleet.json`

```json
{
  "version": 1,
  "defaults": {
    "vram_margin_mib": 512, "foreign_headroom_mib": 2048, "clean_threshold_mib": 256,
    "squeeze_foreign": true, "reserve_empty": 0, "reserve_patience_s": 600,
    "starvation_after_s": 600, "elastic": true,
    "cpu_reserve": 2, "mem_reserve_mib": 8192, "slot_min_mib": 4096
  },
  "hosts": {
    "3090":   {"ssh": ["3090", "lab-3090"], "reserve_empty": 2, "scratch": "/data/me/gpu-turbo",
               "tags": ["ampere", "bf16", "24g", "bigdisk"]},
    "l40":    {"ssh": ["l40", "lab-l40"], "gpus_allowed": [0, 1, 2], "clean_threshold_mib": 1536, "scratch": "/home/me/gpu-turbo",
               "tags": ["ada", "bf16", "fp8", "48g"]},
    "4090x4": {"ssh": ["4090x4"], "scratch": "/dev/shm/gpu-turbo", "log_dir": "/dev/shm/gpu-turbo/logs",
               "tags": ["ada", "bf16", "fp8", "24g", "bigram"]},
    "4090x2": {"ssh": ["4090x2"], "scratch": "/dev/shm/gpu-turbo", "tags": ["ada", "bf16", "fp8", "24g"]},
    "v100x4": {"ssh": ["v100x4"], "scratch": "/dev/shm/gpu-turbo", "tags": ["volta", "fp16", "32g"]}
  }
}
```

`gtb fleet init` 生成这份默认值。`clean_threshold_mib` 按机器设：l40 每张卡常驻别人约 1 GiB 的空闲 Jupyter 上下文，所以放宽到 1536；其他机器上 1.4 GiB 的进程是真在用，不能算干净。主机策略随部署推到宿主机（`policy.json`），daemon 自给自足。`mem_limit_mib`（默认 null）给本机 gtb 任务的内存总量设软上限：按 §6.3 的 `managed_mib` 记账，超过上限的任务排队并给出原因；它只限制排布，不杀进程。每卡 MPS 的四个字段（`mps`、`mps_idle_stop_s`、`mps_mem_limit`、`mps_dir`）见 §8.5；开启 `mps` 的主机上 `gtb fleet doctor` 还检查能否找到 `nvidia-cuda-mps-control` 和 `nvidia-cuda-mps-server`。这四个字段取默认值时不计入 policy hash，所以 0.2.11 的 controller 仍能与保持默认值的新宿主机配合（MPS 照常开启）；要把某台主机设成非默认值（如 `mps: false`），controller 须是 0.2.12 及以上。

宿主机本地限制（0.2.20 起）：`~/.local/state/gpu-turbo/local.json` 可写 `{"gpu_cap": 6, "gpu_cap_prefer": [4, 5]}`。`gpu_cap` 是同时持有 gtb 租约的卡数上限，卡号不固定：未到上限时只开干净卡，不挤到有外部进程的卡上；同一轮里的多卡任务、范围请求和饥饿腾卡都计入。超过上限时（例如刚写入上限），先按 `gpu_cap_prefer` 的顺序、再按卡号保留卡，其余持有租约的卡不再授予，任务自然结束后退出。排队原因写明 `N-card cap reached` 或 `over the N-card cap, draining`，`status` 中这些卡标 `capped` 且 `allowed` 为 false。这两个字段不写进 `policy.json`、不计入 policy hash，任何 controller 推送策略都不会改动它们，所以主机所有者可以单方面设定；daemon 每轮重读，改动几秒内生效。文件无法解析或字段非法时按 `gpu_cap: 0` 处理并在策略中给出 `local_error`，即停止开新卡而不是放开上限；删除文件即取消上限。用临时文件加 `mv` 原子替换。

0.2.24 起可在 `gpu_cap` 之上再按空卡数加卡，例如 `{"gpu_cap": 5, "gpu_cap_extra": {"keep_empty": [1, 1, 1]}}`：`gpu_cap` 变为保底张数，`keep_empty` 第 n 项是持有第 `gpu_cap`+n 张卡时要给别人留的空卡数，项数决定最多多开几张（此例最多 8 张）。可选字段及默认值：`empty_s` 600、`cpu_max` 0.85。任务长短和时限不影响能用哪些卡；0.2.24 的 `job_s` 已取消，0.2.25 起写了它按非法字段处理。规则如下。

- **加卡**：有任务放不下，且连续空了 `empty_s` 的干净卡在开完一张后仍够 `keep_empty`，整机 CPU 占用低于 `cpu_max`，没有卡正在退，距上次加卡满 60 s，才把上限加一。一次一张，只开已空满 `empty_s` 的卡。读不到的卡不算空卡。
- **退卡**：空卡数低于当前张数对应的 `keep_empty` 并持续 60 s 时，选一张卡停止授予，直到空卡够留或只剩 `gpu_cap` 张。先选没有外部进程的卡，因为退掉与别人共用的卡空不出整卡；再选“跑得最久的任务”开始得最晚的那张：任务何时结束无法预知，已经跑了很久的多半还要跑很久。不终止任务；开始退后，即使空卡数回升也退到底，只有持有的卡数已回到 `gpu_cap` 才取消。
- 状态在策略的 `gpu_cap_state` 中给出：`cap` 当前上限、`max` 最多张数、`draining`、`ready`、`empty` 和 `hold`（此刻不能加卡的原因，也附在排队原因末尾）。每次加卡、退卡写入 `daemon.log`；`meta` 表的 `gpu_cap_days` 按天累计空卡为 0 的秒数、多用的卡秒数和加退次数，保留 30 天。超过 2 分钟没有轮询时丢弃旧状态，从头计时。
- 配了 `gpu_cap_extra` 的主机不再看策略里的 `reserve_empty`，给别人留几张空卡只由 `keep_empty` 决定。`keep_empty` 可以是 0，即不留空卡。
- 字段非法时同样按 `gpu_cap: 0` 加 `local_error` 处理。0.2.23 及更早的节点不认识 `gpu_cap_extra`，会按字段非法停止开新卡，所以回滚前先把 `local.json` 改回不含它的写法。

0.2.25 起可用 `gpu_cap_share` 允许与外部进程共卡，例如 `{"gpu_cap": 3, "gpu_cap_share": {"ours": 0.2, "others": 0.6, "steady_s": 600}}`，三个字段都可省略，默认值即此例。两个比例都按整卡显存算，不同容量的卡用同一套设定。没有配置它时，有卡数上限的主机仍只开干净卡。

- **只在不足 `gpu_cap` 张、又没有干净卡时挤**：外部占用不超过 `others`，并且连续 `steady_s` 变化不超过整卡的 5%，才可开这张卡，先选利用率最低的。到了 `gpu_cap` 张，再开的只能是干净卡。`steady_s` 从外部占用首次超过 `clean_threshold_mib` 算起，用外部进程的显存之和判断，不受本机任务启动时的短暂误差影响。设这一条是因为外部程序刚启动时占用常会猛涨（3090 实测：占用不到 4 GiB 的卡，30 分钟内有 22% 又涨了 8 GiB 以上）。
- **与别人同卡时，gtb 合计不超过 `ours`**：按该卡各租约 `max(预留, 实测)` 之和加新任务的需求计算，不分谁先来。超出时只是不再加任务，不终止已有任务。
- 独占、多卡以及显存需求未知的任务不与外部进程共卡；也不为饥饿任务排空有外部进程的卡。
- `status` 里有外部进程的卡，`sched_free_mib` 已按上述规则收窄，不能再加任务时为 0。排队原因有 `memory of others changed within 10 min`、`others hold 70% of the card, over 60%`、`beside others gtb holds up to 4915 MiB, 915 left`、`only one-card jobs with a known size run beside others` 和 `external use N MiB; only clean cards open now`。
- 各卡的稳定起点记在策略的 `gpu_share_state`。两次轮询相隔超过 `steady_s` 的一半（至少 2 分钟）就重新计时；主机很忙时一轮可能要几分钟，间隔较短且占用没变仍算稳定。`gpu_cap_state.shared` 是当前与别人共用的卡数，`gpu_cap_days` 的 `shared` 按天累计共用的卡秒数。字段非法时停止开新卡。0.2.24 及更早的节点不认识 `gpu_cap_share`，回滚前先从 `local.json` 去掉它。

0.2.21 起 `local.json` 还可写 `gpus_allowed`（`null` 表示全部卡，或卡号列表），在本机替换推送来的卡号集合，例如 `{"gpu_cap": 3, "gpus_allowed": null}` 表示任意 3 张、不固定卡号。推送来的值仍原样写进 `policy.json`、仍决定 policy hash，生效策略中另以 `pushed_gpus_allowed` 给出；controller 之后再推送也只改这个推送值，本地值继续生效。非法值同样按 `gpu_cap: 0` 加 `local_error` 处理，此时推送来的 `gpus_allowed` 照常生效。

### 9.2 项目档案 `.gpu-turbo.json`（仓库根）

```json
{
  "project": "demo-proj",
  "hosts": {
    "3090": {"cwd": "/data/me/demo-proj", "setup": "source /data/me/miniforge3/bin/activate llm"},
    "l40":  {"cwd": "/home/me/demo-proj", "setup": "source ~/envs/x/bin/activate"}
  },
  "sync": {"exclude": [".git", ".venv", "outputs"]}
}
```

不带 `--host` 提交时，可选机器 = 有档案的机器 ∩ 标签约束 ∩ 容量上可能满足的机器。“不可能满足”（退出码 126 / rejected）只按静态条件判定：标签、核数、内存总量、卡的总容量与张数；探测失败、卡暂时不健康、当下没空位都不算，那是排队或稍后重试。`gtb sync [host…]` 把仓库 rsync 到各机 cwd；`--sync` 在提交时同步到该任务的全部可选机器（搬迁时不再同步，避免把之后改过的工作区推给已排队或在跑的任务）。没有档案的仓库必须 `--host X --cwd …`。档案由 agent 建：skill 写明“第一次在某台机器上配好环境后，把它登记进 `.gpu-turbo.json`”；空槽推送会列出尚未建档的空闲机器。

### 9.3 落位、pump、本地状态

- **落位**：取各可选机器的 `status` → 用 kernel 在本地逐个模拟放置 → 现在放得下的按模拟结果分发；放不下的按各机对该任务可用的总容量比例入队。
- **outbox 的范围**：只有 `submit`、`exec`、`cancel`、`release`、`migrate_done` 进 outbox。`set_policy`、`shutdown`、`migrate_out` 是“按当前情况做的决定”，失败就失败、下次按当时的情况重做，绝不重放旧请求。被宿主机明确拒绝（非可重试错误）的请求立即从 outbox 删除并如实报错。outbox 里尚未送达的任务可以被 `gtb cancel` 直接撤掉。
- **pump**（`gtb pump`，幂等，文件锁保护，至少间隔 20 s）：重放 outbox、前滚 migrating、做搬迁、刷新本地缓存。`gtb pump` 与会话级 `gtb wait` 的循环（每 30 s）同步执行它；阻塞式跟随（`logs -f`、`run`、`exec` 跟随、`wait <id>`）每轮按 20 s 间隔拉起后台 pump；其他命令只在距上次 pump 超过 20 s 时拉起一个后台 pump，不等它；`gtb fleet …` 子命令不拉 pump（`fleet init` 之后用户还没编辑配置，不能去连默认列表里的机器）。本地缓存以 `fleet.json` 的主机为准：缓存里多出来的主机读时忽略、写回时清掉。一次 pump 对每台机器至多取一次 status，在本地顺序模拟全部搬迁决定，代价不随排队任务数增长。同步 hook 不跑 pump：只读缓存，缓存旧于 60 s 时拉起一个后台 pump 且不等它。outbox 里未送达的任务在 `gtb ps` 里以 `undelivered` 状态显示。可选用 launchd 每分钟跑一次（`gtb fleet pump-agent on`）。
- **跨机依赖**：`--after` 指向的任务（或 group）不全在同一台机器时，后继任务留在 controller 的 outbox 里（状态 `held`，`gtb ps` 可见），pump 每次检查各前驱：全部 succeeded → 此时再做落位并提交；任一前驱以非成功终态结束 → 丢弃并记一条 `job.cancelled(dep_failed)` 本地事件。同机依赖仍由宿主机解析（Mac 离线也推进）；跨机依赖需要某个 controller 在线才推进。
- **本地状态** `~/.local/state/gpu-turbo/`：`outbox/`（完整请求）、`cache/fleet.json`（各机最近快照）、`sessions/<sid>.json`（见附录 A.3）。这些文件只由 controller 代码在文件锁下读写，hook 不直接碰。
- **会话身份**：`GPU_TURBO_SESSION` → `CODEX_THREAD_ID` → `ANTIGRAVITY_CONVERSATION_ID` → `CLAUDE_CODE_SESSION_ID` → `<agent>-<cwd 哈希>`（内层宿主优先：从 Claude Code 里派 `codex exec` 时两个变量同时存在，应记到 Codex 的会话上）。项目名：档案里的 `project` → git 顶层目录名。

### 9.4 CLI（`gtb`，全名 `gpu-turbo`）

```
gtb status [host…] [--json]          每卡租户表 + CPU/内存 + 队列
gtb capacity [--json]                本项目现在还能用的空槽 + 排队任务的 blocked_reason
gtb submit [opts] [--array A-B] [-f jobs.jsonl] [--after ID,…] -- <cmd>     入队后立即返回，打印 id
gtb run    [opts] -- <cmd>           submit + 等到结束 + 跟日志
gtb reserve [opts]                   预留型任务
gtb exec <job> [--detach] -- <cmd>   在已授予的预留里起命令；默认跟随到命令结束并透传退出码，--detach 立即返回
gtb wait [<id|group>…] [--for started|finished] [--timeout D]
                                     不带 id：会话级，出现任何需要 agent 处理的事就返回
gtb ps [--all] [--history [N]] [--project P] / gtb info <id> / gtb logs <id> [-f] [--tail N]
                                     ps 默认只列本项目的非终态任务；--all 列全部项目；--history 附带最近 N（默认 20）个终态任务
gtb cancel <id|group>… / gtb release <id>
gtb idle --ack                       本会话声明“没有更多可交的活”：在它下次 submit 之前不再推空槽
gtb report [--since 7d] [--by project|host|gpu]
gtb sync [host…] / gtb pump
gtb fleet init | deploy | doctor | autostart on|off | pump-agent on|off | uninstall
gtb events [--all]                   打印本会话未展示的、需要处理的事件；没有时重印最近一批；--all 含 queued / granted / started 等全部事件
gtb hook --host claude|codex|agy <event>     各平台 hook 的统一入口（读 stdin JSON）
gtb install [--agent claude|codex|agy|all] [--apply]   写本地启动脚本，默认只打印插件安装命令
```

资源选项包括 `-H/--host a,b`、`--gpus N|MIN-MAX`、`--vram 20G | --fixed-vram 20G`、`--exclusive`、`--light`、`--no-mps`、`--cpus N | --fixed-cpus N`、`--mem 32G | --fixed-mem 32G`、`--tag fp8`、`--priority low|normal|high`、`--name`、`--project`、`--cwd`、`--env K=V`、`--time-limit D`、`--idle-timeout D`、`--retries-oom N` 和 `--sync`。

数组里 `{i}` 展开为下标。`-f jobs.jsonl` 每行一个 JSON 对象。键用下划线形式的选项名，如 `fixed_mem`，值可按命令行写成字符串。命令放在 `command`。提交和运行时缺少命令或命令全为空白均返回 2，只有 `reserve` 创建交互预留。

退出码：0 成功；2 用法错误；`run` 与单任务 `wait --for finished` 透传任务退出码；120 cancelled；121 lost；122 timeout；123 oom（重试耗尽）；124 wait 超时；125 传输错误或宿主机拒绝（投递结果未知时也是 125，并提示“已记入 outbox，不要重新提交”）；70 gtb 自身的未预料错误（只打一行 `gtb: internal error: …` 加日志路径与 `next: gtb fleet doctor`，不向 agent 打 traceback）；126 请求不可能被任何机器满足。

输出约定：人读文本；`--json` 时 stdout 只有一个 JSON 对象，空槽信息放在它的 `idle` 字段里（附录 A.2）。文本模式下，本项目有可用空槽时，这些命令的输出末尾加一行空槽提示（IDLE 行）：`submit`、`run`、`reserve`、`status`、`capacity`、`wait`、`events`、`ps`、`cancel`、`release`；`logs`、`info`、`report`、`sync`、`pump`、`idle`、`fleet`、`hook`、`install` 不加、也不为它做任何探测。提示只用 60 s 内的本地缓存；过期时只刷新“本项目已建档或本会话用过的、已部署的机器”，并行、总预算 3 s。“未建档机器 …”一行只出现在 `capacity`、`status` 和空槽提醒里。针对单个任务的命令（`logs`、`info`、`wait <id>`、`cancel <id>`）只联系该任务所在的机器。

事件的呈现：默认只呈现、也只因这些事件唤醒——任务到达终态、被重排（requeued）、reserve 获批、lease 即将到期 / 已到期、`job.idle`、`gpu.overcommit`、空槽；batch 任务的 queued / granted / started / moved 只推进游标。终态用各自的词（FINISHED / FAILED / OOM / LOST / TIMEOUT / CANCELLED），失败类下一行给 `next: gtb logs <id> --tail 100`。显存建议 = 每卡最高峰值 ×1.15 + 512 MiB 向上取整到 1G；它比预留小 2G 及以上、或任务未声明显存且已有峰值时，下一行给 `hint: next time pass --vram <N>G`。没有值的字段不打印。`gtb submit` 每个任务一行（`<id>  <host 或 held/undelivered>  <state>  <name>`，数组超过 8 个时折叠），本会话没有存活的 waiter 时提示相应宿主的等待方式。

会话级 `gtb wait`：启动时在会话文件里登记 `waiter`（pid、起始时间、心跳），已有存活的 waiter 就立刻以 0 退出，第一行写明 `gtb: waiter already running — nothing to do`；退出（含收到 SIGTERM）时清除登记。waiter 是否存活按心跳判断（心跳超过 90 s 没更新即视为已死）。默认超时 25 min，超时无事以 124 退出（skill 规定 124 就直接重启它）；带 `--notify codex` 时不设默认超时（Codex 不会因后台命令退出而被唤醒，超时退出等于 waiter 悄悄消失）。输出的第一行是一句摘要（如 `gtb: 2 events (j-12 finished; idle: l40 GPU0,1). Details below / gtb events`），随后是完整事件；每一批同时追加到会话文件的“未展示”队列（Claude Code 的后台任务通知不带 stdout）。`gtb events` 打印全部未展示的批次并标为已展示；没有未展示的就写 `no unread events` 并重印最近一批、标明 `(already shown)`。任何路径（wait、hook、events）取到的事件都先进这个队列再推进游标，所以不会被后到的事件覆盖。hook 注入给 agent 的那一批（`pending_events`）在同一次写入里标为已展示——agent 已经在上下文里看到它，`gtb events` 不再把它当未读重印。同理，本会话在前台已经看到结果的事不再作为事件叫醒它：`gtb run` / `gtb wait <id>` 跟随到结束的任务、本会话自己 `cancel` / `release` 的任务，其终态事件直接标为已展示。长轮询返回的事件都不需要处理时立即重新长轮询，不等下一个 30 s 周期。`--notify codex`：有事件时另外执行 `codex queue --thread "$CODEX_THREAD_ID" --message "[gpu-turbo 自动通知，不是用户消息] <摘要>；运行 gtb events 查看"`（Codex 的空闲会话不会被后台命令唤醒）。返回条件：本会话的任务结束 / 失败 / 被重排，预留获批或即将到期，或者出现了**上次没报过的**本项目可用空槽（按空槽签名去重，另有 30 min 冷却；会话 ack 过则不报）。返回前推进本会话的事件游标。持续存在的同一批空槽不会让它反复立即返回。

例：

```
GRANTED j-3k9x2m7qab host=l40 gpus=1 CUDA_VISIBLE_DEVICES=1 vram=40000MiB claim_by=18:02:11
  next: gtb exec j-3k9x2m7qab -- <command>     (or: gtb release j-3k9x2m7qab)
FINISHED j-7a1b2c3def (train-s3) status=succeeded exit=0 host=3090 gpu=6 runtime=41m reserved=24.0G peak=17.2G
  hint: next time pass --vram 21G
FAILED j-8v22et45g6 (eval-s1) status=failed exit=17 host=4090x2 runtime=12s
  next: gtb logs j-8v22et45g6 --tail 100
IDLE for project demo-proj: v100x4 GPU0,1,2,3 31.2G · 4090x2 GPU1 23.3G · 3090 GPU1 21.5G shared — gtb submit / gtb idle --ack
```

### 9.5 事件

`{"id": 812, "ts": …, "host": "l40", "kind": "job.finished", "job": "j-…", "group": "g-…", "project": "…", "session": "…", "data": {…}}`

宿主机产生：`job.queued / job.granted / job.started / job.finished / job.requeued / job.cancelled / job.idle / job.moved / lease.expiring / lease.expired / gpu.overcommit / host.probe_failed / mps.unavailable`。“空槽”不是宿主机事件，由 controller 从各机快照合成。`mps.unavailable` 只记录（任务已经改用普通方式启动），不唤醒 agent。

## 10. 多宿主包装

### 10.1 仓库布局与目录归属

```
.claude-plugin/marketplace.json            Claude Code 目录型 marketplace → plugins/gpu-turbo
.agents/plugins/marketplace.json           Codex marketplace → plugins/gpu-turbo
plugins/gpu-turbo/
  .claude-plugin/plugin.json   .codex-plugin/plugin.json
  bin/gtb  bin/gpu-turbo                   启动器（`python3 -I -B -S`，只把 ../src 插到 sys.path 最前；不受当前目录里同名模块影响）
  src/gpu_turbo/
    kernel/  node/  controller/  cli.py    ← 后端（Astra）
    agent_hooks.py                         ← gtb hook 的实现（插件层）
  skills/gpu-turbo/SKILL.md                三家共用
  commands/{status,queue,doctor}.md
  hooks/hooks.json                         Claude Code；全部转调 gtb hook <event>
  .codex-plugin/plugin.json  plugin.json + hooks.json（Antigravity）  rules/AGENTS.md    各平台的清单、hook 配置、规则片段
tests/{kernel,node,e2e,hooks}/   tools/build_pyz.py   docs/
```

### 10.2 通知通道（三家实测结果见附录 B）

| | Claude Code | Codex | Antigravity |
|---|---|---|---|
| 主通道 | 后台 Bash 跑 `gtb wait`（空闲会话会被唤醒；通知不带 stdout → 运行 `gtb events`） | 在当前回合跑 `gtb wait`，用 `write_stdin` 继续等同一个进程 | 后台 run_command 跑 `gtb wait`（会唤醒，通知带 stdout） |
| 兜底 | Stop 的 `asyncRewake` hook 充当 waiter | — | — |
| 会话 id | `CLAUDE_CODE_SESSION_ID` | `CODEX_THREAD_ID`（hook 里取 stdin 的 `session_id`） | `ANTIGRAVITY_CONVERSATION_ID` |
| hook 配置 | `hooks/hooks.json`，命令写 `"${CLAUDE_PLUGIN_ROOT}/bin/gtb" hook --host claude <Event>` | `.codex-plugin/plugin.json` 内联（必须内联，否则 Codex 会去加载 Claude 的 `hooks/hooks.json`），命令写 `"${PLUGIN_ROOT}/bin/gtb" hook --host codex <Event>` | 插件根目录 `hooks.json`，命令写 `sh ./bin/gtb hook --host agy <Event>`（不依赖可执行位）；不注册 PreToolUse（agy 的 PreToolUse 只能做权限决定，无法注入提示），该规则放在 `rules/AGENTS.md` |

hook 的行为（三家同一套逻辑，输入输出格式由 `--host` 适配）：

- **SessionStart**：本项目有任务时注入两三行摘要。
- **UserPromptSubmit**（agy 是 PreInvocation）：投递本会话未读事件（游标保证只投一次）。
- **Stop**（同步）：有已授予未认领的预留 → 拦一次；本会话有活跃任务却没有存活的 waiter → 拦一次，要求起后台 `gtb wait`；本会话用过 gtb、没有 ack、且本项目有上次没报过的空槽 → 拦一次，推空槽清单。遵守各家的防循环字段。
- **StopWaiter**（仅 Claude，`async` + `asyncRewake`，timeout 86400）：会话文件里已有存活 waiter 就立刻 exit 0；否则登记自己并阻塞在 `wait_actionable`，有事件时往 stderr 写摘要并 exit 2。
- **PreToolUse**（shell 类工具）：命令像是绕过 gtb 直接在 fleet 机器上起 GPU 任务时注入一句提示，不拦。没有意见时**不输出任何内容**（agy 把 `{}` 当拒绝）。

“是否已有 waiter”只看会话文件里的登记（Claude 的 code mode 下 hook 输入里没有后台任务的命令行，另两家根本没有任务列表）。

### 10.3 Skill 的规则

所有 GPU / 重 CPU 活都走 gtb，不要自己看 nvidia-smi 挑卡；独立任务一次全交，流水线用 `--after`；能估显存就给 `--vram`，估不了就不给；只在确实需要时 `--exclusive`；不要自己设 priority；提交后保持一个后台 `gtb wait`（各家的起法见 §10.2）；它返回后运行 `gtb events`，先处理事件，再把空槽填上或 `gtb idle --ack`；新机器配好环境后登记进 `.gpu-turbo.json`。

## 11. 场景表（评审与验收共用）

| # | 场景 | 期望 |
|---|---|---|
| S1 | 两个会话同时向同一台机器各提交 20G，只有一张卡有 24G | 一个授予，另一个排队 |
| S2 | 授予后任务还没占上显存，外部进程抢先占了 | 受害任务 OOM → 重排并避开 ext 卡 |
| S3 | daemon 在“lease 已提交、supervisor 未起”时被杀 | 重启后补起，只起一份 |
| S3b | supervisor 已 exec 命令后被 SIGKILL，daemon 随后重启 | 不补起；进程在则 orphaned，否则 lost |
| S4 | 机器重启 | 运行中任务 lost，lease 清空，队列保留；装了 autostart 时 daemon 自行恢复 |
| S5 | Mac 离线一晚 | 已入队任务照常启动、回收，依赖链照常推进；回来后事件齐全 |
| S6 | 预留已授予，等待进程死了、会话结束了 | claim_ttl 到期收回给下一个；认领与到期并发时只有一个生效 |
| S7 | 任务超出预留显存持续增长 | 临时提高自动预留，峰值稳定后弹性任务可再释放。超卖时关闭共卡并通知 |
| S7b | 瘦身后邻居进卡，随后首次 eval 尖峰 | 有任务 OOM → 重排；尖峰方的预留和同画像任务被抬高，该卡不再接新任务 |
| S8 | 整卡任务排在不断到来的小任务后面；另一个低份额项目持续提交短任务 | starvation_after 后成为饥饿任务，排空卡不被任何人回填，最终启动 |
| S9 | 项目 A 提交 100 元素数组，随后项目 B 提交 1 个；只有一个槽轮流空出 | B 在下一个空槽启动；之后 A、B 轮转 |
| S10 | floating 任务排在 3090，l40 先空出来 | 搬到 l40 启动 |
| S10b | 两个 controller 同时泵；一个刚 migrate_out，submit 还在路上 | 另一个只会向同一目标补交；最终只有一份 |
| S10c | 任务搬到 B 后未授予，A 又先空出来；或 A→B 尚未确认时又发起 B→A | 可再搬回 A（又一个新 id），不丢、不重复 |
| S11 | cancel 运行中的任务；任务里起过 tmux server 和后台子进程 | 只有该 run 的子孙被杀；同账号其他进程毫发无损 |
| S12 | exec / submit / cancel 的响应丢失，客户端重试 | 效果只发生一次 |
| S13 | l40 GPU3；3090 的 2 张保留空卡；高优先级任务 | GPU3 永不授予；保留卡只在超过耐心值后才用，优先级不能绕过 |
| S14 | nvidia-smi 超时；某一行是 [N/A]；一张卡掉线 | 只停受影响卡的授予；CPU 任务照常；不崩溃 |
| S15 | submit 的 ssh 在响应返回前断开 | 重试只发往同一台机器，只有一个任务 |
| S16 | 卡空出，本项目队列为空，会话处于空闲 | 后台 gtb wait 返回空槽清单并唤醒会话 |
| S16b | 有空槽，但本项目排队的任务都放不进去 | 推送带 blocked_reason |
| S17 | 未声明显存且无画像的任务 | 先占一张卡的全部可用显存，稳定后瘦身，第二个任务进同一张卡；跑完后画像生效 |
| S18 | 纯 CPU 任务 | 按核数 / 内存排队，看不到 GPU |
| S19 | --gpus 1-4，当下只有 2 张可用 | 以 2 张启动，环境变量如实反映 |
| S20 | 训练 --after 评测；训练失败 | 评测 cancelled(dep_failed)；训练成功则评测自动入队 |
| S21 | 机器重启后任务的 cwd（在 /dev/shm）不存在 | run failed，原因写明，不重试 |

## 12. 测试策略

- **kernel**：纯函数单测 + 确定性模拟器（假时钟、脚本化的外部占用与任务行为）。带种子的随机场景断言 I2 / I5 / I9 与活性。解析器用 5 台机器的真实探测输出做 fixture。
- **node**：Linux 上用假 `nvidia-smi`（读状态文件的脚本）+ 独立 `GPU_TURBO_HOME` 跑真 daemon / supervisor / rpc，覆盖 S1、S3、S3b、S6、S11、S12、S14、S20。必须在 v100x4 的 Python 3.8 上通过。
- **e2e（真卡）**：只在 4090x2 和 v100x4 上；用 ctypes 调 `libcuda.so.1` 的零依赖占显存脚本；覆盖 S1、S10、S16、S17、S19。3090 / l40 / 4090x4 只做只读探测。
- **包装**：`claude --plugin-dir` 起真实会话，验证“排在占卡任务后面 → 释放 → 会话被唤醒并起任务”。
- 测试只覆盖不变量和场景表，不为显然的分支堆用例。

## 13. 里程碑

1. **M1 kernel**：模型、可用量、选卡、排序、状态机、解析器、模拟器及测试。
2. **M2 node**：SQLite 存储、daemon、supervisor、rpc、假 nvidia-smi 集成测试。
3. **M3 controller**：CLI、ssh 传输、部署、fleet / 项目档案、落位、outbox、wait、附录 A 的 API、单机真卡 e2e。
4. **M3b 搬迁**：migrate 两个 verb、pump 的前滚与搬迁、S10 / S10b / S10c。
5. **M4 包装**：skill 与各平台清单可先行；hooks（`agent_hooks.py`）在附录 A 冻结后开工。
6. **审查与修复**。

## 14. 已知限制（接受，不处理）

- 任务用空环境 exec 子进程，同时 supervisor 又被杀：遗留进程认不出来，任务记 lost、lease 释放。它占的显存仍体现在 `memory.free` 里，不会导致超排。
- 同一台机器上另一个 unix 账号也跑 gpu-turbo：互相视为外部，授予窗口不协调。
- supervisor 被杀后 run 的退出码拿不到（记 lost）。
- 每卡 MPS（§8.5）：只覆盖单卡任务；同卡有别的任务在算时，MPS 任务的利用率按整卡计，不会被判为空转（`job.idle`、`idle_timeout_s` 只在整卡空闲时对它们生效）；显存上限只对声明了 `--vram` 的任务生效，且按启动时的预留固定；MPS 客户端崩在硬件级错误上时可能波及同卡的其他 MPS 客户端（device-side assert 实测只影响自己）；gtb 自己结束任务时先 `terminate_client` 再发信号，不再因取消波及他人（§8.5），但任务进程被 gtb 以外的人或 OOM killer 直接杀掉时仍可能波及。

## 附录 A：后端与包装层之间的契约

### A.1 `rpc status` 的结果

下例节选一张卡和部分任务，主机内存单位为 MiB。出现 `mem.pause_reason` 时，查看系统可用内存、内存压力或近期 OOM。排队原因另见任务的 `blocked_reason`。

```json
{
  "host": "l40", "ts": 1796462400.0, "boot_id": "…", "version": "0.2.25", "daemon_alive": true,
  "policy": {"cpu_reserve": 2, "mem_reserve_mib": 8192, "clean_threshold_mib": 1536, "vram_margin_mib": 512},
  "gpus": [{
    "index": 0, "uuid": "GPU-…", "name": "NVIDIA L40",
    "total_mib": 49140, "used_mib": 18177, "free_mib": 30335, "util": 77,
    "healthy": true, "allowed": true, "class": "own", "mps": false,
    "external_mib": 777, "sched_free_mib": 27223, "drain_job": null,
    "external": [{"pid": 782350, "user": "qj", "used_mib": 536}],
    "leases": [{"job": "j-active", "run": "r-…", "project": "…", "session": "…", "name": "…",
                "reserved_mib": 20000, "observed_mib": 17400, "peak_mib": 17650, "util": 96,
                "exclusive": false, "elastic": false, "mps": false, "granted_at": 1796460000.0}]
  }],
  "cpu": {"ncores": 128, "busy": 28.0, "busy_ema": 27.3, "reserved_unused": 2.0, "elastic_unused": 12.5, "free": 96.0},
  "mem": {"total_mib": 386582, "available_mib": 137793, "free_mib": 89534, "managed_mib": 80000,
          "reserved_unused_mib": 9601, "elastic_unused_mib": 16384, "headroom_mib": 38658,
          "committed_mib": 96384, "commit_limit_mib": 347924, "large_job_mib": 32768, "large_starting": false},
  "jobs": [{"id": "j-queued", "prev": null, "state": "queued", "kind": "batch", "project": "…", "session": "…",
            "group": null, "name": "…", "priority": 50, "enqueued_at": 1796462000.0,
            "starving": false, "pinned": false, "blocked_reason": "need 40000 MiB on 1 GPU; best is GPU2 with 4198",
            "res": {"…": "同 §5.1"}, "gpus": [], "hosts": ["3090", "l40"]}]
}
```

`jobs` 只含非终态任务。结果里另有 `profiles`（画像表）和 `last_grant_at`（各项目最近一次被授予的时间），使 controller 用 `kernel.schedule(status, status, status["policy"], now)` 能复现 daemon 的决定；任务条目同时带 kernel 需要的 `profile / skipped_since / retry_gpu_uuid / after / tags / claim_ttl_s / retries_oom` 等字段。

### A.2 空槽（`gtb capacity --json`；其他命令 `--json` 输出里的 `idle` 字段）

CPU 空槽要求至少 1 个可排核且 `mem.free_mib > 0`。空槽提示只使用 60 秒内成功刷新的主机。控制端按请求发起时间处理乱序回复。失联、刷新超时或取消后可以保留任务位置用来恢复查询，旧容量不会触发空闲通知。

```json
{
  "project": "demo-proj", "ts": 1796462400.0,
  "slots": [{"host": "v100x4", "gpu": 0, "class": "clean", "free_mib": 31978, "profiled": true}],
  "cpu": [{"host": "3090", "free_cpus": 96, "free_mem_mib": 300000, "profiled": true}],
  "unprofiled_hosts": ["4090x4"],
  "queued": [{"id": "j-…", "host": "l40", "blocked_reason": "…"}],
  "signature": "…"
}
```

空槽 = 用 kernel 判定“一个声明 `slot_min_mib`（fleet 默认 4096）显存的普通单卡任务现在会被授予到这张卡”的卡（已遵守保留名额与策略）；只剩几百 MiB 的卡不算空槽。`signature` 是 `slots` 中**已建档**（`profiled: true`）的 (host, gpu) 集合的哈希；未建档机器上的变化不改变签名。项目没有档案时，以本会话提交过任务的机器为准。文本输出末尾的空槽提示、会话级 wait、Stop hook 三处都用同一个函数判定“有没有该报的空槽”。

### A.3 会话文件 `sessions/<sid>.json`

```json
{"session": "…", "agent": "claude-code", "project": "demo-proj", "cwd": "/…", "last_used": 1796462400.0,
 "jobs": ["j-…"], "submitted_hosts": {"demo-proj": ["l40"]}, "cursors": {"l40": 812, "@controller": 3},
 "unread": [[{"…": "一批原始事件"}]],
 "idle_sig_reported": "…", "idle_reported_at": 0, "idle_acked": false, "stop_nudged_at": 0,
 "stop_nudged": {"grant": "…", "waiter": "…", "idle": "…"},
 "waiter": {"pid": 4242, "kind": "wait", "started_at": 0, "heartbeat": 0}, "last_batch": []}
```

### A.4 hook 入口与它能用的 API

`gtb hook --host <claude|codex|agy> <event>`：stdin 是宿主平台的 hook JSON，stdout 是该平台要求的 JSON。CLI 把它转给 `gpu_turbo.agent_hooks.main(argv) -> int`，把 `gtb install` 转给 `gpu_turbo.install.main(argv) -> int`。`agent_hooks.py`只通过 `gpu_turbo.controller.api` 的下列函数拿数据，不自己 ssh、不直接读写状态文件：

```python
session_brief(session, project) -> str            # 两三行摘要；本项目没有任务时为空串
pending_events(session) -> list                   # 新读到且需要处理的事件（§9.5 的 dict）；调用即推进游标并把这一批标为已展示
capacity(project, session=None, hosts=None) -> dict   # A.2
stop_idle(session, project) -> dict | None        # Stop hook 本次该提醒的空槽（已过 ack、签名去重、30 min 冷却）；没有则 None
unclaimed_grants(session) -> list                 # 已授予未认领的 reserve（id、host、gpus、claim_by）
has_active_jobs(session) -> bool
wait_actionable(session, project, timeout_s) -> list   # 阻塞到有事可做；返回事件，空槽以 {"kind": "capacity.idle", "data": A.2} 表示
register_waiter(session, kind) -> bool            # kind: "wait" | "stop-hook"。已有存活 waiter 返回 False；
                                                  # 例外："wait" 可以接管存活的 "stop-hook"（后者下次心跳发现被接管即退出 0）
clear_waiter(session) -> None
has_live_waiter(session) -> bool
session_state(session) -> dict                    # A.3 的只读副本
mark_stop_nudged(session, kind, key) -> None      # kind: grant | waiter | idle；key 用于“同一件事只拦一次”；idle 同时记为“已报告”的空槽签名
project_of(cwd) -> str                            # §9.3 的项目名规则
fleet_aliases() -> list                           # fleet.json 里全部 ssh 别名（含备用别名）
render(events) -> str                             # 与 gtb wait 相同的人读文本（第一行是摘要）
```

除 `wait_actionable` 外，这些函数只读本地缓存（缓存旧于 60 s 时拉起后台 pump，不等待），必须在 1 s 内返回；`wait_actionable` 可以长时间阻塞。

## 附录 B：各宿主平台事实

实测于 2026-12-05：Claude Code 2.1.337、Codex CLI 0.172.0、Antigravity CLI 1.5.24。完整报告与证据整理在 `docs/PLATFORMS.md`。要点：

| | Claude Code | Codex | Antigravity |
|---|---|---|---|
| 后台命令结束唤醒空闲会话 | 会（code mode 也会），通知不带 stdout | 默认在当前回合等待，终端可显式启用唤醒 | 会，通知带 stdout |
| 插件 `bin/` 在模型 shell 的 PATH 上 | 在；hook 进程里不在 | 未证实 | 工作区插件不在；已安装插件未证实 |
| hook 注入 | `additionalContext` | `additionalContext` | `injectSteps` |
| 拦截停下 | `{"decision":"block"}` | `{"decision":"block"}` | `{"decision":"continue"}` |
| 安装 | `claude plugin marketplace add <仓库>` + `claude plugin install gpu-turbo@gpu-turbo` | `codex plugin marketplace add <仓库>` + `codex plugin add gpu-turbo@gpu-turbo` + `gtb install` | `agy plugin install <仓库>/plugins/gpu-turbo` + `gtb install` |

未验证：Codex 插件自带 hook 与 bin 的实际运行；`asyncRewake` 的 timeout 能否撑满 86400 s 以及连续唤醒 8 次的计数何时清零；Codex / agy 上超长阻塞是否稳定。
