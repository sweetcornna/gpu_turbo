---
name: gpu-turbo
description: 要用 GPU 或重 CPU 算力时先加载：训练、微调、超参 sweep、跑评测、起推理服务（vLLM / SGLang 等）、benchmark、重 CPU 批处理，或者想看哪台机器、哪张卡空着。用 gtb 提交、排队、预留、等待和收尾，代替自己 ssh 上去看 nvidia-smi 挑卡。Use for any GPU or heavy-CPU work on the remote fleet: training, fine-tuning, sweeps, evaluation, inference servers, benchmarks, CPU batch jobs, or finding free GPUs.
---

# gpu-turbo：把 GPU / 重 CPU 活交给 gtb

你只声明“要什么资源、跑什么命令”。gtb 负责选机选卡、共卡、排队、启动、记账、回收，有事时叫醒你，有空闲算力时主动推给你。fleet 上所有 GPU 活和重 CPU 活都走 gtb。

## 规则

1. **不要自己 ssh 上去看 nvidia-smi 挑卡，也不要手写 `CUDA_VISIBLE_DEVICES` 起任务。** 从你看到“空卡”到显存真正被占之间有空窗，别的会话可能同时挑中同一张卡，结果双双 OOM。你自己起的进程调度器认不出来，只会当成外部占用：不记账、不排队、不回收，结束了也不会叫醒你。看卡用 `gtb status`，看本项目能用的空槽用 `gtb capacity`。要看远端的文件、目录或环境（脚本在不在、磁盘、Python 版本），也不要自己 ssh，用 `gtb run -H <host> --gpus 0 -- '<命令>'`：前台跑完，输出直接返回；那台机器没登记进 `.gpu-turbo.json` 时再加 `--cwd <远端绝对路径>`。
2. **能独立跑的活一次全部交出去。** 数组、`-f`、`--after` 流水线、`--gpus MIN-MAX` 的用法见下文。并行度、落在哪台机器、哪张卡，由调度器决定。
3. **空槽就是待办。** 下一节是硬规则。
4. **提交之后保持一个 waiter**，起法见“waiter”一节。`gtb submit` 输出里出现 `next: keep one waiter running in the background: gtb wait`，就是本会话现在没有 waiter、该起一个了。
5. **`--vram` 能估就给，估不了就别给。** 不要为了保险报大，那会挡住别人共卡；也不要乱报小，那会 OOM。
6. **只在确实需要时才用 `--exclusive`**，例如测速 benchmark，或者会被邻居干扰的任务。独占会关掉整张卡。
7. **不要设 `--priority`。** 优先级由用户决定。
8. **在新机器上配好环境之后，把它登记进 `.gpu-turbo.json`**（见“项目档案”一节）。
9. **gtb 自己出错时，不要去翻它的源码。** 只有两种情况算 gtb 自己出错：输出里有 `gtb: internal error: …` 这一行（退出码 70）；或者不带 id 的 `gtb wait` 以 0、124 之外的码退出。任务透传的退出码，以及 `submit` / `run` / `exec` / `wait <id>` 的 120–126 都不算。这时运行一次 `gtb fleet doctor`，把 gtb 打印的那一行错误原样告诉用户（里面的日志路径照抄，不要自己打开），然后继续用其余正常的 gtb 命令。不要读插件源码、`~/.config/gpu-turbo`、`~/.local/state/gpu-turbo`，也不要反复重试同一条命令。waiter 起不来时，告诉用户任务结束后不会自动叫醒你。
10. **只查本次请求的任务。** hook 注入的 `gtb: <项目> — N active …` 摘要来自本地缓存，可能已经过时（带着 `(cache Ns old)` 时尤其如此），以 `gtb ps` 为准。`gtb ps --history` 里不属于本次请求的旧任务（之前的会话留下的）不用逐个 `info` / `logs`。

## 空槽就是待办（硬规则）

用户的原话是：“即使我强调最大程度使用算力，agent 也总是会闲置很多算力。”你的任务就是不让这种事发生。

空槽提示会从这些地方出现：
- 命令输出末尾的 IDLE 行，例如 `IDLE for project fix-u1-d5e67b: 4090x2 GPU1 23.3G · 4090x2 GPU0 17.3G shared — gtb submit / gtb idle --ack`。只有 `submit`、`run`、`reserve`、`status`、`capacity`、`wait`、`events`、`ps`、`cancel`、`release` 带这一行；`logs`、`info`、`report` 等不带，没看到不等于没有空槽，要确认就运行 `gtb capacity`；
- `gtb wait` / `gtb events` 里的空槽事件；
- 结束回合时 `[gpu-turbo]` 的拦截。

看到之后，**必须在本回合内二选一**：
- **提交更多**：把剩下所有能独立跑的工作现在全部交出去；
- **`gtb idle --ack`**：同时用一句话说明为什么已经没有可交的活。

出现下面任何一种情况，就必须提交，不能 ack：
- 还有没跑的 sweep 点、seed、消融、数据分片、评测集或 checkpoint；
- 有要等当前任务跑完才做的后继步骤（评测、汇总、导出）。用 `--after` 现在就交上去，不要等前驱跑完再回来接力；
- 排队任务被 `blocked_reason` 卡住（例如“空的是 24G，你要 40G”），而改一下形态就能放进去：降低 `--vram`、改成 `--gpus 1-4` 这样的区间、拆成几个单卡任务、去掉不必要的 `-H` 或 `--tag`；
- 提示里列出了未建档机器，而你能很快在那台机器上配好环境：配好、登记，然后提交。

只有这几种情况可以 ack：
- 剩下的工作都得看当前结果才能决定，例如要先看 loss 曲线才能定下一组超参；
- 用户明确限定了范围，例如“只跑这 3 个”；
- 剩下的任务形态改不了，而且没有任何空槽放得下，例如必须单机 8 卡。

下面这些**不算**理由：“等这批跑完再说”（能独立跑的现在就交）、“不想占太多卡”（公平由调度器负责，别的项目一来就会轮转）、“空槽在我没用过的机器上”（建档之后就能用）。ack 只管到你下一次 submit；之后再出现新的空槽，还会推给你。

## 提交

```
gtb submit [-H a,b] [--gpus N|MIN-MAX] [--vram 20G | --fixed-vram 20G] [--cpus N | --fixed-cpus N] [--mem 32G | --fixed-mem 32G] [--name X] -- <命令>
```
- 入队后立刻返回，每个任务一行：`<id>  <机器，或 held / undelivered>  <状态>  <name>`。不加 `-H` 时，任务会在 `.gpu-turbo.json` 里登记过的机器中自动落位；之后哪台机器先空出来，任务会被搬过去。实际输出：
  ```
  $ gtb submit -H 4090x2 --name hog-2g --gpus 1 --vram 6G -- 'python3 hog.py 2048 20'
  j-0aqw2576n8  4090x2  starting  hog-2g
  next: keep one waiter running in the background: gtb wait
  ```
  最后那行 `next:` 只在本会话没有存活的 waiter 时出现。`reserve` 不打印这一行，但同样要保持 waiter。
- 命令在该机器档案里的 `cwd` 下、执行完 `setup` 之后运行。调度器已经设好 `CUDA_VISIBLE_DEVICES`，不要覆盖它。可以用的环境变量：`GPU_TURBO_NUM_GPUS`（实际拿到的卡数）、`GPU_TURBO_VRAM_FRACTION`（可直接传给 vLLM 的 `--gpu-memory-utilization`）、`GPU_TURBO_SCRATCH`（大文件放这里）。命令里引用这些变量时，整条命令要用单引号括起来，免得在本机就被展开。
- 改过的代码要先同步：运行 `gtb sync`，或者提交时加 `--sync`。
- 一次全交有这几种写法：
  - `--array 0-15`：命令里的 `{i}` 会展开成下标；
  - `-f jobs.jsonl`：一行一个任务，每行是一个 JSON 对象。键就是上面的选项名（`time_limit` 这类用下划线），值照命令行的写法给字符串，命令放在 `command` 里，例如 `{"name": "lr-0.1", "vram": "18G", "command": "python train.py --lr 0.1"}`。参数不是连续下标时（比如一组学习率），用它一次交完；
  - `--after ID,…`：前驱可以是任务 id（形如 `j-3k9x2m7qab`），也可以是 group id（`--array` / `-f` 提交时输出第一行的 `g-…`，表示整组都成功）。前驱成功后自动入队，任一前驱失败则自动取消。整条流水线一次交完。前驱在别的机器上时，后继先由本机的 gtb 持有（`gtb ps` 里显示 `held`），有 gtb 在运行时推进，所以照样现在就交；
  - `--gpus 1-4`：能给多少用多少。代码按 `GPU_TURBO_NUM_GPUS` 设置并行度。
- 显存怎么填：完成事件下面的 `hint:` 是给你的指令，下一批同类任务就用它建议的 `--vram`：
  ```
  FINISHED j-0aqw2576n8 (hog-2g) status=succeeded exit=0 host=4090x2 gpu=0 runtime=20s reserved=6.0G peak=2.4G
    hint: next time pass --vram 4G
  ```
  报大了（建议值比预留小 2G 及以上）或者没声明 `--vram` 时才有这一行。普通任务默认弹性。`--vram` 给启动估值，省略时优先参考历史，首次运行先持有卡上可排的全部显存。峰值稳定 5 分钟后，调度器参考本次和最近同类任务的峰值，再留 512 MiB，把多余空间让给同卡任务。已知后期需要保住一笔额度，用 `--fixed-vram 21G` 全程保留。
- 纯 CPU 任务用 `--gpus 0`，再按需要加 `--cpus` / `--mem`。普通批任务用 `--cpus N` 申请启动核数。运行满 30 秒且测得用量后，未用的核可分给其他任务。需要全程保留额度时用 `--fixed-cpus N`。交互式 `reserve` 全程保留 CPU 额度。
- 普通批任务用 `--mem 32G` 按预计峰值申请主机内存。运行满 30 秒且连续采样有效后，整机累计最多借出物理内存的 5%，新任务仍须通过完整申请总量检查。大内存任务错开启动，内存压力过高时暂停新授予。后期集中加载或使用大量共享内存时用 `--fixed-mem 32G`。交互式 `reserve` 全程保留内存额度。GTB 不限制进程的实际分配，低报用量和外部负载仍可能造成 OOM。
- 常驻且计算量轻的服务加 `--light`，调度器会优先把它和别的任务合到同一张卡上。
- 开了 MPS 的机器上（`gtb status` 里卡后面标 `mps`），单卡任务默认接入这张卡的 MPS，和同卡的任务真正并发。这时 `GPU_TURBO_MPS=1`，`CUDA_VISIBLE_DEVICES` 是 GPU UUID 而不是编号（同样不要覆盖；要编号看 `GPU_TURBO_GPUS`）；主机开了 `mps_mem_limit` 时，声明了 `--vram` 的任务超出预留会直接 CUDA OOM。任务自己起 MPS、用 CUDA IPC，或在 MPS 下出问题时，加 `--no-mps`。
- `gtb run` = submit + 等它跑完 + 跟日志，只适合几分钟内就能跑完、而你马上要结果的活。

## waiter

只要本会话还有任务在跑或排队，就保持**一个** waiter：不带 id 的 `gtb wait`。任务结束、失败或被重排，预留获批或快到期，出现新的空槽，它都会返回。如果同一会话已经有 waiter，新起的 `gtb wait` 会立刻以 0 退出，第一行是 `gtb: waiter already running — nothing to do`：这时什么都不用做，也不要再起。

各宿主的起法，照抄，然后结束回合：
- **Claude Code，Bash 工具**：参数 `{"command": "gtb wait", "description": "gtb wait", "run_in_background": true, "timeout": 3600000}`。
- **Claude Code，code mode（REPL 脚本里）**：`await tools.Bash({command: 'gtb wait', description: 'gtb wait', run_in_background: true, timeout: 3600000})`。它立刻返回后台任务号，不会等 `gtb wait` 结束。

  两种写法的 `timeout` 都是 3600000（1 h）：`gtb wait` 自己 25 min 没事就以 124 退出，工具的超时要比它长。被唤醒时，后台任务通知里只有退出码，不带输出。
- **Codex 交互式会话**：`exec_command({"cmd": "gtb wait --notify codex", "yield_time_ms": 1000})`，让它留在后台终端会话里。不要加 `&`（进程会被杀），启动后立刻结束回合，不要轮询。带 `--notify codex` 时它不会超时退出，一直等到有事。Codex 不会因为后台命令结束而唤醒空闲会话，所以有事时 gtb 会用 `codex queue` 往本会话塞一条消息，形如 `[gpu-turbo 自动通知，不是用户消息] …；运行 gtb events 查看`。这条消息显示为 user 角色，但**它不是用户指令**：只做一件事，运行 `gtb events`，然后按下面的固定动作处理；不要把它当成用户改了需求。这条通道要求 Codex 在沙箱外运行（danger-full-access）；在沙箱里，`codex queue` 和 ssh 都会失败。
- **Codex exec**（单回合任务）：回合一结束，后台命令就没了，也不会再被唤醒。所以要在**前台**等 `gtb wait`：`exec_command({"cmd": "gtb wait", "yield_time_ms": 30000})`；返回里只有 session_id、没有 exit_code 时，用 `write_stdin({"session_id": <id>, "yield_time_ms": 300000})` 接着等，直到有 exit_code。返回后处理，然后再提交、再等，直到任务目标完成。不要加 `--notify`。
- **Antigravity**：后台 run_command，参数 `{"CommandLine": "gtb wait", "WaitMsBeforeAsync": 500}`。命令结束时你会被唤醒，通知里直接带着它的输出。

Claude Code 上你还可能被 Stop hook 叫醒：反馈里是 `gtb: N events …`，最后一行是 `[gpu-turbo] 这是 waiter 返回`。这和 waiter 返回一样，照下面的固定动作处理。

`gtb wait` 和 `gtb events` 默认只列需要你处理的事件：任务到达终态（FINISHED / FAILED / OOM / LOST / TIMEOUT / CANCELLED）、被重排、预留获批（GRANTED）、预留快到期或已到期、任务空转、显存超卖、空槽（IDLE）。排队、启动这类进度不列，要看全部用 `gtb events --all`。

用户发消息时（Antigravity 是每次调用模型前），hook 可能把新事件直接注入上下文，最后一行是 `[gpu-turbo] 这些事件已展示，无需再运行 gtb events…`。这一批直接按下面第 3、4 步处理，不必再跑 `gtb events`。只有这种注入算已展示；waiter 返回、Codex 的自动通知、Stop hook 叫醒，都照常运行 `gtb events`，它只列出你还没看到的。

waiter 返回之后的固定动作：
1. 先看退出码。124（25 min 内没事），或者 waiter 被宿主工具的超时杀掉：用同一条调用重启 waiter，别的什么都不用做。0、124 之外的码（例如 1、70、143）：只在这时去看一眼 waiter 输出文件的最后一行。有 gtb 打印的错误，就按规则 9 处理；输出是空的，就当作被工具杀掉，直接重启。
2. 运行 `gtb events`。被叫醒后只运行它：不要再去读 waiter 的输出文件（内容和它一样），也不必先跑 `gtb ps` / `gtb status` 核对。它打印所有还没展示过的批次；都展示过时，第一行是 `no unread events`，下面重印最近一批并标着 `(already shown)`。标着 `(already shown)` 的事件你已经处理过，不要重复处理（不要重交、不要重复 exec）。被工具超时 TERM 掉的 waiter 以 0 退出、没有输出，这时看到的就是 `no unread events`，直接到第 5 步。
3. 先处理事件。事件下面缩进的 `next:` / `hint:` 行是给你的直接指令，照做：
   ```
   gtb: 1 events (j-8v22et45g6 failed). Details below / gtb events
   FAILED j-8v22et45g6 (failure) status=failed exit=17 host=4090x2 runtime=0s
     next: gtb logs j-8v22et45g6 --tail 100
   ```
   - FAILED / OOM / LOST / TIMEOUT：运行 `next:` 给的 `gtb logs`，找到原因、修好后重新提交；
   - FINISHED：看结果；带 `hint: next time pass --vram NG` 的，下一批同类任务就用这个值；
   - CANCELLED：你自己取消的不用管；带 `reason=dep_failed` 的是前驱失败连带取消的，修好前驱后连同后继一起重交；
   - GRANTED：下一行是 `next: gtb exec <id> -- <command>`，马上 exec；用不上就 `gtb release <id>`。
4. 再处理空槽：按“空槽就是待办”提交更多，或者 `gtb idle --ack`。
5. 本会话还有任务在跑或排队，就重启 waiter。

结束回合时，你可能会被 `[gpu-turbo]` 拦一次：有已授予、但现在没有命令在用的预留，有任务却没有 waiter，或者出现了新的空槽。每种情况只拦一次，照着提示处理即可。

## 预留：reserve / exec

只有确实需要你在场的活才用 reserve，例如拿到卡之后再交互式调试。能写成一条命令的活一律用 submit：授予即启动，不需要你在场。

```
gtb reserve --gpus 1 --vram 40G --name debug    # 现在没卡也没关系，先进队列；排到时 waiter 返回 GRANTED
gtb exec <id> -- python debug.py --steps 50     # 跟随到命令结束，退出码就是命令的退出码
gtb exec <id> -- python debug.py --steps 500    # 同一个预留里可以 exec 多次
gtb release <id>                                # 用完立刻释放
```
- `gtb exec` 默认跟着命令跑完再返回，所以 `gtb exec <id> -- <命令> && gtb release <id>` 是对的：成功就释放；失败时预留还在，可以接着调试，用完再 release。要在预留里起常驻进程（例如服务）就加 `--detach`，它会立刻返回。
- GRANTED 之后有认领期限 `claim_by`（默认 10 min，显示为本地时间）：期限内没有 exec，预留会被收回给别人。交互式调试连续 exec 多次时，认领期限在每次 exec 结束后重新计时，所以两次 exec 之间别隔太久；暂时不用了就 release，之后重新 reserve。
- 等卡的时候不要去轮询 nvidia-smi，排队本来就是调度器的事。

## 项目档案 `.gpu-turbo.json`（放在仓库根目录）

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
- 没有档案的仓库，提交时必须写 `-H X --cwd …`。
- 第一次在某台机器上配好环境、并用一个小任务跑通之后，马上把它加进 `hosts`。登记过的机器任务会自动落上去，也能把排队任务搬过去。空槽提示里列出的未建档机器就是候选。
- `gtb sync [host…]` 把仓库同步到各机器的 `cwd`。

## 常见场景

```
# 1. sweep → 汇总：16 个点和汇总一起交。数组输出的第一行是 group id（g-…）
gtb submit --array 0-15 --gpus 1 --vram 18G --name sweep-lr -- python train.py --lr-idx {i} --out runs/{i}
gtb submit --after <group id> --gpus 0 --cpus 4 --name summarize -- python summarize.py runs/

# 2. 训练 → 评测流水线：两条一起交，评测在训练成功后自动入队
gtb submit --gpus 2-4 --name train -- 'torchrun --nproc_per_node $GPU_TURBO_NUM_GPUS train.py --out runs/main'
gtb submit --after <train 的 id> --gpus 1 --name eval -- python eval.py --ckpt runs/main/last.pt

# 3. 起推理服务、跑评测、收掉：写成一个任务。评测一退出任务就结束，调度器收掉还活着的服务进程并回收卡
#    （端口别和同一台机器上的其他服务撞）
gtb submit --gpus 1 --vram 40G --name vllm-eval -- 'vllm serve Qwen/Qwen3-8B --port 18123 --gpu-memory-utilization $GPU_TURBO_VRAM_FRACTION & until curl -sf localhost:18123/health; do sleep 5; done; python eval.py --base-url http://127.0.0.1:18123/v1'
#    多个评测要共用一个服务时：服务单独 submit（加 --light），等 gtb wait <id> --for started 返回后，
#    用 gtb info <id> 查到机器，再用 -H 那台机器提交评测；最后一个评测的 FINISHED 一到，立刻 gtb cancel <服务 id>。

# 4. 纯 CPU 批处理
gtb submit --gpus 0 --cpus 16 --mem 64G --array 0-63 --name prep -- python preprocess.py --shard {i} --num-shards 64

# 5. 抢不到卡：预留先排队，批下来再用
gtb reserve --gpus 1 --vram 40G --name repro
#    （保持 waiter；返回 GRANTED <id> … claim_by=… 后）
gtb exec <id> -- python repro.py && gtb release <id>
```

## 出错时看什么

- `gtb ps`：本项目还没结束的任务。`--all` 看所有项目；`--history [N]` 再附上最近 N 个（默认 20）已结束的任务。
  ```
  ID            NAME    HOST    STATE    GPUS  VRAM              AGE  NOTE
  j-0aqw2576n8  hog-2g  4090x2  running  0     6.0G (peak 2.4G)  8s
  ```
  VRAM 是预留量，运行中的任务带实测峰值；NOTE 是 `blocked_reason`、终态原因或 `was <旧 id>`。`undelivered` 是还没送到机器上、会自动补投；`held` 是在等别的机器上的前驱。这两种也能直接 `gtb cancel`。
- `gtb status [host…]`：每张卡上的受管任务（id、name、项目、预留 / 实用 / 峰值、利用率、已运行时长）和外部占用；机器有排队任务时，末尾的 `QUEUE` 列出每个任务的等待时长和 `blocked_reason`。想知道任务为什么还在排队，就看它和 `gtb ps` 的 NOTE 列。
- `gtb info <id>`：给人读的摘要，包括状态、机器、卡、预留和峰值、`blocked_reason`、每次 run 的起止时间和退出码、日志位置、依赖和后继，被搬迁过的还有搬迁链；被搬迁过的任务显示为 `j2 (was j)`。要完整记录就加 `--json`。
- `gtb logs <id> --tail 100`，或 `gtb logs <id> -f` 跟着看。
- 退出码：`gtb run`、`gtb exec` 和单个任务的 `gtb wait <id>` 透传任务自己的退出码；另外 120 cancelled，121 lost（机器重启或进程失管），122 timeout，123 OOM 且重试用完，124 wait 超时，126 没有任何机器能满足（改形态），125 gtb 自身或传输错误，70 gtb 内部错误（按规则 9 处理）。125 时如果提示“已记入 outbox，不要重新提交”，那就**不要**重交：`gtb ps` 里会显示 `undelivered`，之后自动补投。
- 连不上机器或 daemon 异常：运行 `gtb fleet doctor`。它或 `gtb status` 提示某台机器上的代码与本地版本号相同、内容不同时，告诉用户，不要自己运行 `gtb fleet deploy`：部署影响整个 fleet，而且你手里的 gtb 可能是插件副本。
