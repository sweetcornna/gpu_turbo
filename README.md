# gpu-turbo

一个轻量的 GPU/CPU 调度器，状态以各台宿主机上的记录为准；外面套了一层 Claude Code / Codex / Antigravity 插件。agent 只需要声明“要什么资源、跑什么命令”，选机选卡、共卡、排队、启动、记账、回收和通知都由 gpu-turbo 负责。它还会**主动**把空闲算力推给 agent：任务结束时叫醒会话，出现空槽时提醒 agent 把剩下的活交上来，结束回合前再拦一次。

它要解决的问题：

- 两个 agent 同时看到“空卡”、同时起任务，结果双双 OOM。gpu-turbo 每台机器只有一个授予者，授予的同时就记账。
- 强调了“最大化用算力”，agent 还是会闲置大量算力：习惯串行、盯着一台机器、整卡独占、等任务时干等、卡空了忘了接着用。gpu-turbo 的做法是一次提交、流水线、跨机落位、默认共卡，再加上主动推送。
- 卡被占着不干活、不知道谁在用哪张卡。gpu-turbo 有认领 TTL、空转事件和逐卡账本（`gtb status` / `gtb report`）。

设计与契约见 [docs/DESIGN.md](docs/DESIGN.md)，三家宿主的实测事实见 [docs/PLATFORMS.md](docs/PLATFORMS.md)。

## 安装

前提：Mac 和各台服务器上都有 python3（3.8 或更高），`~/.ssh/config` 里配好了各台机器的免密别名。

第一步（三家都要做）：**在仓库检出目录里**运行 `gtb install`，在 `~/.local/bin` 放好 `gtb` / `gpu-turbo` 启动脚本（两个都指向这份检出里的 `plugins/gpu-turbo/bin/gtb`），并打印各宿主的安装命令：

```bash
plugins/gpu-turbo/bin/gtb install            # 默认 --agent all；只打印安装命令，不执行
plugins/gpu-turbo/bin/gtb install --agent codex --apply   # 让它代为执行
```

- 如果 `~/.local/bin/gtb` 已经存在、而且不是 `gtb install` 写的，它会报错，不会覆盖。
- 从宿主的插件缓存或安装副本里运行（例如 Claude Code 会话里直接敲 `gtb install`，跑的是缓存里的那份）会报错：缓存按版本分目录，宿主升级后启动脚本就指向一个不存在的目录。回到仓库检出目录再运行；确实要用那一份就加 `--force`。

**Claude Code**

```bash
claude plugin marketplace add /path/to/this/repo
claude plugin install gpu-turbo@gpu-turbo
# 开发调试：claude --plugin-dir /path/to/this/repo/plugins/gpu-turbo
```

建议把 `Bash(gtb:*)` 加进权限 allow 列表（`settings.json` 的 `permissions.allow`）。实测在 auto 模式下，不在列表里的 `gtb idle --ack` 会被分类器当作“不想要的操作”拦下。

**Codex**

```bash
codex plugin marketplace add /path/to/this/repo
codex plugin add gpu-turbo@gpu-turbo
```

- 第一次用时，要在 Codex 里信任 gpu-turbo 的 hooks。
- 要让 gtb 能 ssh、能用 `codex queue` 唤醒会话，Codex 必须在沙箱外运行（danger-full-access）。
- `plugins/gpu-turbo/rules/AGENTS.md` 可以并进项目或全局的 AGENTS.md。

**Antigravity**

```bash
agy plugin install /path/to/this/repo/plugins/gpu-turbo
```

规则文件 `rules/AGENTS.md` 会随插件自动加载。

### 更新仓库之后

要跟上的有两样：fleet 机器上的节点程序，和三家宿主各自的插件副本。

**fleet 机器上的节点程序**（`~/.local/share/gpu-turbo/gpu_turbo.pyz`）按 `plugins/gpu-turbo/src/gpu_turbo/node/common.py` 里的 `VERSION` 决定要不要自动部署：

- 本地 gtb 的版本号**更高**：第一次联系那台机器时自动部署（上传、校验哈希、原子替换，再重启 daemon）。
- 版本号相同、内容不同：**不会**自动部署，只在 `gtb fleet doctor` 和 `gtb status` 里提示，要显式运行 `gtb fleet deploy` 才覆盖。这样插件副本和仓库检出里的 gtb 不会轮流覆盖部署、反复重启 daemon。
- 本地版本号更低：协议号相同就照常工作，协议号不同就报错“请升级 gtb”，不覆盖。

所以：

- **开发中改了代码**（没动版本号）：用仓库检出里的 gtb 运行 `gtb fleet deploy [host…]`。`~/.local/bin/gtb` 指向仓库检出；Claude Code 会话里的 `gtb` 是插件副本，用它部署推上去的是副本里的代码。
- **正式升级**：提升 `VERSION`。之后任何一份新版本的 gtb 第一次联系各台机器时都会自动部署，不用逐台操作。三份插件清单里的 `version` 是另一回事，它只决定宿主插件副本的目录名（见下面），不影响 fleet 部署。

**三家宿主的插件副本**：三家安装插件时都会复制一份（Claude Code 记录的 `installPath` 也指向那份副本），hook 和 skill 跑的是副本；模型 shell 里的 `gtb`（`~/.local/bin` 的启动脚本，Claude Code 里是插件自带的 `bin/`）也可能和它不是同一版。更新仓库后要重新安装：

- **Codex**：`codex plugin add gpu-turbo@gpu-turbo`，副本在 `$CODEX_HOME/plugins/cache/gpu-turbo/gpu-turbo/<version>/`。插件更新后可能要重新信任 hooks。
- **Antigravity**：`agy plugin install /path/to/this/repo/plugins/gpu-turbo`，副本在 `~/.gemini/config/plugins/gpu-turbo`。
- **Claude Code**：经 marketplace 安装的插件（包括本仓库这种目录型 marketplace）也会复制到 `~/.claude/plugins/cache/<marketplace>/<plugin>/<version>/`。运行 `claude plugin marketplace update gpu-turbo` 和 `claude plugin update gpu-turbo@gpu-turbo`，再重启会话。只有 `claude --plugin-dir` 是原地加载。

Claude Code 和 Codex 的副本按清单的 `version` 分目录（agy 的不分）。清单版本号没变时，重新安装或 update 会不会刷新副本还没验证过。装完可以用 `diff -rq plugins/gpu-turbo <副本目录>` 核对一下。

## 与旧做法的关系

装了 gpu-turbo 之后，全局指令里原先“先跑 gpu-status 看卡、挑一张空卡、手写 `CUDA_VISIBLE_DEVICES` 起任务”的说明要改成“走 gtb”。两套说法同时存在时，agent 会照旧自己挑卡，实测 Codex 就这样做过。自己挑卡正是两个会话撞卡的来源；这样起的进程 gtb 只当外部占用，不记账、不排队、不回收，结束了也不会叫醒会话。

建议把全局指令（`CLAUDE.md`、`AGENTS.md` 等）里那一段换成下面两句：

> GPU 和重 CPU 任务一律交给 gpu-turbo：用 `gtb submit` / `gtb run` / `gtb reserve` 提交，看卡用 `gtb status`，看本项目空槽用 `gtb capacity`。不要先跑 gpu-status 再手写 `CUDA_VISIBLE_DEVICES` 起任务；详细用法见 gpu-turbo skill。

原来写在那里的每台机器的注意事项（共享机器要留几张空卡、哪几张卡不能用、大文件放哪）不要删掉，挪进 `~/.config/gpu-turbo/fleet.json` 对应主机的 `reserve_empty`、`gpus_allowed`、`scratch`、`log_dir`，由调度器执行。`gpu-status` 可以留给人自己看。

## fleet 首次配置

```bash
gtb fleet init       # 只生成 ~/.config/gpu-turbo/fleet.json，不连任何机器
# 先编辑 fleet.json，再运行别的 gtb 命令（见下）
gtb fleet deploy     # 把节点程序推到每台机器；默认装 @reboot 和 */5 两条 crontab（--no-autostart 跳过）
gtb fleet doctor     # 逐台检查 ssh、daemon、版本、策略；同版本而内容不同也会报出来
```

`gtb fleet init` 之后**先编辑 fleet.json，再做别的**：删掉不该用的机器，改好 ssh 别名、保留卡（`reserve_empty` / `gpus_allowed`）和 scratch 目录。不带参数的 `gtb fleet deploy` 会部署到 fleet.json 里的每台机器，其他 gtb 命令也会在后台连这些机器刷新状态，多人共用的机器同样会被连到。

每个项目在仓库根目录放一份 `.gpu-turbo.json`，登记各台机器上的 `cwd` 和 `setup`。agent 第一次在某台机器上配好环境后会自己登记，格式见 skill。`gtb sync` 把仓库同步到各台机器。

普通任务默认弹性共卡。`--vram 21G` 表示启动时每张卡按 21 GiB 排队。任务显存峰值稳定 5 分钟后，GTB 用本次实测和同类任务最近的峰值估算还能让出多少，额外留 512 MiB。需要从启动到结束都保留指定额度时，用 `--fixed-vram 21G`。省略显存参数时，GTB 优先参考同类任务的历史峰值。

普通批任务的 CPU 也默认弹性。比如 `--cpus 16` 会在有 16 个可排核时启动。运行满 30 秒并采到有效用量后，如果只用了 2 核，其余 14 核可以分给队列里的任务。整机负载升高时，后续能启动的任务随之减少。需要全程预留时用 `--fixed-cpus 16`。交互式 `gtb reserve` 全程保留已授予的核数。

主机内存按完整申请量启动。普通批任务运行满 30 秒且连续采样有效后，整个节点最多借出物理内存的 5%。GTB 仍按每个任务的申请量和实测常驻内存（RSS）中的较大值检查总量，新授予后至少保留物理内存的 10% 和策略指定的系统预留两者中的较大值。大内存任务错开启动，内存压力过高或刚发生整机 OOM 时暂停新授予。负的可排量表示现有任务需先释放额度，GTB 不终止这些任务。

申请达到 32 GiB 或整机容量的 10% 即算大内存任务。后期集中加载、使用大量共享内存的任务可用 `--fixed-mem 32G` 全程保留，交互式预留也始终保留完整额度。请按峰值申请。GTB 不强制限制进程分配，低报、未申请内存和外部负载仍可能造成 OOM。

同一控制端上多个 `gtb wait` 会按主机合并等待请求，各进程仍独立取得自己的退出码。SSH 并发按目标主机限制为 8 条通道，等待和普通查询不会占满控制通道。

同一张卡上的单卡任务默认接入该卡的 CUDA MPS，真正并发而不是分时轮流：各机 daemon 按需给用到的卡起一个本账号的 MPS（主机策略 `mps`，默认开启，不想要的主机在 fleet.json 里设 `"mps": false`）。个别任务用 `--no-mps` 退出。主机设 `"mps_mem_limit": true` 时，手填了显存的任务按启动时授予的额度封顶。机制、开关和限制见 [DESIGN §8.5](docs/DESIGN.md)。

## 常用命令

```bash
gtb status                      # 每张卡的租户、外部占用、队列
gtb capacity                    # 本项目现在能用的空槽，以及排队任务的 blocked_reason
gtb submit --array 0-15 --gpus 1 --vram 18G -- python train.py --idx {i}
gtb submit --after <id 或 group id> --gpus 1 -- python eval.py   # 前驱成功后自动入队；前驱在别的机器上时显示为 held
gtb reserve --gpus 1 --vram 40G  ·  gtb exec <id> -- <命令>  ·  gtb release <id>   # exec 跟随到命令结束，--detach 立即返回
gtb wait                        # 会话级等待：任务结束、预留获批、出现新空槽时返回（超时退出码 124；--notify codex 不超时）
gtb events [--all]              # 本会话还没展示过的、需要处理的事件；都展示过时重印最近一批，标 (already shown)；--all 含排队、启动
gtb ps [--all] [--history [N]]  # 默认只列本项目未结束的任务，NOTE 列是排队原因或终态原因；--all 看所有项目，--history 附带最近结束的
gtb info <id>  ·  gtb logs <id> -f   # info 是人读摘要，加 --json 看完整记录
gtb cancel <id|group>  ·  gtb idle --ack  ·  gtb report --since 7d   # held / undelivered 的任务也能直接 cancel
```

退出码：0 成功，2 用法错误；`run`、`exec` 和单个任务的 `wait` 透传任务自己的退出码；120 cancelled，121 lost，122 timeout，123 OOM 且重试用完，124 wait 超时，125 gtb 自身或传输错误，126 没有任何机器能满足，70 gtb 内部错误（见“排错”）。

## 排错

- **agent 说找不到 gtb**：检查 `~/.local/bin` 在不在 PATH 上，再跑一次 `gtb install`。Claude Code 会把插件的 `bin/` 放进模型 shell 的 PATH；Codex 和 Antigravity 不会，只能靠这个启动脚本。
- **确认跑的是哪一份 gtb**：`gtb --version` 打印包版本，`which gtb` 看路径。和 `gtb fleet doctor` 报出的各台机器上的版本对照，就知道是不是插件副本或旧部署（见“更新仓库之后”）。
- **`gtb: internal error: …`（退出码 70）**：gtb 自身的 bug。整行形如 `gtb: internal error: <类型>: <消息> (log: <路径>) — next: gtb fleet doctor`，完整的 traceback 在 `log:` 指向的本地日志文件里。先运行 `gtb fleet doctor`，再带着那份日志和 `gtb --version` 的输出报告问题。agent 按 skill 只会运行一次 `gtb fleet doctor`、把这一行转告你，然后继续用其余正常的命令，不会去翻插件源码或状态目录。
- **Claude Code 的权限**：把 `Bash(gtb:*)` 加进 allow 列表（见“安装”）。
- **改了仓库，行为没变**：三家跑的都是安装时的插件副本，fleet 机器上跑的是最后部署的那份（同版本号不会自动覆盖），见“更新仓库之后”。
- **hook 没反应**：
  - Claude：用 `claude --debug` 看 hook 日志。
  - Codex：确认 hooks 已经信任（清单内联在 `.codex-plugin/plugin.json`）。
  - Antigravity：hook 以插件目录为 cwd 运行 `sh ./bin/gtb`，不依赖可执行位；确认安装副本里有 `bin/gtb` 和 `src/`。
  - 所有 hook 出错时都静默放行，不会卡住会话，所以“没反应”也可能是 api 报了错。可以手动喂一份样例试试：把 `tests/hooks/fixtures/claude/Stop.json` 里的 `cwd` 改成你的项目目录，然后运行 `gtb hook --host claude Stop < Stop.json`。
- **提交返回 125，并提示“已记入 outbox，不要重新提交”**：不要重交。`gtb ps` 会显示 `undelivered`，之后自动补投。
- **任务一直排队**：`gtb ps` 的 NOTE 列、`gtb status` 里每台机器的 `QUEUE`、`gtb info <id>` 都会给出 `blocked_reason`，按提示改小 `--vram` 或改用 `--gpus MIN-MAX`。
- **连不上机器或 daemon 异常**：`gtb fleet doctor`。
- **包装层测试**：`PYTHONPATH=plugins/gpu-turbo/src python3 -m unittest discover -s tests/hooks -t .`
