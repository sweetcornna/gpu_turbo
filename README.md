# gpu-turbo

`gtb` 通过 SSH 向 Linux 节点提交 GPU、NPU 和 CPU 任务。每台节点只有一个调度进程，它在同一事务里分配资源、登记运行和预留额度。多个终端或 agent 可以同时提交，节点负责排队、启动、记账和回收。

[设计与接口](docs/DESIGN.md) · [平台验证记录](docs/PLATFORMS.md) · [Agent 用法](plugins/gpu-turbo/skills/gpu-turbo/SKILL.md)

## 安装

控制端和节点需要 Python 3.8 及以上版本。先在控制端配好免密 SSH 别名，再从仓库根目录运行以下命令。

```bash
plugins/gpu-turbo/bin/gtb install
gtb --version
gtb fleet init
```

`install` 把 `gtb` 和 `gpu-turbo` 写入 `~/.local/bin`，两个入口都指向当前检出。确认该目录在 PATH 中，并保留这份检出。已有的其他同名脚本不会被覆盖。默认只打印插件安装命令，加 `--agent codex --apply` 才会直接安装指定插件。

## fleet 首次配置

**先编辑 `~/.config/gpu-turbo/fleet.json`。** `fleet init` 只生成示例。删掉不由你管理的节点，配置 SSH 别名、可用卡号 `gpus_allowed`、保留空卡数 `reserve_empty`、临时目录 `scratch` 和日志目录 `log_dir`。要在某台主机上限制同时使用的卡数而不固定卡号，在该主机写 `~/.local/state/gpu-turbo/local.json`（`gpu_cap`，需要时再写 `gpus_allowed` 替换推送来的卡号），它不随策略推送，见 DESIGN 的主机策略一节。普通命令也可能在后台刷新整份清单。

以下假设已登记并获准管理 `gpu1`。部署会写入节点程序与策略，默认配置开机及每 5 分钟保活。需要跳过 crontab 时加 `--no-autostart`。省略主机名会部署到清单里的所有节点。

```bash
gtb fleet deploy gpu1
gtb fleet doctor gpu1
gtb status gpu1
```

## 提交和等待

单机任务可以直接给出主机和远端绝对路径。先确认代码、数据和运行环境都已就绪。

```bash
gtb submit -H gpu1 --cwd /data/demo --project demo --gpus 1 --vram 18G --cpus 8 --mem 32G -- python train.py
```

记下返回的任务 ID，以下用 `j-example` 代替。断线后用同一 ID 接着查。若返回 125 并提示已写入 outbox，GTB 会补投，重复提交可能导致任务运行两次。

```bash
gtb info j-example
gtb logs j-example --tail 100
gtb wait --json j-example
```

多机项目可在仓库根目录放置 `.gpu-turbo.json`。只登记能运行该项目的节点。每台主机可分别配置 `cwd`、`setup` 和 `env`，格式见[项目档案](plugins/gpu-turbo/skills/gpu-turbo/SKILL.md)。有档案后，省略 `-H` 由 GTB 选机。

```bash
gtb submit --array 0-15 --gpus 1 --vram 18G --mem 32G -- python train.py --idx '{i}'
gtb submit --after g-example --gpus 0 --cpus 4 --mem 8G -- python summarize.py
```

`--after` 等所有前驱成功后入队，前驱跨机时需保持控制端在线。可变工作区按需用 `gtb sync` 同步。使用冻结快照的项目继续按项目协议准备远端目录。

## 资源怎么填

| 资源 | 普通批任务 | 全程保留 |
| --- | --- | --- |
| 每卡显存 | `--vram 18G` 按估值启动。峰值稳定 5 分钟后，依据本次和最近五次同类峰值重新预留，另留 512 MiB | `--fixed-vram 18G` |
| CPU | `--cpus 8` 需要 8 个可排核。运行满 30 秒且采样有效后可让出未用核数 | `--fixed-cpus 8` |
| 主机内存 | `--mem 32G` 按峰值申请。运行满 30 秒且连续采样有效后，整机最多借出物理内存的 5% | `--fixed-mem 32G` |

- 未填显存或普通估值为零时，GTB 优先使用历史估值。无历史时需要至少半张卡可用，启动时预留该卡全部可排显存。需要整张干净卡时加 `--exclusive`。单卡 NVIDIA 共享任务默认使用 CUDA MPS，可用 `--no-mps` 退出。
- 主机内存按每项任务的申请与常驻内存两者取大求和。新授予须留出物理内存的 10% 或策略指定的系统预留，取较大者。达到 32 GiB 或整机容量 10% 的任务错开启动。内存压力过高、系统刚发生 OOM 或可排量不为正时暂停新增授予。
- 节点有 [cgroup v2 内存限制](https://docs.kernel.org/admin-guide/cgroup-v2.html#memory) 时，还会检查调度进程所在组及上级组的额度与当前余量。GTB 仅读取限制，不修改系统设置。
- 固定预留影响排队和记账，进程仍可超额分配。后期集中加载或大量使用共享内存时建议按峰值固定预留。外部负载仍可能造成 OOM。批任务默认最多重试两次显存 OOM，禁止重跑时传 `--retries-oom 0`。

## 常用命令

| 目的 | 命令与说明 |
| --- | --- |
| 看资源 | `gtb status` 看租户、外部占用和队列。用 `gtb capacity` 看项目空槽 |
| 找回任务 | `gtb ps --history 20` 附带最近结束的任务。加 `--all` 看全部项目 |
| 前台跟随 | `gtb run` 使用提交参数，跟随日志并返回退出码。已有任务用 `gtb logs j-example -f` |
| 交互预留 | `gtb reserve --gpus 1 --vram 40G --mem 32G` 获批后用 `gtb exec j-example -- python demo.py`，最后 `gtb release j-example` |
| 等待与通知 | `gtb wait` 等本会话事件或新空槽，`gtb events` 查看未读，`gtb events --all` 看完整事件。暂时无需空槽提醒时用 `gtb idle --ack` |
| 取消或看账 | `gtb cancel j-example` 也接受组 ID。用 `gtb report --since 7d` 汇总用量 |

同一控制端按目标主机合并等待，最多并发 8 条 SSH 通道，其中 2 条专供控制请求。各等待进程独立取得结果。单任务 `wait` 和 `run` 保留程序退出码。GTB 状态码包括 120 取消、121 丢失、122 运行超时、123 OOM、124 等待超时、125 传输或请求失败、126 无合适主机。用法错误返回 2，内部错误返回 70。

## 更新仓库之后

`gtb --version` 显示程序版本。用 `command -v gtb` 和 `gtb fleet doctor` 对照实际入口和节点。节点包是 `~/.local/share/gpu-turbo/gpu_turbo.pyz`，只包含节点所需代码。标准控制端按 [VERSION](plugins/gpu-turbo/src/gpu_turbo/node/common.py) 判断升级，主机策略不一致时也可能写回策略。

| 控制端相对节点 | 标准控制端行为 |
| --- | --- |
| 版本较高 | 普通 RPC 发现版本不匹配后自动部署并切换调度进程 |
| 同版但包哈希不同 | `status` 和 `fleet doctor` 提示差异。需要覆盖时从目标检出显式部署 |
| 版本较低 | 协议兼容时继续使用，不降级节点 |

插件副本另行更新，清单版本与节点版本独立。安装命令可由 `gtb install --agent claude`、`--agent codex` 或 `--agent agy` 打印。更新后用 `diff -rq plugins/gpu-turbo <副本目录>` 核对实际内容。

- **Claude Code** 使用 `claude plugin marketplace update gpu-turbo` 和 `claude plugin update gpu-turbo@gpu-turbo`，再重启会话。调试可用 `claude --plugin-dir` 加载检出目录。
- **Codex** 使用 `codex plugin add gpu-turbo@gpu-turbo`，确认 hooks 已信任，会话可以执行 SSH。在当前回合运行 `gtb wait`，返回后用 `gtb events` 一次读取未读事件。桌面端兼容旧命令 `gtb wait --notify codex`，结果直接返回终端，不向聊天队列发消息。交互式终端仍可显式开启唤醒，同一会话在读取事件前只提醒一次。
- **Antigravity** 使用 `agy plugin install /path/to/repo/plugins/gpu-turbo`，检查副本中的 `bin/gtb` 和 `src/`。

### 0.2.26 升级说明

保留版本 1 的通信协议、命令行参数和节点数据库格式。旧控制端可继续使用新节点。新控制端遇到旧节点时仍按上表自动升级。部署只交接调度进程，原有任务继续运行。

本地首次使用作业索引时，GTB 将旧的 `cache/job-index.json` 导入 `cache/job-index.sqlite3`，保留原文件。升级后的新增记录只写入 SQLite。新提交的数组和文件批次会在提交端保存完整成员列表。旧批次和跨控制端查询仍需访问全阵列来确认成员。

## 排错与测试

- **排队过久** 看 `gtb info` 的 `blocked_reason`。区分 CPU、主机内存、单卡显存和卡数限制。任务支持变卡数时可用 `--gpus 1-4`。
- **节点失联** 先看 `gtb fleet doctor` 和 `gtb status --json` 中每台机器的 `unreachable`、`daemon_alive`、`ts`。汇总命令返回 0 仍可能有单机失联。
- **内部错误** 保留错误行、版本和提示路径里的 traceback。hook 出错时会放行，可用仓库的 `tests/hooks/fixtures/` 在隔离环境复现。

仓库根目录的本地回归测试使用模拟设备，无需真实 GPU。真实集群验收脚本另见 [测试策略](docs/DESIGN.md)。

```bash
PYTHONPATH=plugins/gpu-turbo/src python3 -B -m unittest discover -s tests -t .
```
