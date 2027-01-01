# 三家 agent 宿主的平台事实

实测版本：Claude Code 2.1.337、Codex CLI 0.172.0、Antigravity CLI（agy）1.5.24（清单校验时是 1.5.25）。日期 2026-12-05，macOS。
置信度：**高** = 真实会话或真实 CLI 实测；**中** = 一手文档、二进制内的 schema 或字符串、官方插件样例；**未验证** = 只是推断，或还没来得及测。

本文是 gpu-turbo 包装层（`plugins/gpu-turbo/` 下的清单、hooks、skill）的依据。宿主升级后，先重测“未验证”一节和标为“中”的条目。

## 1. 总表

| | Claude Code | Codex | Antigravity |
|---|---|---|---|
| 后台命令结束，会不会唤醒空闲会话 | 会；code mode 也会（高）。通知不带 stdout | **不会**，TUI 和 exec 都不会（高） | 会，通知里带 stdout（高） |
| 外部唤醒的替代办法 | `asyncRewake` 的 Stop hook 以 exit 2 结束（高） | TUI：`codex queue --thread <id> --message …`，必须在沙箱外运行（高）。exec：没有办法，只能在同一回合内前台阻塞（75 s 实测可行） | 不需要 |
| 会话 id（模型 shell 里） | `CLAUDE_CODE_SESSION_ID`（高） | `CODEX_THREAD_ID`，另有同值的 `CODEX_SESSION_ID`（高） | `ANTIGRAVITY_CONVERSATION_ID`（高） |
| 会话 id（hook 里） | stdin 的 `session_id`，环境变量里也有（高） | **只有** stdin 的 `session_id`，环境变量里没有（高） | stdin 的 `conversationId`，环境变量里也有（高） |
| stdin 字段风格 | snake_case | snake_case | camelCase |
| 注入上下文 | `hookSpecificOutput.additionalContext`，适用于 SessionStart / UserPromptSubmit / PreToolUse（高） | 同样的字段；SessionStart / UserPromptSubmit 已实测（高）；PreToolUse 的输出被接受、不报错，但模型拒绝复述 hook 内容，没能确认它进了上下文（中） | `injectSteps[].systemMessage.systemMessage`，适用于 SessionStart / PreInvocation（高） |
| 拦住“停下” | Stop 输出 `{"decision":"block","reason"}`（高） | 同 Claude，reason 必须非空（高） | Stop 输出 `{"decision":"continue","reason"}`（高） |
| 防循环字段 | `stop_hook_active`（高） | `stop_hook_active`（高） | `executionNum > 0`（高）。`continuationActive` 实测一直是 false，与文档不符 |
| 插件 `bin/` 在不在模型 shell 的 PATH 上 | 在；hook 进程的 PATH 上**不在**（高） | 未验证 | 工作区插件不在（高）；已安装的插件未验证 |
| 插件 hook 写在哪 | `hooks/hooks.json`（高） | `.codex-plugin/plugin.json` 里内联 `hooks`（高，见 §3.4） | 插件根目录的 `hooks.json`（高） |
| 插件根目录变量 | `${CLAUDE_PLUGIN_ROOT}`，在命令里替换（高） | `${PLUGIN_ROOT}` / `${CLAUDE_PLUGIN_ROOT}`，在命令里替换（高，hooks/list） | hook 的 cwd 就是插件目录；`PLUGIN_ROOT` 只是环境变量，**不会**在命令里替换（文档） |
| 异步 hook | `async` + `asyncRewake`（高） | 有 `async` 字段（中），asyncRewake 语义未验证 | 没有，只能同步 |

## 2. Claude Code

**唤醒**
- 后台 Bash（`run_in_background: true`）结束后，空闲会话会自动开新回合。
- 模型看到的是 `<task-notification>`，里面只有 `<summary>`（description 加退出码）和输出文件路径，**没有 stdout**。所以 description 要写成 `gtb wait`，被唤醒后运行 `gtb events`。
- 唤醒时会触发 UserPromptSubmit，`prompt` 以 `<task-notification>` 开头。
- code mode（REPL）下也会唤醒，结果作为 late output 带着 stdout 送达，但**不会**触发 UserPromptSubmit。
- code mode 里调用 `await tools.Bash({command: 'gtb wait', description: 'gtb wait', run_in_background: true, timeout: …})` 会立刻返回 `backgroundTaskId` 和输出文件路径；命令结束后空闲会话以 `<task-notification>` 被唤醒（`completed (exit code 0)`，不带 stdout），和标准 Bash 一样（高：真实会话验收，两次都成功）。skill 给的就是这种写法。
- 本地交互式会话的后台命令没有时限。`-p` / SDK 下默认 30 min，最长 2 h（文档）。skill 让 waiter 用 `timeout: 3600000`，比 `gtb wait` 自己的 25 min 超时长，正常情况下由 gtb 先以 124 退出。

**asyncRewake**
- `{"async": true, "asyncRewake": true}` 的 Stop hook 以 exit 2 结束时，会唤醒空闲会话。stderr 会以 “Stop hook blocking error from command …” 的形式交给模型，那一轮的 Stop 带 `stop_hook_active=true`。
- `timeout` 会被强制执行：timeout 5 s 的 hook 实测被 SIGTERM。`86400` 能被接受、也能正常唤醒，但没有验证能撑满 24 h。
- 同一个 Stop 条目里的同步和异步 hook 可以并存，每次 Stop 都会运行。**每次 Stop 都会新起一个异步进程**，所以等待者必须自己去重。
- 正在运行的异步 hook 不会出现在 `background_tasks` 里。
- 连续唤醒最多 8 次（`CLAUDE_CODE_STOP_HOOK_BLOCK_CAP`，见 changelog），计数何时清零没有验证。

**Stop 的 stdin**
- 字段：`session_id, transcript_path, cwd, prompt_id, permission_mode, hook_event_name, stop_hook_active, last_assistant_message, background_tasks, session_crons`。
- `background_tasks[]` 在标准 Bash 下带完整的 `command`；code mode 下只有 `type:"code"` 和 `description:"started by Claude"`，没有命令。所以“有没有 waiter”只能看 gtb 会话文件里的登记。

**PreToolUse**
- `matcher:"Bash"` 有效。code mode 里 REPL 的每条 `$` 也会触发，`tool_input` 只有 `command`。
- 返回 `hookSpecificOutput.additionalContext`，模型能看到，可以用来“只提示、不拦截”。

**PATH 与环境变量**
- 模型的 Bash 里，插件 `bin/` 在 PATH 上，但没有 `CLAUDE_PLUGIN_ROOT`。
- hook 进程里有 `CLAUDE_PLUGIN_ROOT`、`CLAUDE_PLUGIN_DATA`、`CLAUDE_PROJECT_DIR`，但 PATH 上**没有**插件 `bin/`：命令写裸名会报 exit 127。所以 hook 命令必须写 `"${CLAUDE_PLUGIN_ROOT}/bin/gtb"`。
- 注入的文本前面会被加上 “<事件> hook additional context:” 前缀。

**校验与安装**
- 对插件目录跑 `claude plugin validate`（不加 `--strict`）能通过；带 `bin/` 的插件加 `--strict` 会因 bin 警告而失败。对 marketplace 根目录加 `--strict` 能通过，因为那里不检查 bin。缺 README、LICENSE、icon 只是 “plugin directory checks”，不影响结果。
- 安装：`claude plugin marketplace add <仓库>`，再 `claude plugin install gpu-turbo@gpu-turbo`（默认 user scope）。开发时用 `claude --plugin-dir <插件目录>`（高）。
- 经 marketplace 安装的插件，**包括 directory 源的 marketplace**，都会复制到 `~/.claude/plugins/cache/<marketplace>/<plugin>/<version>/`（高）。证据：本机 `installed_plugins.json` 里两个 directory 源插件的 `installPath` 都在 cache 下；cache 里的文件与源目录内容一致，但 inode 不同，是真复制；同一插件有 1.0.0 和 1.0.1 两个版本目录并存。
- 运行时从这份副本加载、而不是从源目录加载（中：由 `installPath` 推断，没有直接观察加载路径）。原地加载的已知方式只有 `--plugin-dir`。更新命令是 `claude plugin marketplace update <名字>` 加 `claude plugin update <plugin>@<marketplace>`（需要重启）；版本号不变时会不会重新复制，未验证。

## 3. Codex

### 3.1 唤醒

从 GTB 0.2.26 开始，桌面端和终端默认在当前回合等待。桌面端运行中的回合可能已读完事件，而旧版发出的消息仍在输入区排队。因此桌面端即使沿用旧参数，也只向终端返回事件。下面保留早期 CLI 的实测记录。
- `codex exec` 是单回合的：模型起的后台命令在回合结束、进程退出时就没了（高）。在同一回合里前台阻塞 75 s 等命令结束是可行的（高），更长的阻塞没有测过。
- 交互式 TUI 里，后台终端会话结束后**不会**有通知，也不会开新回合（高）。输出会留在那个终端会话里，要等模型下一轮自己去读。
- 用 shell 的 `cmd &` 后台运行，进程会在工具调用返回时被杀掉。必须让命令作为 exec 会话留在后台（不加 `&`），这样回合结束后它还活着（高）。
- 外部唤醒：从本机任意进程运行 `codex queue --thread "$CODEX_THREAD_ID" --message "…"`，空闲的 TUI 会自动开新回合。这条消息在 rollout 里是 **user 角色**（高）。
  - 会话从自己的后台命令里调用时：只读沙箱下报 `failed to start embedded app server: Operation not permitted`；在 danger-full-access 下可以（高）。
  - 沙箱里 `CODEX_SANDBOX_NETWORK_DISABLED=1`，gtb 的 ssh 也会被拦。

- 模型的 shell 工具（0.172 rollout 里的工具声明，中）：`exec_command({cmd, yield_time_ms, …})`，`yield_time_ms` 有效范围 250–30000 ms，命令还没结束时返回 session_id；`write_stdin({session_id, chars?, yield_time_ms?})`，`chars` 为空就是只等不写，默认等 5000–300000 ms。skill 里的 Codex 调用按这份声明写。

### 3.2 hook
- 事件（二进制里的枚举）：PreModelRequest、PostModelRequest、PreToolUse、PermissionRequest、PostToolUse、PreCompact、PostCompact、SessionStart、SessionEnd、UserPromptSubmit、SubagentStart、SubagentStop、Stop、Interrupt。实测触发过的：SessionStart、UserPromptSubmit、PreToolUse、PostToolUse、Stop、SessionEnd。
- 配置位置：
  - `$CODEX_HOME/hooks.json`，格式同 Claude；
  - config.toml 的 `[hooks]`，可以用 `-c hooks.<Event>=[…]` 临时注入；
  - 插件清单里内联的 `hooks`。
- hook 要先被信任：会话里信任一次，或者加 `--dangerously-bypass-hook-trust`。信任哈希包含命令和插件内容的指纹，插件更新后可能要重新信任（中）。
- SessionEnd 的 timeout 会被压到 3 s（高）。
- stdin 公共字段：`session_id, turn_id, transcript_path, cwd, hook_event_name, model, permission_mode`。
  - PreToolUse 多 `tool_name:"Bash", tool_input:{command}, tool_use_id`；
  - Stop 多 `stop_hook_active, last_assistant_message`。**没有 `background_tasks`**。
- 输出：
  - SessionStart / UserPromptSubmit 的 `additionalContext` 以 developer 消息进入上下文（高）。
  - PreToolUse 的输出 schema 有 `hookSpecificOutput.{additionalContext, permissionDecision, permissionDecisionReason, updatedInput}`，`permissionDecision:"allow"` 不支持（中，二进制里的 JSON schema）。
  - Stop 的 `block` 必须带非空 reason（高）。

### 3.3 会话变量
- 模型 shell 里有 `CODEX_THREAD_ID`（等于 hook stdin 的 `session_id`，也就是 `codex queue --thread` 要的 id）、`CODEX_SANDBOX`、`CODEX_SANDBOX_NETWORK_DISABLED`。
- hook 进程里没有 `CODEX_THREAD_ID`（52 次调用全部如此）。

### 3.4 插件与 marketplace（高：用临时 `CODEX_HOME` 实测，加上 app-server 的 `hooks/list`）
- marketplace：`<仓库>/.agents/plugins/marketplace.json`，插件项写成 `{"source":{"source":"local","path":"./plugins/gpu-turbo"},"policy":{"installation":"AVAILABLE","authentication":"ON_INSTALL"}}`。
- `codex plugin marketplace add <仓库>` 在 config.toml 里记下本地来源，不复制文件。`codex plugin add gpu-turbo@gpu-turbo` 把插件目录复制到 `$CODEX_HOME/plugins/cache/gpu-turbo/gpu-turbo/<version>/`，包括 `bin/` 和 `src/`。这几条命令都不需要登录。
- `codex plugin add` 复制时保留可执行位（`bin/gtb` 仍是 755），但**不复制符号链接**：`bin/gpu-turbo -> gtb` 在缓存里没有了（高）。hook 只用 `bin/gtb`，不受影响；`gtb install` 写的 `~/.local/bin/gpu-turbo` 启动脚本也直接指向 `bin/gtb`，不经这个软链。
- **清单里有内联 `hooks` 时，只加载内联的那些；清单里没有 `hooks` 时，会加载插件的 `hooks/hooks.json`。** 后一种情况下它按 Claude 格式解析，把 `${CLAUDE_PLUGIN_ROOT}` 替换成缓存目录，`async:true` 也照收。gpu-turbo 因此必须在 `.codex-plugin/plugin.json` 里保留内联 hooks；否则 Claude 的 StopWaiter（异步、timeout 86400）会被 Codex 加载。
- 内联 hook 命令里的 `${PLUGIN_ROOT}` 会被替换成缓存目录，`hooks/list` 显示的就是替换后的命令。gpu-turbo 的 Codex hook 因此写 `"${PLUGIN_ROOT}/bin/gtb"`，不依赖 hook 进程的 PATH。
- PreToolUse 的 `matcher:"Bash"` 在运行时能匹配 shell 调用（高：config 层 hook 实测，每条 shell 命令都触发；matcher 语义和插件 hook 相同）。
- `codex exec` 用 `/bin/zsh -lc` 执行模型的命令。这是登录 shell，PATH 来自用户的 zsh 配置，不是 codex 进程的 PATH（高）。所以模型 shell 里能不能找到 `gtb`，取决于 `~/.local/bin` 在不在用户的 zsh PATH 上。
- `~/.agents/skills/` 下的用户 skill 会被 Codex 发现，加了 `--ignore-user-config` 也一样（高）。
- 模型（gpt-6.2）不肯复述或转述 developer / hook 注入的内容，把 Stop 的 reason 当作“聊天消息里的文字”，没有照着做（高，两次 exec 实测）。所以 Codex 上的 hook 提醒只是辅助，主要靠 skill 和 `rules/AGENTS.md`。
- 当前 gpu-turbo 装进临时 CODEX_HOME 后，`hooks/list` 列出 4 个 hook：SessionStart、UserPromptSubmit、PreToolUse(matcher Bash)、Stop。没有 warning 或 error，`trustStatus` 是 untrusted。
- skill：清单里 `"skills": "./skills/"`，每个 skill 是 `skills/<name>/SKILL.md`（中）。

## 4. Antigravity（agy）

- 数据目录：CLI 用的是 `~/.gemini/antigravity-cli/`；`~/.gemini/antigravity/` 属于 2.0 桌面端。一手文档在 `~/.gemini/antigravity-cli/builtin/skills/agy-customizations/docs/`。
- **唤醒**（高）：后台 `run_command` 结束时，空闲会话会自动开新回合，通知正文里带着命令输出和退出码。
- **hook 格式**：`{"<名字>": {"SessionStart": [handler…], "PreToolUse": [{"matcher": "run_command", "hooks": [handler…]}], …}}`，handler 写成 `{"type":"command","command":"…","timeout":秒}`（默认 30）。
  - 事件：SessionStart（第一条 prompt 时才触发）、PreToolUse、PostToolUse、PreInvocation（每次调用模型前都触发）、PostInvocation、Stop。
  - 只能同步运行。
- **运行环境**（高）：插件 hook 的 cwd 是插件目录，所以命令写相对路径；环境变量里有 `PLUGIN_ROOT`（安装过的插件另有 `PLUGIN_DATA`）和 `ANTIGRAVITY_CONVERSATION_ID`。gpu-turbo 写成 `sh ./bin/gtb …`，不依赖可执行位（`agy plugin install` 会不会保留可执行位没验证过）。
- **stdin**（高）：camelCase。
  - 公共字段：`conversationId, cwd, hookEventName, lastUserInput, workspacePaths, transcriptPath, artifactDirectoryPath, rootConversationId`；
  - PreToolUse 多 `toolCall:{id, name:"run_command", args:{CommandLine, WaitMsBeforeAsync, toolSummary}}`；
  - Stop 多 `executionNum, terminationReason, fullyIdle, continuationActive, error`。
- **PreToolUse**：
  - 输出只有权限决定，即 `decision`（allow / deny / ask / force_ask）加上 `reason`、`permissionOverrides`、`overwrite`（文档），**没有注入上下文的通道**。`allow` 会绕过用户的审批，`ask` 会打断用户。
  - 输出 `{}` 会被当作拒绝（高）。什么都不输出才是“不表态”（高）。
  - 所以 gpu-turbo 在 agy 上**不注册 PreToolUse**，“不要绕过 gtb”这条规则放在 `rules/AGENTS.md` 里。
- **注入与拦截**（SessionStart、PreInvocation 注入和 Stop continue 都是高，gpu-turbo 的真实 hook 实测过）：注入用 `{"injectSteps":[{"systemMessage":{"systemMessage":"…"}}]}`；不想停就输出 `{"decision":"continue","reason":"…"}`。其他事件无话可说时输出 `{}`（高）。
- **插件布局**：`plugins/<name>/{plugin.json, hooks.json, rules/AGENTS.md, skills/<s>/SKILL.md}`。原生插件的 `hooks.json` **必须放在插件根目录**，`hooks/hooks.json` 不会被读取（文档，validate 也这样报）。`rules/AGENTS.md` 的内容模型能看到（高）。
- **PATH**：工作区自动发现的插件，其 `bin/` 不在 PATH 上（高）。已安装插件的 `bin/` 是否在 PATH 上，changelog 1.3.2 说支持，但没有验证。
- **校验**：`agy plugin validate <插件目录> [--json]`。对 gpu-turbo 的结果：通过，带两条预期内的警告：
  - `commands/` 不会被加载（那是 Claude 的）；
  - `hooks/hooks.json` 不会被加载（那也是 Claude 的）。
- **安装**：`agy plugin install <插件目录>`，装到 `~/.gemini/config/plugins/<name>`。接受工作区信任对话框时，会往 `~/.gemini/antigravity-cli/settings.json` 写一条信任目录。

## 5. gpu-turbo 怎样落到这些事实上

| 需求 | Claude Code | Codex | Antigravity |
|---|---|---|---|
| hook 配置 | `hooks/hooks.json`，命令 `"${CLAUDE_PLUGIN_ROOT}/bin/gtb" hook --host claude <Event>` | `.codex-plugin/plugin.json` 内联，命令 `"${PLUGIN_ROOT}/bin/gtb" hook --host codex <Event>`（`${PLUGIN_ROOT}` 会被替换成缓存目录，不依赖 hook 进程的 PATH） | 根目录 `hooks.json`，命令 `sh ./bin/gtb hook --host agy <Event>`（不依赖可执行位） |
| 注册的事件 | SessionStart、UserPromptSubmit、PreToolUse(Bash)、Stop（同步）+ StopWaiter（async + asyncRewake，timeout 86400） | SessionStart、UserPromptSubmit、PreToolUse(Bash)、Stop | SessionStart、PreInvocation、Stop。**不注册 PreToolUse**：它只能给权限决定，没有注入通道，“不要绕过 gtb”放在 `rules/AGENTS.md` |
| 主唤醒通道 | 后台 Bash 跑 `gtb wait`，工具 `timeout: 3600000`（gtb 默认 25 min 超时，124 就重启） | 当前回合运行 `gtb wait`，保留同一个终端进程，随后用 `gtb events` 读取事件 | 后台 run_command 跑 `gtb wait`（默认 25 min 超时） |
| 安装副本 | `~/.claude/plugins/cache/<mkt>/gpu-turbo/<version>/`（目录型 marketplace 也复制） | `$CODEX_HOME/plugins/cache/gpu-turbo/gpu-turbo/<version>/` | `~/.gemini/config/plugins/gpu-turbo` |
| 模型 shell 里的 gtb | 插件 `bin/`（已在 PATH 上） | `gtb install` 写的 `~/.local/bin/gtb` | `gtb install` 写的 `~/.local/bin/gtb` |

“有没有 waiter”三家都只看 gtb 会话文件里的登记：Claude 的 code mode 下没有命令行，另外两家根本没有任务列表。

## 6. gpu-turbo 自己的 hook 在真实会话里的实测（假 `gtb` / 假 api 驱动）

- Claude Code（交互式会话，`--plugin-dir`，hooks.json 原样）：
  - SessionStart 注入的摘要、PreToolUse 对 `ssh 3090 'CUDA_VISIBLE_DEVICES=0 python train.py'` 的提示，模型都能原样复述。
  - Stop 的空槽拦截显示为 “Stop hook reported a problem”；第二次 Stop 按签名去重，不再拦。
  - StopWaiter 登记后阻塞 45 s，以 exit 2 唤醒了空闲会话（“Stop hook feedback”），模型看到了事件。同时起的第二个 StopWaiter 登记失败，立刻退出。
  - 同步 Stop 和 StopWaiter 在同一毫秒启动，这次是 StopWaiter 先登记成 waiter，所以同步 Stop 没有发“缺 waiter”的提醒。
  - 用户提出 sweep 请求时，模型自己加载了 `gpu-turbo:gpu-turbo` skill，一次交完 4 个点并带上 `--vram`；然后按 skill 用 `run_in_background` 起了 `gtb wait`（description 就是 `gtb wait`），被唤醒后运行了 `gtb events`。
  - auto 模式下，不在 allow 列表里的 `gtb idle --ack || …` 被分类器当作 “Unwanted Action” 拦下。所以要把 `Bash(gtb:*)` 加进权限 allow 列表。
- Antigravity（工作区插件，hooks.json 原样）：
  - `./bin/gtb`（当时的写法，现已改为 `sh ./bin/gtb`）以插件目录为 cwd 正常运行。
  - SessionStart 和 PreInvocation 的 `injectSteps`，模型都能复述。
  - Stop 返回 `continue` 后模型继续，还读了 skill。第二次 Stop 的 `executionNum=1`，hook 输出 `{}`，会话正常结束。
- Codex（`codex exec`，用 `-c hooks.*` 注入同样的命令）：
  - 四个 hook 都被调用，输出格式被接受、不报错；Stop 的 block 让模型继续了一轮。
  - 模型不肯转述注入的内容（见 §3.4）。

## 7. 未验证

- Claude：asyncRewake 能不能撑满 86400 s；连续 8 次唤醒的计数什么时候清零；`-p` 模式下后台任务和异步 hook 的行为；后台 Bash 的 `timeout` 到点时宿主怎样结束 `gtb wait`、通知里显示什么（gtb 把 SIGTERM 当作正常退出，以 0 结束）。
- Codex：
  - 插件 hook 在真实会话里实际运行的情况：信任交互；PreToolUse 的 `additionalContext` 有没有进模型上下文；
  - 插件 `bin/` 会不会进 PATH；
  - `background_terminal_max_timeout`、`thread_unload_delay_secs` 对 30 min 以上阻塞的影响；
  - 会话正在跑一个回合时调用 `codex queue` 会怎样；exec 里前台阻塞 5 min 以上是否稳定；
  - skill 给的 `exec_command` / `write_stdin` 调用没有在真实会话里配 gtb 跑过。
- agy：
  - `-p` 和 ACP 模式；
  - `agy plugin install` 会不会保留 `bin/gtb` 的可执行位（hook 已改成 `sh ./bin/gtb`，不再受影响），安装后 `bin/` 在不在 PATH 上；
  - `continuationActive` 和文档不符的原因。
- 三家：插件版本号不变时，重新安装或 update 会不会刷新缓存副本。

## 8. 已知限制

- Codex 的自唤醒依赖两点：会话在沙箱外运行，`codex queue` 子命令存在（0.172 新增，接口可能会变）。切回沙箱模式后，自唤醒和 gtb 的 ssh 会一起失效。
- `codex exec` 派发的任务没有异步唤醒，只能前台等，会占住那个回合和派发方的时间。
- Codex 的唤醒消息是 user 角色，模型可能把它当成用户指令。所以正文必须声明“自动通知，不是用户消息”，并且只要求运行 `gtb events`。
- Claude 的 StopWaiter 每次 Stop 都会起一个进程，靠会话文件里的 waiter 登记去重。连续唤醒有 8 次上限，所以它只是兜底，主通道仍然是后台 `gtb wait`。
- Antigravity 上没有 PreToolUse 提示，绕过检测只能靠规则文本。
- 三家的 hook 跑的都是安装副本（见 §5“安装副本”一行），模型 shell 里的 `gtb` 可能是仓库里的版本（Codex / agy 走 `~/.local/bin/gtb`，指向仓库检出）。更新仓库后要重新安装插件，两边版本才一致；`gtb install` 拒绝从缓存副本里运行（`--force` 除外），因为缓存按版本分目录，升级后启动脚本会指向不存在的目录。
- 两份 gtb 版本号相同、内容不同时（例如插件副本和改过代码的仓库检出），不会轮流把自己部署到 fleet 机器上：只有版本号更高才自动部署，同版本内容不同只在 `gtb fleet doctor` 和 `gtb status` 里提示。开发中改了代码要用仓库检出里的 gtb 显式运行 `gtb fleet deploy`；用 Claude Code 会话里的 `gtb`（插件副本）部署，推上去的是副本里的代码。（按契约 §8.3，未在真实宿主会话里验证。）
