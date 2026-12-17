# realtime 使用指南

[返回首页](../README.md) · [快速开始](../README.md#快速开始) · [性能实测](../README.md#性能实测) · [English](../README.en.md)

本文所有命令都从仓库根目录运行。首次使用请先按首页准备环境。网页控制台和终端会话共享模型与音色，同一项目一次只能运行一个语音进程。

| 场景 | 参考章节 |
|---|---|
| 第一次对话或切换设备 | [网页控制台](#网页控制台) · [常见问题](#常见问题) |
| 管理声音 | [音色库](#音色库) · [启动参数](#检查与使用) |
| 配置外部能力 | [工具与权限](#工具管理与实时插话) · [连接 MCP](#连接-mcp-服务) · [深度推理委派](#深度推理委派) |
| 管理个人数据 | [上下文与记忆](#上下文与记忆) · [本地数据](#本地数据) |
| 理解或修改实现 | [模型与许可](#模型与许可) · [推理与缓存](#推理与缓存的取舍) · [代码目录](#代码目录结构) · [测试](#验证和限制) |

## 网页控制台

1. 已安装项目的 Mac 上双击 `Console.command`。保持终端窗口打开，浏览器会自动打开控制台。如果浏览器没有弹出，打开终端显示的本机地址。默认使用 `http://127.0.0.1:8765`，端口被占用时会另选端口。
2. 在工作台选择音色、麦克风、扬声器和回声消除，点击“开始对话”。等到“正在聆听”后再说话。麦克风由终端启动的语音程序使用。若已通过 `Start.command` 开启了语音，请先停止旧会话。
3. 交谈时可以更换设备和音色。助手说完后，点击“保存上一句音色”即可保存最后一个完整短句。工作台显示最近 60 条完整助手回复，不转录用户的话。波形随输入电平和播放状态变化，待机时为装饰动画。
4. 音色库支持拖入音频、填写原文、播放参考录音、合成试听、设为默认和删除。合成试听需要先结束对话。回声消除和偏好设置在下一次启动对话时生效。
5. 离开前点击“停止对话”。关闭网页不会立即关麦，所有页面失联约 90 秒后服务会停止语音进程。要退出整个控制台，在启动它的终端按 Control-C。

控制台通过本机回环地址提供网页和控制接口，不向局域网开放。直接双击 `web/console.html` 无法连接音频引擎。偏好保存在当前浏览器，音色与命令行版共用 `voices/`。运行日志仅保留最近 160 行，可能包含本机路径和回复内容。启动新的语音进程时会清空上一份日志。

## 常见问题

| 现象 | 处理方式 |
|---|---|
| 只想先检查工具 | 在克隆目录运行 `/bin/zsh ./Console.command --check-tools`。会准备 Python 依赖，跳过模型下载 |
| 下载中断或文件损坏 | 在同一目录重新运行 `/bin/zsh ./Start.command --prepare`，通过校验的文件会复用。确认能访问 Hugging Face 并有足够空间 |
| 浏览器没有打开 | 查看终端打印的本机地址。默认端口为 8765，被占用时会改用其他端口 |
| 无声、回声或设备切换失败 | 先运行 `./Start.command --devices` 检查设备和麦克风权限。戴耳机时可试 `./Start.command --offline --no-aec` |
| 联网自检通过，但问天气失败 | 在「工具管理」用相同城市重试，查看调用记录中的地名解析、天气请求或超时信息。单次自检只能说明当时的连接情况 |
| 想先确认本机能推理 | 准备完成后运行 `./Start.command --offline --smoke`。测试不使用麦克风，也不会播放声音 |
| 从旧版升级 | 已有独立模型清单的安装仍走原加载路径。要体验整套新量化版本，建议克隆到新目录，保留原模型和音色 |

## 音色库

**从当前回复中保存声音**。正常启动后，等助手完整说完一轮，在运行程序的终端里逐行输入以下命令，每行按一次回车。这些是键盘命令。程序不会把说出的命令当作控制指令。

```text
/save-voice 晴天
/voice 晴天
```

第一行保存上一轮最后一个完整合成短句和对应文字。第二行切换声音并记住选择。参考越短，声音还原效果越不稳定。遇到喜欢的声音，建议等一段较长的独白播完再保存。程序不会把麦克风录音、未确认的草稿或中途被打断的回复保存为音色。

- `/voices` 查看当前、默认和可用音色。
- `/voice 名称` 选择音色，有对话正在进行时等当前轮结束后再切换。切换会清空旧声音的短句缓存，保留模型和对话上下文。
- `/voice off` 关闭参考音色，并清除默认选择。没有参考时，不同句子的声音可能变化。

**导入录音**。选用有权使用的干净单人说话录音，建议 10～20 秒，导入上限 30 秒。把路径换成你的文件，用准确的逐字稿替换示例文字。WAV、M4A、MP3 先通过系统工具解码，失败时尝试本机 ffmpeg。

```zsh
./Start.command --add-voice 晚风 --ref-audio "$HOME/Downloads/sample.m4a" --ref-text "你好，今天我们来聊聊最近读过的书。"
./Start.command --offline --preview-voice 晚风
./Start.command --offline --voice 晚风
```

导入只新增音色，不改变默认选择。合成试听只加载 S2 Pro，会播放一段固定的测试语音，不打开麦克风。试听结束后，最后一行启动实时对话并记住音色。再次双击 Start.command 时会沿用。若实时对话已经启动，请先按 Control-C 再运行合成试听，或直接在对话终端键入 `/voice 晚风`。

| 终端命令 | 用途 |
|---|---|
| `./Start.command --list-voices` | 列出名称、时长和默认选择 |
| `./Start.command --play-reference 晚风` | 播放导入的参考原声，不加载模型 |
| `./Start.command --set-default-voice 晚风` | 只更新下次启动的选择 |
| `./Start.command --set-default-voice off` | 清除默认选择 |
| `./Start.command --delete-voice 晚风` | 删除库中的录音副本和对应文字。若它是默认音色，同时清除默认选择 |

音色名称可用中文、字母、数字、下划线和短横线，不能以短横线开头。名称 `off` 已保留。录音和文字分别位于 `voices/名称/reference.wav` 与 `voices/名称/reference.txt`，已从 Git 排除。若“文稿”开启了 iCloud 同步，此目录可能随之同步。交互式切换在默认模式和 `--no-aec` 下生效，`--native` 只接收启动时选定的参考。

## 工具管理与实时插话

更新后，在启动旧控制台的终端按 Control-C 退出，再启动 `Console.command`。点击「开始对话」，可以直接说下面的例句。以下五个联网和 Mac 工具默认自动执行，无需点击确认，语音请求会通过当前音色回答。待机时也能在「工具管理」提交测试，测试会真实执行，结果仅显示在调用记录中。

| 工具 | 试说 | 数据或操作范围 |
|---|---|---|
| 天气预报 | 上海明天会下雨吗？ | [Open-Meteo](https://open-meteo.com/) 地名查询和当地七天预报，使用首个地点匹配，请核对同名城市 |
| 新闻搜索 | 搜一下今天的科技新闻 | Google News 中文 RSS 标题、时间和链接 |
| 网页搜索 | 联网查一下最新的 macOS 版本 | 默认先查 DuckDuckGo，失败时尝试 360 或 Bing。启动控制台前配置 `BRAVE_SEARCH_API_KEY` 后只使用 Brave Search |
| 打开应用 | 打开 Safari | 按名称匹配应用程序、系统应用和实用工具目录中的应用。支持部分中文别名，不接受路径、网址和命令行参数 |
| 调节音量 | 音量设为百分之三十。或把音量调低十个百分点 | macOS 默认输出设备，绝对值 0–100 或相对增减。不会切换输出设备，部分显示器和数字输出不支持系统音量控制 |
| 本地记忆 | 记住我偏好简短回答 | `memory_save` 保存事实与偏好，`memory_search` 检索本地记录。两者在控制台默认自动允许 |
| 深度推理 (`ask_expert`) | 帮我比较一下红黑树和 B+ 树在数据库索引里的取舍 | 可选配置外部 OpenAI/Anthropic 兼容推理模型；仅在配置完整且启用时向模型注册，自动附带会话上下文并剥离思考过程只播报最终结论 |

- 可为任意工具（包括内置工具和 MCP 工具）选择「自动允许」「每次询问」或「停用」。手动选择会保存在本机的 `tool_policies.local.json`，重启后仍有效。内置工具和普通 MCP 工具默认「自动允许」；MCP 工具若在服务端声明了 `annotations.destructiveHint: true`（破坏性操作），则默认「每次询问」，也可手动改为自动允许。需要确认时，页面上方会显示参数，可选择「允许一次」或「拒绝」，45 秒后自动过期。停用会取消该工具的待处理请求，启用后重开语音对话可刷新模型看到的工具列表。
- 语音推理和音频保留在本机。控制台会将获准的查询词或城市名发往相应服务。新闻和网页可能受网络、地区和限流影响，查询失败会给出提示。只提取搜索结果，不抓取详情页。可点击记录中的来源核实。最近 40 条调用参数和结果只保存在控制台内存中，清空记录不会删除对话或语音缓存。
- 模型提前生成的工具调用会等到轮次检测确认后才提交。单轮默认最多连续调用 2 次工具（可在上下文配置中调整为 1–5 次），带重复调用防循环保护；工具结果会提取结构化摘要写入会话草稿板。等候审批或执行时可直接插话，切换设备、插话或停止对话会取消该轮等待并丢弃迟到的结果。取消和超时无法撤回已发出的网络请求或已经生效的系统操作。
- 控制台进程负责工具，语音子进程仍以 `--offline` 加载本机模型。单独运行 `Start.command`、原生模式、预热、试听和自测均不注册工具。若希望控制台也完全不发起外部查询，可停用三个联网工具，保持 MCP 未连接并关闭深度推理委派。

城市定位和天气预报分别请求 Open-Meteo。遇到临时断连、超时或服务端暂时不可用时，只重试出错的一步一次。控制台调用记录会指出失败阶段，插话取消后不再重试。

网页搜索先查 DuckDuckGo。遇到验证页、空结果或网络错误时，含中日韩文字的查询按 360、Bing 的顺序尝试，其他查询按 Bing、360 的顺序尝试。同一查询可能发往多个服务。调用记录会显示实际来源和切换原因。设置 Brave API 密钥后仅使用 Brave。

### 只读自检

在项目目录运行 `./Console.command --check-tools`。它会用固定的“上海”“科技”“Python documentation”分别测试三个查询服务，检查 Safari 的安装路径并读取当前输出音量。配置了 Brave Search 时会使用一次 API 查询。自检不启动语音模型、不打开应用、不修改音量、不连接 MCP。每项独立报告结果，全部通过时退出码为 0。需要验证实际控制时，可在“工具管理”中提交指定操作，默认立即执行。

### 连接 MCP 服务

支持本机 stdio 服务。在项目根目录的 `mcp.local.json` 配置需要连接的程序，文件已加入 Git 忽略列表。`command` 可以是 `PATH` 中的命令（如 `python3`、`npx`、`uvx`）或绝对路径；`tools` 白名单可选，省略时加载该服务提供的全部工具。

```json
{
  "mcpServers": {
    "local": {
      "command": "python3",
      "args": ["/path/to/server.py"]
    }
  }
}
```

1. 待机时点击「连接服务」，控制台会启动配置中的程序，完成初始化并读取工具列表。程序默认继承当前终端环境变量（仅剔除控制台内部通信变量），也可以在对应服务的 `env` 对象中覆盖或补充变量。
2. 未指定 `tools` 时注册全部工具，指定 `tools` 时仅注册白名单内的工具，名称格式为 `mcp_<服务名>_<工具名>`。可在「测试工具」中查看参数说明，输入 JSON 对象并提交。每次调用会启动一个临时服务进程，适用于无需跨调用保留进程状态的工具，接收文本或结构化 JSON 结果。
3. 连接后启动对话即可通过语音使用。修改 `mcp.local.json` 后，待机时直接点击「重新连接」即可热重载，无需重启控制台。外部服务可自行访问网络或文件，仅连接你信任的服务。

### 新增内置工具

在 `tools/builtin.py` 的 `builtins()` 中提供 `Tool` 声明，包含唯一名称、标题、描述、对象参数 schema、异步处理函数、来源及超时。处理函数接收参数字典，返回 JSON 对象，面向用户的失败信息用 `ToolError`。控制台通过 `ToolManager.register()` 统一注册。执行队列最多容纳 8 个待处理请求，最多并发 4 个。超时包含排队，网络工具默认 12 秒，Mac 6 秒，MCP 20 秒。自定义处理函数应定期让出事件循环并响应取消。

运行 `.venv/bin/python -B -m unittest tests.test_tools` 可在不访问外网、不开麦和不改变系统音量的情况下测试工具链路。

## 上下文与记忆

你可以用 `/memory add` 保存明确的偏好。控制台另有一个基于 SQLite FTS5 的本地记忆库，提供 `memory_search` 和 `memory_save` 两个工具。上下文压缩时也可能归档会话摘要和提取的事实。重置当前对话、修改人设记忆和清理本地数据库是不同的操作。

### 四层上下文架构与双层前缀缓存

语音助手的提示词与上下文由 `agent/context.py` 划分为四层，兼顾长对话可控性与 SSD 前缀缓存命中率：

1. **Layer 1 · 静态系统前缀**：由所选人设预设（`default`、`coder`、`english`、`concise`）、用户自定义补充指令及工具说明组成。此层不包含日期、时间或会话轮次，保证前缀 token 序列稳定。
2. **Layer 2 · 运行时动态上下文**：本地日期、时间、操作系统、当前音色名称及可用工具列表。
3. **Layer 3 · 跨会话长期记忆**：保存在本机 `context_profile.local.json`（已加入 `.gitignore`）中的持久事实与偏好（最多 30 条，单条不超过 300 字符），注入前剥离 `<|` / `|>` 等特殊标记以防污染对话模板。
4. **Layer 4 · 会话摘要与工具草稿板**：历次压缩摘要、近期轮次摘要及最近 5 条结构化工具结果摘要。

- **双层 SSD 前缀缓存（`engines/prefix_cache.py`）**：Fish Realtime1-Mini 采用混合架构（30 层 GatedDeltaNet 线性注意力 + 10 层全注意力 KV）。`static_prefix_len()` 计算静态前缀的精确公共前缀长度，仅对静态前缀 token 读写 `cache/prefix/` 快照；恢复静态状态后再增量预填充动态上下文尾部。切换日期、增删长期记忆或压缩会话不会导致静态前缀缓存失效。
- **自动与手动压缩**：默认上下文预算 12,000 tokens（可配置 2,048–65,536），使用率超过 60% 进入预警状态，达到自动压缩阈值（默认 75%，可配 40%–95%）后在轮次边界自动触发压缩。压缩优先在缓存副本上无副作用调用模型生成摘要（不破坏当前活跃状态），失败时自动回退至确定性摘要；随后重建会话上下文并保留人设与长期记忆。
- **网页控制台「上下文」标签页**：可实时查看上下文 token 占用、前缀缓存状态（`SSD 命中` / `已建缓存` / `待建立`）、当前拼装的静态与动态提示词，支持即时压缩、重置会话、编辑人设与参数、管理长期记忆及配置深度推理委派。对话进行时，「工作台」标题旁也会显示紧凑的实时上下文用量徽章。

### 深度推理委派

对于需要深度推理、算法数学、代码调试、方案对比，或需要串联多个工具查证并执行操作的复合任务，可将外部 OpenAI 兼容（`/v1/chat/completions`）或 Anthropic 兼容（`/v1/messages`）模型接入 `ask_expert`（`tools/delegate.py`）：

- 配置保存在本机 Git 忽略的 `delegate.local.json`（`0600` 权限），也支持通过环境变量 `RV_DELEGATE_URL`、`RV_DELEGATE_API_KEY`、`RV_DELEGATE_MODEL`、`RV_DELEGATE_PROTOCOL`、`RV_DELEGATE_ENABLED` 覆盖。原始密钥不会写入快照、日志、Trace 或错误提示，前端始终脱敏显示且留空保存时不覆盖既有密钥。
- **自主调用工具（ReAct 代理循环）**：默认开启 `enable_tools`，允许专家模型通过同一套 `ToolManager` 权限与超时控制，自主调用联网搜索、天气、新闻、Mac 控制与已连接的 MCP 工具（排除 `ask_expert` 自身防递归，自带同参防循环和 `max_agent_steps` 步数收尾）；在「调用记录」中以 `专家 · ...` 标记显示，用户插话取消时会同步取消在途子工具。
- **双脑分流模式与等待垫音**：支持在控制台「上下文」页切换 `智能分流（smart）`、`复杂优先（prefer_expert）`、`仅显式口令触发（explicit）` 三种分流规则并实时同步到语音进程；触发 `ask_expert` 时默认通过本地短句缓存即时播放极短垫音（如「我想一下。」），避免长时间静默且不污染对话历史或音色捕获。
- 调用时自动附带当前会话动态上下文与长期记忆；自动忽略推理模型返回的 `reasoning_content`、`<think>` 或 Anthropic `thinking` 块，仅将适合口语转述的最终结论返回给语音模型。

### 终端上下文斜杠命令

在交互式终端会话（`Start.command`）中，除音色命令外还支持以下键盘命令：

| 终端命令 | 用途 |
|---|---|
| `/context` | 查看当前上下文 token 占用、预算比例、预设、压缩次数与长期记忆数量 |
| `/compact` | 立即（或待本轮结束后）触发上下文压缩并重建会话 |
| `/reset` | 清空短期轮次、工具草稿与压缩摘要并重建会话（保留人设与长期记忆） |
| `/preset <名称>` | 切换人设预设（`default`、`coder`、`english`、`concise`）并在空闲时生效 |
| `/prompt <文本>` | 更新自定义补充指令并在空闲时重建静态前缀 |
| `/memory` | 列出当前保存的长期记忆 |
| `/memory add <内容>` | 新增一条长期记忆并持久化到 `context_profile.local.json` |
| `/memory del <序号>` | 删除指定序号的长期记忆 |
| `/memory clear` | 清空全部长期记忆 |

### Voice Agent Harness、轮次追踪与离线评测

- **运行时 Harness（`agent/harness.py`）**：以状态机（`idle`、`listening`、`drafting`、`waiting_tool`、`resuming_tool`、`speaking`、`compacting`、`error`）统一跟踪每轮生命周期，提供 8 类钩子事件（`session_start`、`turn_start`、`tool_call`、`tool_result`、`turn_end`、`interrupt`、`compact`、`error`），钩子异常自动捕获隔离而不中断语音循环。
- **JSONL 轮次追踪**：每轮结束记录 `turn_id`、`ttfa_ms`、ATD 事件、工具调用耗时与状态、打断/压缩标记及上下文 token，默认按会话写入 `traces/`（已加入 `.gitignore`，自动轮转保留最近 30 个文件）。可在控制台「上下文」页关闭或启动时附加 `--no-trace`。
- **离线评测套件（`harness_eval.py`）**：无需麦克风，部分前缀缓存用例仍需要能正常导入 MLX。使用调度与会话组件执行 `turns`、`tools`、`context`、`stress` 四组端到端回归场景（涵盖投机撤销、插话打断、单步/多步工具链、防循环保护、MCP 权限门控、深度推理委派、静态前缀缓存稳定性、自动压缩与 20 轮压力测试）。

```zsh
./Console.command --harness
./Start.command --harness
.venv/bin/python -B harness_eval.py --suite all
```

也可以在网页控制台「上下文」标签页选择评测套件并点击「运行离线 Harness」直接查看逐项通过情况与耗时。

## 本地数据

以下路径相对于仓库根目录。请勿将个人数据库、密钥、音色或会话记录加入提交或问题附件。如果项目目录由 iCloud 等服务同步，本地文件也可能同步到其他设备。

| 路径 | 内容与管理方式 |
|---|---|
| `voices/` | 参考音频、对应原文和默认音色。可从音色库管理 |
| `context_profile.local.json` | 人设、偏好、用户维护的长期记忆。可在「上下文」页管理 |
| `memory.local.sqlite*` | 控制台的 SQLite 记忆库及关联文件。可包含事实、偏好和会话摘要。清除短期上下文不会清空该数据库 |
| `traces/` | 轮次追踪。可在「上下文」页关闭或在终端使用 `--no-trace` |
| `cache/phrases/`、`cache/prefix/` | 已完成的合成短句与静态前缀快照。终端参数 `--no-ssd` 可关闭本次使用的这些持久缓存 |
| `mcp.local.json`、`tool_policies.local.json` | MCP 服务配置和工具策略，可能包含环境变量和本机路径 |
| `delegate.local.json` | 可选的外部推理服务设置，可能含 API 密钥 |
| `models/`、`.venv/` | 经校验的模型与独立运行环境。换机器时按首页命令重新准备 |

控制台语音子进程以离线方式加载模型，但工具仍能访问外部服务。若要避免第三方调用，完成准备后直接运行 `./Start.command --offline --no-trace`。该命令不会删除已经存在的本地文件。

## 检查与使用

在项目目录中，可从终端按需运行以下命令。只需要选择一种模式。

```zsh
./Start.command --diagnose
./Start.command --prepare
./Start.command --offline --smoke
./Start.command --offline
```

| 参数 | 用途 |
|---|---|
| --diagnose | 检查环境、目标可写性、剩余空间。已安装时检查 Metal 和后端导入 |
| --prepare | 安装依赖、下载、校验、预热，完成后退出。不开麦 |
| --smoke | 用 macOS 的 say 生成测试问题，若不可用则在内存中用 S2 Pro 合成问题。检查 ATD 确认、Thinker、TTS 和输出完成。测试音频只保存在临时目录，回复不播放。该测试不判断回答内容是否正确 |
| --offline | 已准备好后仅用本地文件。缺文件时退出 |
| --native | 仅供兼容的旧版原始权重排查问题，本版量化包不支持 |
| --devices | 列出音频设备，不下载模型 |
| --input-device 2 --output-device 3 | 用实际设备编号替换示例。可只指定一端，另一端跟随系统。默认双向流使用 44.1 kHz，关闭 AEC 后输入使用 16 kHz |
| --buffer 0.4 | 调整初始播放缓冲秒数。默认 0.09，范围 0.05 到 0.5 |
| --no-eager | 等待 ATD 完全确认再开始生成 |
| --no-ssd | 禁用额外的持久缓存。预装版仍使用自带 4 位权重，原始版重新逐层量化 |
| --ref-audio /绝对路径/voice.wav --ref-text "对应原文" | 本次临时使用参考音色，覆盖已保存的默认选择。也可以用 --ref-text-file 指定 UTF-8 文本文件 |
| --preset coder | 指定本次启动的人设预设（`default`、`coder`、`english`、`concise`） |
| --max-context-tokens 12000 | 覆盖上下文窗口 token 预算（范围 2048–65536） |
| --no-trace | 本次会话不写入 `traces/` 轮次追踪 JSONL 文件 |
| --harness [套件] | 运行离线 Voice Agent Harness 评测套件（`all` / `turns` / `tools` / `context` / `stress`）并退出 |

安装中断后再次运行原命令即可。每个项目单实例运行。若输入积压，先关闭其他高负载推理任务，再用 --no-eager 排查。声音断续时可将 --buffer 增至 0.45。

## 模型与许可

[Hugging Face 模型仓库](https://huggingface.co/Cheolhwilee/realtime-mlx-4bit)中的文件供本项目分组件加载。启动器按 [weights.json](../weights.json) 中的大小和 SHA-256 校验文件，自动将远端文件名中的双连字符还原成目录层级。无需下载上游全精度模型或手工拼接分片。

| 本地目录 | 用途 | 发布格式 |
|---|---|---|
| `models/thinker` | 理解语音并生成回复 | Realtime1-Mini-Thinker，MLX affine 4 位，组大小 64，四个分片 |
| `models/thinker-mtp` | 多 token 预测 | 同一版本的 MTP 模块，主要投影层为 4 位 |
| `models/atd` | 检测说话、停顿与插话 | Realtime1-Mini-ATD，4 位线性层与裁剪后的嵌入表 |
| `models/s2` | 流式合成语音 | S2 Pro，快慢模型投影 4 位，嵌入 8 位，保留原始 codec |

非官方社区转换，量化可能影响音质和轮次判断。Thinker、MTP 和 ATD 遵循 [Fish Audio Community License 1.1](../LICENSE-Realtime1.md)，S2 Pro 遵循 [Fish Audio Research License](../LICENSE-S2.md)。**整套模型用于研究和非商业用途，商业使用 S2 Pro 需另获书面授权。** 使用和再分发前请阅读 [修改说明](../NOTICE.txt)、[ATD 声明](../NOTICE-ATD.txt) 和 [回声消除组件许可](../audio/fish_aec/LICENSE)。仅使用获得授权的声音。

## 推理与缓存的取舍

- [Splash](https://github.com/incoai/splash) 给了两个设计方向，限定预计算的工作量，并在推测失误时撤回。此处沿用 MLX-Audio 的 ATD 暂定结束和撤销机制，加入反馈控制。预生成只能写进待确认队列，用户续说时清空，确认后才播放。最近六次预生成中撤销三次，会暂停提前生成两轮。ATD 处理一块超过 320 ms 时也会暂缓投机。量化包另带 Thinker 的 MTP 权重。
- [oMLX](https://github.com/jundot/omlx) 的热缓存与冷缓存分层用于这里的不同数据。会话中的音频和语言上下文由 FishSession 复用。按 PortAudio 预计的 DAC 播出时间统计已播完的短句。打断时清空未播队列。硬件中已经提交的少量音频仍可能播放。
- 短句缓存默认使用 24 MiB 内存和 64 MiB 磁盘预算。只有完整合成的相同短句才会复用。语音模型、采样率、参考音色和发声指令共同决定缓存范围。过长语句绕过缓存，未完成的音频块不会写入缓存。重启后可复用磁盘上的合成音频。权重按源修订号、框架版本和量化参数识别。首次安装逐文件校验，后续启动使用本地文件记录检查变动。
- 系统提示在第一帧输入前单独预填充。按完整提示 token、MLX 版本、权重版本、设备与层结构选择磁盘快照，分别还原注意力层的 KV 和线性注意力层的循环状态。校验失败自动重新计算。不会把麦克风输入或历史对话放进持久化前缀。--no-ssd 也会禁用这一层缓存。
- 音频线程只收发 PCM。推理在一个线程上调度，优先处理已到达的麦克风帧。播放欠载时增加缓冲，连续稳定四轮后向初始缓冲回调。终端、轮次追踪和本机偏好可能包含对话文字，请勿分享 `traces/`、`voices/`、`memory.local.sqlite*` 和 `*.local.json`。
- 退出时输出的 confirmed_to_output_ms 从触发确认事件的音频块开始处理，直到第一块回复交给输出回调。它不含用户停顿到确认块到达前的时间，也不含设备自身的播放延迟。peak_gib 是 MLX 的峰值分配量。drafts、accepted、discarded 分别计数预生成、被采用和被撤销的次数。

## 代码目录结构

- 根目录入口：`Console.command` / `console_server.py`（Web 控制台服务）、`Start.command` / `bootstrap.py`（环境准备与启动器）、`voice.py`（全双工语音主进程）、`harness_eval.py`（离线评测入口）
- `engines/`：MLX 推理引擎与权重缓存（`atd.py`、`thinker.py`、`thinker_audio.py`、`thinker_penalties.py`、`s2.py`、`dac.py`、`mtp_weights.py`、`prefix_cache.py`、`assets.py`、`staging.py`）
- `audio/`：实时音频缓冲、设备路由、音色库与 WebRTC AEC3（`runtime.py`、`devices.py`、`voice_library.py`、`fish_aec/`）
- `agent/`：全双工语音会话、上下文管理、SQLite FTS5 记忆库、状态机追踪、控制管道、工具协议与评测场景（`session.py`、`context.py`、`memory.py`、`harness.py`、`controls.py`、`voice_tools.py`、`scenarios.py`）
- `tools/`：异步工具注册表、内置工具、MCP 客户端与专家委派（`manager.py`、`builtin.py`、`mcp.py`、`delegate.py`）
- `web/`：Web 控制台前端资源（`console.html`、`console.js`、`console.css`）
- `tests/`：全量单元测试（`test_*.py`）

## 验证和限制

```zsh
.venv/bin/python -B -m unittest discover -s tests -p "test_*.py" -v
```

离线单元测试覆盖安装文件保护、缓存、音频队列和调度逻辑。真正的三模型测试需在具备 Metal 的 Mac 上运行 --smoke。验证多轮时可以先告诉助手一个代号，再在其回答途中打断，询问代号。分别观察记忆、停播以及短促的“嗯”是否导致误打断。

[MLX-Audio 的 Fish 使用说明](https://github.com/Neywa-Labs/mlx-audio/blob/main/mlx_audio/stt/models/fish_omni/README.md) 和 [适配变更](https://github.com/Neywa-Labs/mlx-audio/pull/1314) 说明了本地推理路径。自建使用 S2 Pro 发声，Fish 的托管服务使用 Live 3，不能直接套用其评测。此项目提供本机语音对话，没有实现 OpenAI Realtime WebSocket 服务。请分别遵守 [Fish Realtime 权重条款](https://github.com/fishaudio/fish-realtime/blob/main/LICENSE) 及 [S2 Pro 许可证](../LICENSE-S2.md)。
