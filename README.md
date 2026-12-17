<p align="center">
  <img src="docs/assets/realtime.webp" width="100%" alt="realtime · 锦鲤的尾鳍延展成声波">
</p>

<h1 align="center">realtime</h1>
<p align="center"><strong>在 Apple Silicon 上运行的全双工语音推理引擎</strong><br>
普通话与英语对话 · 流式合成 · 说话和等待工具时都能插话</p>

<p align="center">
  <a href="https://github.com/ml-explore/mlx"><img alt="Apple Silicon · MLX" src="https://img.shields.io/badge/Apple_Silicon-MLX-142536?style=flat-square"></a>
  <a href="requirements.txt"><img alt="Python 3.12" src="https://img.shields.io/badge/Python-3.12-267a9b?style=flat-square"></a>
  <a href="https://huggingface.co/Cheolhwilee/realtime-mlx-4bit"><img alt="Hugging Face · MLX 4-bit" src="https://img.shields.io/badge/Hugging_Face-MLX_4--bit-f6bc43?style=flat-square"></a>
  <a href="NOTICE.txt"><img alt="Built with Fish Audio" src="https://img.shields.io/badge/Built_with-Fish_Audio-e65a36?style=flat-square"></a>
</p>

<p align="center">
  <b>简体中文</b> · <a href="README.en.md">English</a> · <a href="#快速开始">快速开始</a> · <a href="#性能实测">性能实测</a> · <a href="docs/guide.md">使用指南</a> · <a href="https://huggingface.co/Cheolhwilee/realtime-mlx-4bit">模型卡</a>
</p>

问一句「用三句话介绍上海」，等助手开口，再打断它说「只说一句，换成英文」。麦克风在回复播放时仍然工作。你也可以在它查天气、等待工具审批时改口，旧请求的迟到结果不会打断新话题。

**Built with Fish Audio**。realtime 在本机用 Realtime1-Mini 理解语音、判断轮次，用 S2 Pro 边生成边朗读。基础对话无需 API Key。网页控制台可以切换音频设备和音色、查看上下文、管理工具权限。

## 快速开始

需要支持 Metal 的 **Apple Silicon Mac**、原生 arm64 终端、Git 和 [uv](https://docs.astral.sh/uv/getting-started/installation/)。建议 **64 GB 统一内存**，预留 **50 GiB 磁盘空间**。模型文件约 26.50 GiB。克隆本仓库需要 GitHub 读取权限，[权重可公开下载](https://huggingface.co/Cheolhwilee/realtime-mlx-4bit/tree/main)。

```zsh
# 已有 uv 可以跳过第一行
brew install uv
git clone https://github.com/Cheolhwi/realtime.git
cd realtime
./Console.command
```

1. **等待首次准备。** 启动器创建独立的 Python 3.12 环境，安装依赖，按 [weights.json](weights.json) 校验 23 个模型文件，再预热模型。此时不会开麦。
2. **开始对话。** 保持终端打开。在浏览器中选择输入和输出设备，点击「开始对话」，允许终端使用麦克风。看到「正在聆听」即可开口。浏览器未弹出时，打开终端打印的地址，默认是 [127.0.0.1:8765](http://127.0.0.1:8765)。
3. **停止与重启。** 点击「停止对话」关麦，在启动终端按 `Control-C` 退出控制台。下次双击 `Console.command` 即可。

> [!IMPORTANT]
> 控制台默认允许联网查询、打开应用、调整系统音量和读写本地记忆。可以在「工具管理」逐项改为询问或停用。只想在本机交谈时，完成首次准备后运行 `./Start.command --offline --no-trace`。

### 选择运行方式

| 目标 | 在仓库根目录运行 |
|---|---|
| 打开网页控制台 | `./Console.command` |
| 先检查天气、新闻、网页搜索和 Mac 控制，不下载模型 | `./Console.command --check-tools` |
| 安装或恢复中断的下载，校验并预热，不开麦 | `./Start.command --prepare` |
| 准备完成后，用合成问题检查三模型链路，不录音、不播放 | `./Start.command --offline --smoke` |
| 戴耳机排查回声或音频设备问题 | `./Start.command --offline --no-aec` |

从 ZIP 解压后若没有执行权限，首次使用 `/bin/zsh ./Console.command`。更多选项见[命令行参数](docs/guide.md#检查与使用)和[常见问题](docs/guide.md#常见问题)。

## 一轮对话如何运行

```mermaid
flowchart LR
    A["麦克风 · AEC3"] --> B["ATD · 轮次判断"]
    A --> C["Thinker · 语音理解与生成"]
    B -->|确认或撤销| C
    C -->|流式短句| D["S2 Pro · 语音播放"]
    C <-->|异步调用| E["工具管理器"]
```

- **提前生成与插话**　[会话调度器](agent/session.py)在可能的句尾预生成回复。你继续说时，系统丢弃尚未确认的内容。播放时插话会清空待播队列，已交给音频硬件的少量声音仍可能播出。
- **本地推理**　[Thinker](engines/thinker.py) 使用混合 Q4 MTP 草稿头和主模型验证来加速解码。[S2 Pro](engines/s2.py) 收到短句就开始合成。[音频运行时](audio/runtime.py) 管理播放缓冲和短句缓存。
- **异步工具**　[工具管理器](tools/manager.py) 统一处理排队、审批、超时和取消。调用要等轮次确认后才提交。插话可以取消等待，但不能撤回已经发出的网络请求或已经生效的系统操作。

## 性能实测

**Apple M5 Pro · 64 GB 统一内存 · MLX 0.32.5**。以下为 2026 年 12 月的本机基准，使用 S2 Q4F4。语音回放与文本解码各取 3 次测量的中位数。

### 从轮次确认到首段音频

| 离线回放场景 | 基线 | 优化后，未命中短句缓存 | 优化后范围 |
|---|---:|---:|---:|
| 允许提前生成 · 短答 | 145 ms | **27 ms** | 22–28 ms |
| 关闭提前生成 · 短答 | 312 ms | **167 ms** | 165–173 ms |
| 关闭提前生成 · 多分句 | 495 ms | **181 ms** | 180–183 ms |

`confirmed_to_output_ms` 从开始处理触发确认的音频块算起，到第一段回复交给输出回调为止。**用户停顿到确认的等待时间和设备播放延迟都在计时范围之外。** 开启提前生成时，部分计算已在确认前完成。

<details>
<summary>基线、播放缓冲和缓存条件</summary>

第一行取自初始语音回放。后两行的基线取自关闭提前生成、尚未优化播放缓冲与短句缓存的版本。不同的行使用不同阶段的基线，只建议横向比较。优化版初始缓冲为 90 ms，上表 9 次优化后回放均未记录播放欠载。

允许短句缓存、关闭提前生成时，短答和多分句的中位数分别为 127 ms 和 148 ms。单独测试重复短句时，新会话命中 SSD 缓存耗时 0.32 ms，仅代表这次短句复用。

在完成模型准备的 Mac 上，分别运行以下命令，查看退出时的计时统计。输入、音色、硬件和缓存都会影响结果。

```zsh
./Start.command --offline --smoke
./Start.command --offline --smoke --no-eager
```

</details>

### 推理吞吐与内存

| 测量项 | 基线 | 优化后 |
|---|---:|---:|
| Thinker 中文长答 · 集成测试 | 101.28 tok/s | **130.15 tok/s** |
| Thinker 英文解释 · 集成测试 | 100.77 tok/s | **121.46 tok/s** |
| S2 带参考音色的实时因子，越低越快 | 1.066（原版 Q8F8） | **0.455**（优化 Q4F4） |
| MLX 峰值 · 同一模块基准 | 36.84 GiB | **25.88 GiB** |
| MLX 峰值 · 集成测试 | 25.91 GiB（无 MTP） | **26.47 GiB**（含 MTP） |

实时因子是合成耗时与生成音频时长的比值，S2 数据取 6 次测量的中位数。两版同时改变了量化精度与运行时实现。MLX 峰值只统计 MLX 分配的内存，系统与其他应用还需额外空间。

[模型卡](https://huggingface.co/Cheolhwilee/realtime-mlx-4bit#模型评测)另列单模块 MTP 测试、Top-1 一致率与 KL 散度。单模块的 132.39 tok/s 和上表的集成吞吐采用不同测试方式。

## 使用指南

| 你想做什么 | 从这里开始 |
|---|---|
| 切换麦克风、扬声器或音色 | [网页控制台](docs/guide.md#网页控制台) · [音色库](docs/guide.md#音色库) |
| 查询实时信息、打开应用、调整音量 | [工具权限与插话](docs/guide.md#工具管理与实时插话) · [连接 MCP](docs/guide.md#连接-mcp-服务) |
| 管理记忆、切换人设、接入外部模型 | [上下文与记忆](docs/guide.md#上下文与记忆) · [深度推理委派](docs/guide.md#深度推理委派) |
| 修改引擎或新增工具 | [代码目录](docs/guide.md#代码目录结构) · [新增内置工具](docs/guide.md#新增内置工具) · [运行测试](docs/guide.md#验证和限制) |

## 数据与许可

- 语音推理在本机完成。搜索服务会收到城市名或查询词。可选的外部推理服务可能收到会话上下文和记忆。仅连接你信任的 MCP 服务。
- 本地音色、会话追踪、短句缓存、记忆和密钥可能包含私人数据。[本地数据说明](docs/guide.md#本地数据)列出了保存位置。
- 这是非官方社区项目。Thinker、MTP 和 ATD 遵循 [Fish Audio Community License 1.1](LICENSE-Realtime1.md)，S2 Pro 遵循 [Fish Audio Research License](LICENSE-S2.md)。**整套模型供研究与非商业用途，S2 Pro 商用需另获书面授权。** 请先阅读[转换声明](NOTICE.txt)、[ATD 声明](NOTICE-ATD.txt)和[回声消除许可](audio/fish_aec/LICENSE)，仅使用获得授权的音色。
