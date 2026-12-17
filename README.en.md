<p align="center">
  <img src="docs/assets/realtime.webp" width="100%" alt="realtime · a koi trailing an audio waveform">
</p>

<h1 align="center">realtime</h1>
<p align="center"><strong>A full-duplex speech inference engine for Apple Silicon</strong><br>
Mandarin and English · Streaming speech · Interrupt while the assistant speaks or waits for a tool</p>

<p align="center">
  <a href="https://github.com/ml-explore/mlx"><img alt="Apple Silicon · MLX" src="https://img.shields.io/badge/Apple_Silicon-MLX-142536?style=flat-square"></a>
  <a href="requirements.txt"><img alt="Python 3.12" src="https://img.shields.io/badge/Python-3.12-267a9b?style=flat-square"></a>
  <a href="https://huggingface.co/Cheolhwilee/realtime-mlx-4bit"><img alt="Hugging Face · MLX 4-bit" src="https://img.shields.io/badge/Hugging_Face-MLX_4--bit-f6bc43?style=flat-square"></a>
  <a href="NOTICE.txt"><img alt="Built with Fish Audio" src="https://img.shields.io/badge/Built_with-Fish_Audio-e65a36?style=flat-square"></a>
</p>

<p align="center">
  <a href="README.md">简体中文</a> · <b>English</b> · <a href="#quickstart">Quickstart</a> · <a href="#benchmarks">Benchmarks</a> · <a href="docs/guide.md">Guide (中文)</a> · <a href="https://huggingface.co/Cheolhwilee/realtime-mlx-4bit/blob/main/README.en.md">Model card</a>
</p>

Ask “Describe Shanghai in three sentences.” As the assistant starts speaking, interrupt with “Just one sentence, in Mandarin.” The microphone stays active during playback. You can also change the subject during a weather lookup or an approval request. Late results from the interrupted turn are discarded.

**Built with Fish Audio**. Realtime1-Mini interprets speech and detects turn boundaries. S2 Pro streams the reply. Both run on your Mac without an API key. The web console lets you switch devices and voices, inspect context and manage tool permissions.

## Quickstart

Use an **Apple Silicon Mac** with Metal, a native arm64 terminal, Git and [uv](https://docs.astral.sh/uv/getting-started/installation/). We recommend **64 GB of unified memory** and **50 GiB of free disk space**. Cloning this repository requires GitHub read access. The [26.50 GiB model bundle](https://huggingface.co/Cheolhwilee/realtime-mlx-4bit/tree/main) is public.

```zsh
# Skip the first line if uv is installed
brew install uv
git clone https://github.com/Cheolhwi/realtime.git
cd realtime
./Console.command
```

1. **Let setup finish.** The launcher creates a Python 3.12 environment, installs dependencies, verifies 23 model files against [weights.json](weights.json) and warms up the models. It leaves the microphone off during setup.
2. **Start talking.** Leave the terminal open. Select your audio devices in the browser, click **开始对话** (Start conversation) and grant the terminal microphone access. Speak when you see **正在聆听** (Listening). If the browser stays closed, open the URL printed in the terminal. The default is [127.0.0.1:8765](http://127.0.0.1:8765).
3. **Stop and restart.** Click **停止对话** to stop the session and release the microphone. Press `Control-C` in the terminal to exit the console. Next time, double-click `Console.command`.

> [!IMPORTANT]
> The console allows web queries, app launches, system volume changes and local memory reads and writes by default. Set individual tools to ask or disable them in **工具管理** (Tool management). For a local terminal session without console tools, run `./Start.command --offline --no-trace` after setup.

### Choose a mode

| Goal | Command from the repository root |
|---|---|
| Open the web console | `./Console.command` |
| Check weather, news, search and read-only Mac actions without downloading weights | `./Console.command --check-tools` |
| Prepare models or resume an interrupted setup without opening the microphone | `./Start.command --prepare` |
| Test the speech pipeline with synthetic input and silent output after setup | `./Start.command --offline --smoke` |
| Troubleshoot echo with headphones and echo cancellation disabled | `./Start.command --offline --no-aec` |

If you downloaded a ZIP and the launcher lacks execute permission, start with `/bin/zsh ./Console.command`. For CLI options, run `./Start.command --help`. See [troubleshooting in Chinese](docs/guide.md#常见问题).

## How a turn works

```mermaid
flowchart LR
    A["Microphone · AEC3"] --> B["ATD · Turn detection"]
    A --> C["Thinker · Speech to text response"]
    B -->|Confirm or cancel| C
    C -->|Stream phrases| D["S2 Pro · Playback"]
    C <-->|Async calls| E["Tool manager"]
```

- **Early generation and interruption.** The [session scheduler](agent/session.py) can start drafting at a likely turn boundary. If you continue, it discards the unconfirmed reply. Interrupting playback clears queued audio. A short tail already committed to the device may still play.
- **Local inference.** [Thinker](engines/thinker.py) uses a mixed Q4 multi-token prediction (MTP) head to draft tokens for the main model to verify. [S2 Pro](engines/s2.py) starts synthesizing as phrases arrive. The [audio runtime](audio/runtime.py) manages playback buffering and the phrase cache.
- **Asynchronous tools.** The [tool manager](tools/manager.py) handles queues, approvals, timeouts and cancellation. Tool calls wait for turn confirmation. Interrupting a turn stops the wait, but cannot retract a sent request or undo a completed action.

## Benchmarks

**Apple M5 Pro · 64 GB unified memory · MLX 0.32.5**. Measurements from December 2026 use S2 Q4F4 in the optimized configuration. Speech replay and text decoding figures are medians of three runs per case.

### Turn confirmation to first audio

| Offline replay | Baseline | Optimized, no phrase cache hit | Optimized range |
|---|---:|---:|---:|
| Early generation on · short answer | 145 ms | **27 ms** | 22–28 ms |
| Early generation off · short answer | 312 ms | **167 ms** | 165–173 ms |
| Early generation off · multiple clauses | 495 ms | **181 ms** | 180–183 ms |

`confirmed_to_output_ms` starts when processing begins on the audio chunk that confirms the turn. It ends when the output callback receives the first reply audio. **The wait from the speaker’s pause to that chunk and the device’s own playback latency are outside this interval.** Early generation lets part of the work finish before confirmation.

<details>
<summary>Baselines, buffering and phrase cache conditions</summary>

The first row uses the initial speech replay as its baseline. The other rows use a later baseline with early generation off, before playback buffer and phrase cache tuning. Compare values within each row. The optimized runtime started with a 90 ms buffer and recorded no underruns in the nine optimized replays above.

With phrase caching allowed and early generation off, median times were 127 ms for short replies and 148 ms for multiple clauses. A separate repeated-phrase test took 0.32 ms to reuse an SSD-cached phrase in a new session. That measurement covers phrase reuse alone.

After setup, run both commands to inspect timing statistics on your Mac. Input, voice, hardware and cache state affect results.

```zsh
./Start.command --offline --smoke
./Start.command --offline --smoke --no-eager
```

</details>

### Throughput and memory

| Measurement | Baseline | Optimized |
|---|---:|---:|
| Thinker, long Chinese answer · integrated | 101.28 tok/s | **130.15 tok/s** |
| Thinker, English explanation · integrated | 100.77 tok/s | **121.46 tok/s** |
| S2 real-time factor with a reference voice, lower is faster | 1.066 (original Q8F8) | **0.455** (optimized Q4F4) |
| Peak MLX memory · component benchmark | 36.84 GiB | **25.88 GiB** |
| Peak MLX memory · integration benchmark | 25.91 GiB (MTP off) | **26.47 GiB** (MTP on) |

The real-time factor divides synthesis time by generated audio duration. S2 figures are medians over six measurements. Both the weight precision and runtime implementation changed. Peak MLX allocations exclude memory used by macOS and other applications.

See the [model card](https://huggingface.co/Cheolhwilee/realtime-mlx-4bit/blob/main/README.en.md#benchmarks) for the isolated MTP benchmark, Top-1 agreement and KL divergence. The isolated 132.39 tok/s result uses a different setup from the integration benchmark above.

## Developer resources

- [Inference engines](engines/) · [Audio devices and buffering](audio/) · [Voice agent](agent/) · [Tools](tools/) · [Web console](web/)
- [MCP setup](docs/guide.md#连接-mcp-服务) · [Voice library](docs/guide.md#音色库) · [Context and memory](docs/guide.md#上下文与记忆) · [Local data](docs/guide.md#本地数据) (Chinese)
- Run `./Console.command --harness` for offline turn, tool, context and stress scenarios. After installing dependencies, run `.venv/bin/python -B -m unittest discover -s tests -v` for the test suite. Some tests require a working MLX environment.

## Data and licenses

- Speech inference runs locally. Searches send query terms or city names to the selected service. Optional external reasoning can share context and memories. Connect only trusted MCP servers.
- Voice samples, traces, cached speech, the memory database and local configuration may contain private data. Keep them out of commits and issue attachments.
- This is an unofficial community project. Thinker, MTP and ATD use the [Fish Audio Community License 1.1](LICENSE-Realtime1.md). S2 Pro uses the [Fish Audio Research License](LICENSE-S2.md). **The full bundle is for research and non-commercial use. Commercial use of S2 Pro requires separate written authorization.** Read the [conversion notes](NOTICE.txt), [ATD notice](NOTICE-ATD.txt) and [echo cancellation license](audio/fish_aec/LICENSE). Use only authorized voices.
