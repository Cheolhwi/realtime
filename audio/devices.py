"""Follow macOS audio routes without restarting the MLX voice session."""

from contextlib import ExitStack
import ctypes as ct
import time

from audio.runtime import IN_RATE, OUT_RATE, Mic


class AudioLost(Exception):
    """The current route must be opened again."""


class CoreAudio:
    """Read live HAL defaults. PortAudio's enumerated device list can be stale."""

    def __init__(self):
        lib = ct.CDLL("/System/Library/Frameworks/CoreAudio.framework/CoreAudio")
        self.read = lib.AudioObjectGetPropertyData
        u32 = ct.c_uint32
        self.read.argtypes = [
            u32,
            ct.POINTER(u32),
            u32,
            ct.c_void_p,
            ct.POINTER(u32),
            ct.c_void_p,
        ]
        self.read.restype = ct.c_int32

    def default(self, selector):
        # AudioObjectPropertyAddress = selector, global scope, main element.
        address = (ct.c_uint32 * 3)(
            int.from_bytes(selector, "big"), int.from_bytes(b"glob", "big"), 0
        )
        value = ct.c_uint32()
        size = ct.c_uint32(ct.sizeof(value))
        status = self.read(1, address, 0, None, ct.byref(size), ct.byref(value))
        if status or not value.value:
            kind = "输入" if selector == b"dIn " else "输出"
            raise AudioLost(f"系统默认{kind}设备暂不可用（CoreAudio {status}）")
        return value.value

    def route(self, args):
        return (
            self.default(b"dIn ") if args.input_device is None else None,
            self.default(b"dOut") if args.output_device is None else None,
        )


def refresh(sd):
    # sounddevice has no public rescan API. Only run between ExitStack lifetimes,
    # on the owner thread, after *all* streams have been closed.
    if sd._initialized:
        sd._terminate()
    sd._initialize()


def resolve(sd, args, pinned):
    """Honor an explicit device across PortAudio index changes."""
    devices = sd.query_devices()
    result = []
    for kind, index in (("input", args.input_device), ("output", args.output_device)):
        channels = f"max_{kind}_channels"
        if index is None:
            index = sd.default.device[0 if kind == "input" else 1]
            if not 0 <= index < len(devices) or not devices[index][channels]:
                raise AudioLost(f"PortAudio 没有可用的 {kind} 设备")
        elif kind not in pinned:
            if not 0 <= index < len(devices) or not devices[index][channels]:
                raise ValueError(
                    f"无效的 --{kind}-device {index}，请用 --devices 查看设备。"
                )
            pinned[kind] = devices[index]["name"]
        else:
            matches = [
                i
                for i, d in enumerate(devices)
                if d[channels] and d["name"] == pinned[kind]
            ]
            if len(matches) != 1:
                raise AudioLost(f"等待可唯一识别的 {kind} 设备 {pinned[kind]}")
            index = matches[0]
        result.append(index)
    return tuple(result), " → ".join(devices[i]["name"] for i in result)


class AudioIO:
    """A fresh set of buffers, callback heartbeats and optional AEC per route."""

    def __init__(self, out, echo_factory):
        self.out = out
        self.mic = echo_factory(out) if echo_factory else Mic()
        self.duplex = echo_factory is not None
        self.streams = []
        self.last_in = self.last_out = time.monotonic()

    def capture(self, data, frames, clock, status):
        self.last_in = time.monotonic()
        self.mic.receive(data, frames, clock, status)

    def play(self, data, frames, clock, status):
        self.last_out = time.monotonic()
        self.out.pull(
            data[:, 0],
            delay=clock.outputBufferDacTime - clock.currentTime,
            underflow=status.output_underflow,
        )

    def both(self, capture, playback, frames, clock, status):
        self.last_out = time.monotonic()
        if not status.input_underflow:
            self.last_in = self.last_out
        self.mic.callback(capture, playback, frames, clock, status)

    def open(self, sd, stack, devices):
        def start(factory, device, rate, callback):
            stream = factory(
                device=device,
                samplerate=rate,
                channels=1,
                dtype="float32",
                latency="low",
                blocksize=rate // 100,
                callback=callback,
            )
            stack.callback(stream.close)
            stream.start()
            stack.callback(stream.abort)
            self.streams.append(stream)

        if self.duplex:
            start(sd.Stream, devices, OUT_RATE, self.both)
        else:
            start(sd.OutputStream, devices[1], OUT_RATE, self.play)
            start(sd.InputStream, devices[0], IN_RATE, self.capture)
        self.last_in = self.last_out = time.monotonic()

    def check(self, now):
        if not all(s.active for s in self.streams):
            raise AudioLost("音频流已停止")
        # A CoreAudio render error can leave the stream marked active.
        # Silence still produces callbacks, so it must not trigger a restart.
        if now - self.last_in > 2:
            raise AudioLost("麦克风回调中断超过 2 秒")
        if now - self.last_out > 2:
            raise AudioLost("播放回调中断超过 2 秒")


def interrupt(session, out, policy):
    # Follow FishSession's barge-in path. Only phrases already played belong
    # in history. Never replay pending headphone audio through new speakers.
    if session.reply is not None:
        if session.playing:
            policy.interrupts += 1
        session._stop(interrupted=True)
    else:
        out.reset()
    policy.last_commit = None
    session.preroll.clear()
    session.listening = False
    session.atd.reset()


def live(session, out, policy, args, echo_factory=None):
    import sounddevice as sd

    from agent.controls import console_event

    hal = CoreAudio()
    pinned = {}
    delay = 0.4
    controls = getattr(session, "controls", None)

    def commands():
        if controls is None:
            return False
        controls.poll(session)
        if getattr(controls, "devices", None) is None:
            return False
        args.input_device, args.output_device = controls.devices
        controls.devices = None
        pinned.clear()
        return True

    while True:
        started = None
        try:
            commands()
            route = hal.route(args)
            refresh(sd)
            devices, names = resolve(sd, args, pinned)
            audio = AudioIO(out, echo_factory)
            with ExitStack() as stack:
                audio.open(sd, stack, devices)
                started = check_at = time.monotonic()
                level = 0.0
                console_event("ready", route=names)
                mode = "WebRTC AEC3 回声消除已开启" if echo_factory else "建议佩戴耳机"
                print(f"正在聆听 · {names} · {mode} · 按 Control-C 停止。", flush=True)
                while True:
                    now = time.monotonic()
                    if now >= check_at:
                        if hal.route(args) != route:
                            raise AudioLost("系统默认音频设备已切换")
                        audio.check(now)
                        check_at = now + 0.25
                        if commands():
                            raise AudioLost("正在切换指定设备")
                        if controls is not None and controls.console:
                            console_event(
                                "status",
                                level=level,
                                playing=session.playing,
                                listening=session.listening,
                                can_save=controls.last is not None,
                                turns=policy.commits,
                                voice=controls.name,
                                latency=policy.ttfa[-1] if policy.ttfa else None,
                            )
                            level *= 0.4
                    policy.sample(out)
                    try:
                        chunk = audio.mic.take(session.atd.samples_needed)
                    except BufferError as exc:
                        raise AudioLost("麦克风丢帧或积压") from exc
                    if chunk is not None:
                        if controls is not None and controls.console:
                            level = min(1.0, max(level, float(abs(chunk).max()) * 3))
                        policy.feed(session, chunk)
                    elif not session.advance():
                        audio.mic.wait(0.003)
        except (AudioLost, sd.PortAudioError) as exc:
            if started is not None:
                if time.monotonic() - started >= 5:
                    delay = 0.4
                interrupt(session, out, policy)
            print(
                f"音频重连 · {exc} · {delay:g} 秒后重试，按 Control-C 停止。",
                flush=True,
            )
            console_event("reconnecting", text=str(exc))
            time.sleep(delay)
            delay = min(5.0, delay * 2)
