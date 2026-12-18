// Thin browser transport for absolute stereo PCM and a compact waveform.
export const clock = (value) => {
  const s = Math.max(0, Math.floor(value || 0));
  return [Math.floor(s / 60), s % 60].map((part) => String(part).padStart(2, "0")).join(":");
};

// Whether a song that should start by itself starts now, after one stretch of an audio
// event has been appended.
//
// Stored audio starts at once. Flash first sends a short packet (about
// 4.5 s) cut from its first window, and the rest of that window when the decoder has
// finished it. Starting on the short packet lets the playback reach the end of the first
// window before a slow machine has rendered the second one; starting when the first
// window is complete gives the second window that much more time. `windowDecoded` says
// that a decoder event has been seen for this song, `last` that the stretch just
// appended ends the event.
// ACE-Step 1.5 publishes complete window packets without a separate
// Flash decoder event. Use the song's model even when replaying on another service.
export const startsPlayback = (event, windowDecoded, last, model) =>
  Boolean(event.retained) || (last && (windowDecoded || model==="ace-step-1.5"));

// Plain HTTP and browsers that cannot load the worklet use scheduled Web Audio
// buffers. Store each range once so seeking never copies the rest of the song.
class BufferedOutput {
  constructor(context, output) {
    this.context = context;
    this.output = output;
    this.chunks = [];
    this.sources = new Set();
    this.position = 0;
    this.play = false;
    this.finished = false;
    this.port = {postMessage: (data) => this.receive(data), onmessage: null};
  }
  connect() {}  // Each scheduled source connects to the volume control directly.

  receive(data) {
    if (data.kind === "chunk") {
      const {start, end, samples} = data;
      const buffer = this.context.createBuffer(2, end - start, 48000);
      const left = buffer.getChannelData(0), right = buffer.getChannelData(1);
      for (let i = 0; i < end - start; i++) {
        left[i] = samples[2 * i];
        right[i] = samples[2 * i + 1];
      }
      const chunk = {start, end, buffer};
      this.chunks.push(chunk);
      if (this.play) {
        if (this.sources.size) this.schedule(chunk);
        else this.start();
      }
    }
    if (data.kind === "play") {
      this.play = data.value;
      if (this.play && this.sources.size) return;
      if (this.play) this.start();
      else { this.stop(); this.report("paused"); }
    }
    if (data.kind === "seek") {
      this.stop();
      this.position = data.position;
      if (this.play) this.start();
    }
    if (data.kind === "end") {
      this.finished = true;
      if (this.play && !this.sources.size) this.start();
    }
    if (data.kind === "reset") {
      this.stop();
      this.chunks = [];
      this.position = 0;
      this.finished = false;
      this.play = false;
      this.report("paused");
    }
  }

  now() {
    if (!this.sources.size) return this.position;
    const elapsed = (this.context.currentTime - this.began) * 48000;
    return Math.min(this.position + elapsed, this.chunks.at(-1).end);
  }

  stop() {
    this.position = this.now();
    for (const source of this.sources) {
      source.onended = null;
      source.stop();
    }
    this.sources.clear();
    clearInterval(this.timer);
  }

  schedule(chunk) {
    const source = this.context.createBufferSource();
    source.buffer = chunk.buffer;
    source.connect(this.output);
    source.onended = () => {
      if (!this.sources.delete(source) || this.sources.size) return;
      clearInterval(this.timer);
      this.position = this.chunks.at(-1).end;
      this.start();
    };
    // Use the same audio clock for all ranges. A delayed network packet may
    // arrive after the last frame played but before its ended event fires.
    const delay = Math.max(0, chunk.start - this.position) / 48000;
    const offset = Math.max(0, this.position - chunk.start) / 48000;
    const when = this.began + delay;
    if (delay && when < this.context.currentTime) this.began += this.context.currentTime - when;
    this.sources.add(source);
    source.start(this.began + delay, offset);
  }

  start() {
    const end = this.chunks.at(-1)?.end ?? 0;
    if (this.position >= end) {
      if (this.finished) this.play = false;
      this.report(this.finished ? "ended" : "buffering");
      return;
    }
    this.began = this.context.currentTime;
    for (const chunk of this.chunks) {
      if (chunk.end > this.position) this.schedule(chunk);
    }
    this.timer = setInterval(() => this.report("playing"), 250);
    this.report("playing");
  }

  report(state) { this.port.onmessage?.({data: {state, position: this.now()}}); }
}

export class AudioPlayer {
  constructor(canvas, onPosition) {
    this.canvas = canvas;
    this.onPosition = onPosition;
    this.data = [];
    this.peaks = [];
    this.position = 0;
    this.frontier = 0;
    this.cut = 0;
    this.state = "paused";
    this.finished = false;
    this.requested = false;
    this.playbackGain = 1;
    this.volume = 1;
    new ResizeObserver(() => this.draw()).observe(canvas);
  }
  // Keep the server's playback level separate from the listener's preference.
  // Smooth live changes to avoid clicks without altering the buffered PCM.
  setVolume(volume, playbackGain = this.playbackGain) {
    this.volume = volume;
    this.playbackGain = playbackGain;
    this.output?.gain.setTargetAtTime(volume * playbackGain, this.context.currentTime, 0.01);
  }
  async setupOutput() {
    this.output = this.context.createGain();
    if (this.context.audioWorklet) {
      try {
        await this.context.audioWorklet.addModule("/worklet.js");
        this.node = new AudioWorkletNode(this.context, "ace-stream-player", {outputChannelCount: [2]});
      } catch (error) {
        console.warn("Could not start AudioWorklet, using buffered playback", error);
      }
    }
    this.node ??= new BufferedOutput(this.context, this.output);
    this.output.gain.value = this.playbackGain * this.volume;
    this.node.connect(this.output);
    this.output.connect(this.context.destination);
    this.node.port.onmessage = ({data}) => {
      this.state = data.state;
      this.position = data.position / 48000;
      if (data.state === "ended") this.requested = false;
      this.onPosition(data.state, this.position, this.frontier);
      this.draw();
    };
    for (const chunk of this.data) this.node.port.postMessage(chunk, [chunk.samples.buffer]);
    this.data = [];
    if (this.finished) this.node.port.postMessage({kind:"end"});
    if (this.position) this.node.port.postMessage({kind:"seek", position:Math.round(this.position * 48000)});
  }

  async initialize() {
    if (!this.context) {
      try {
        this.context = new AudioContext({sampleRate: 48000});
      } catch (error) {
        // Both playback paths can resample when the device rejects 48 kHz.
        if (error.name !== "NotSupportedError") throw error;
        this.context = new AudioContext();
      }
      this.setup = this.setupOutput();
    }
    // Resume synchronously from the click, before waiting for module loading.
    await Promise.all([this.context.resume(), this.setup]);
  }
  // A manual Play click can also grant permission to an earlier autoplay
  // request. Follow the visible button until playback actually starts.
  toggle() { return this.setPlaying(!this.requested); }
  replay() { return this.setPlaying(true, true); }

  // A native player can take over even while the browser is blocking resume().
  pause() {
    this.pending = null;
    this.requested = false;
    this.node?.port.postMessage({kind:"play", value:false});
    this.state = "paused";
    this.onPosition(this.state, this.position, this.frontier);
  }

  async setPlaying(play, restart = false) {
    // A browser can hold resume() until the next gesture. A later click or
    // song switch must win even if the older promise settles last.
    const intent = {};
    this.pending = intent;
    try {
      await this.initialize();
      if (this.pending !== intent) return;
      if (play) this.beforePlay?.();
      this.requested = play;
      if (restart || (play && this.finished && this.position >= this.frontier)) this.seek(0);
      this.node.port.postMessage({kind:"play", value:play});
    } finally {
      if (this.pending === intent) this.pending = null;
    }
  }
  seek(seconds) {
    this.position = Math.max(0, Math.min(seconds, this.frontier));
    this.node?.port.postMessage({kind:"seek", position:Math.round(this.position * 48000)});
    this.onPosition(this.state, this.position, this.frontier);
    this.draw();
  }
  reset() {
    this.pending = null;
    this.position = 0; this.frontier = 0; this.cut = 0; this.state = "paused"; this.requested = false;
    this.finished = false; this.data = []; this.peaks = []; this.shown = null;
    this.node?.port.postMessage({kind:"reset"});
    this.draw();
  }
  append(start, end, samples) {
    if (start !== Math.round(this.frontier * 48000) || samples.length !== (end - start) * 2) {
      throw new Error("The audio samples are not continuous");
    }
    this.addPeaks(samples);
    const chunk = {kind:"chunk", start, end, samples};
    if (this.node) this.node.port.postMessage(chunk, [samples.buffer]); else this.data.push(chunk);
    this.frontier = end / 48000;
    this.draw();
  }
  addPeaks(samples) {
    for (let i = 0; i < samples.length; i += 960) {
      let peak = 0;
      for (let j = i; j < Math.min(i + 960, samples.length); j++) peak = Math.max(peak, Math.abs(samples[j]));
      this.peaks.push(peak);
    }
  }
  finish() {
    this.finished = true;
    this.node?.port.postMessage({kind:"end"});
    // Short recordings switch away from the ten-second streaming scale.
    this.draw();
  }
  draw() {
    const canvas = this.canvas;
    const width = Math.round(canvas.clientWidth * devicePixelRatio);
    const height = Math.round(canvas.clientHeight * devicePixelRatio);
    const bars = Math.max(1, Math.floor(width / (3 * devicePixelRatio)));
    const duration = this.finished ? Math.max(1,this.frontier) : Math.max(10,this.frontier);
    // The position moves on every report, but a 3-pixel bar changes colour only every few
    // hundred milliseconds: draw only when something visible has changed.
    const played = Math.floor(this.position * bars / duration);
    const view = [width, height, devicePixelRatio, bars, duration, played, this.peaks.length, this.cut].join();
    if (view === this.shown) return;
    this.shown = view;
    if (width !== canvas.width || height !== canvas.height) { canvas.width = width; canvas.height = height; }
    const ctx = canvas.getContext("2d");
    ctx.clearRect(0,0,width,height);
    for (let i = 0; i < bars; i++) {
      const a = Math.floor(i * duration * 100 / bars);
      const b = Math.max(a + 1, Math.floor((i + 1) * duration * 100 / bars));
      let peak = 0;
      for (let j = a; j < Math.min(b, this.peaks.length); j++) peak = Math.max(peak,this.peaks[j]);
      const h = Math.max(2,Math.min(height,peak * height * 1.3));
      ctx.fillStyle = i <= played ? "#f6f6f6" : "#3d3d3d";
      ctx.fillRect(i * width / bars, (height - h) / 2, Math.max(1, devicePixelRatio), h);
    }
    if (this.cut > 0 && this.cut <= this.frontier) {
      const x = Math.min(width - 1, this.cut / duration * width);
      ctx.fillStyle = "#2f5bff";
      ctx.fillRect(x, 0, Math.max(1,devicePixelRatio), height);
    }
  }
}
