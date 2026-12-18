// Read only submitted frames. A hungry transport holds its exact cursor.
class StreamPlayer extends AudioWorkletProcessor {
  constructor() {
    super();
    this.chunks = [];
    this.position = 0;
    this.play = false;
    this.finished = false;
    this.state = "paused";
    this.cursor = 0;
    this.report = 0;
    this.port.onmessage = ({data}) => {
      if (data.kind === "chunk") this.chunks.push(data);
      if (data.kind === "play") this.play = data.value;
      if (data.kind === "seek") { this.position = data.position; this.cursor = 0; }
      if (data.kind === "end") this.finished = true;
      if (data.kind === "reset") {
        this.chunks = []; this.position = 0; this.cursor = 0; this.finished = false; this.play = false;
        this.state = "paused"; this.port.postMessage({state: "paused", position: 0});
      }
    };
  }
  sample(position, channel) {
    let chunk = this.chunks[this.cursor];
    while (chunk && position >= chunk.end) chunk = this.chunks[++this.cursor];
    if (!chunk) return undefined;
    if (position < chunk.start) return undefined;
    return chunk.samples[(position - chunk.start) * 2 + channel];
  }
  process(_inputs, outputs) {
    const channels = outputs[0];
    if (!channels.length) return true;
    const atEnd = this.finished && this.position >= (this.chunks.at(-1)?.end ?? 0);
    let state = this.play ? "buffering" : atEnd ? "ended" : "paused";
    const stride = 48000 / sampleRate;
    if (this.play) {
      for (let i = 0; i < channels[0].length; i++) {
        const frame = Math.floor(this.position);
        const left = this.sample(frame, 0);
        if (left === undefined) {
          state = this.finished ? "ended" : "buffering";
          if (this.finished) this.play = false;
          break;
        }
        for (let c = 0; c < channels.length; c++) channels[c][i] = this.sample(frame, Math.min(c, 1));
        this.position += stride;
        state = "playing";
      }
    }
    // The page needs the position about ten times a second (36 blocks of 128 frames); more
    // often only makes it redraw the player for nothing.
    if (state !== this.state || (state === "playing" && ++this.report >= 36)) {
      this.port.postMessage({state, position: this.position});
      this.state = state; this.report = 0;
    }
    return true;
  }
}
registerProcessor("ace-stream-player", StreamPlayer);
