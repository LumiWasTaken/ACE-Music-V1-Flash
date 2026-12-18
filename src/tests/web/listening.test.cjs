// Exercise the shared playback controls without a sound device.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const test = require('node:test');
const vm = require('node:vm');

const read = file => fs.readFileSync(path.resolve(__dirname, '../../web', file), 'utf8');

test('seeking and replaying a finished preview reuse the buffered audio', async () => {
  const source = read('app.js');
  const fields = new Map();
  const get = id => {
    if (!fields.has(id)) fields.set(id, { getBoundingClientRect: () => ({ left: 0, width: 100 }) });
    return fields.get(id);
  };
  const actions = [];
  const requests = [];
  const active = { id: 'song', status: 'running' };
  const player = {
    finished: true, frontier: 180, position: 50,
    seek(seconds) { actions.push(seconds); },
    async toggle() { actions.push('toggle'); },
    async replay() { actions.push('replay'); },
    async initialize() {},
    draw() {},
  };
  // Include both the transport buttons and the waveform/slider handlers.
  const handlers = source.slice(source.indexOf('$("stop").onclick='), source.indexOf('$("cut").oninput='));
  const open = source.slice(source.indexOf('function openVersion('), source.indexOf('function displayVersion('));
  const ctx = vm.createContext({
    $: get, player, active, epoch: 1, mark() {}, secureAudioNotice() {},
    versions: new Map(), SETTLED: ['complete', 'stopped'], displayVersion() {}, watch() {},
    api(url) { requests.push(url); }, error: assert.fail,
  });
  vm.runInContext(open + handlers, ctx);
  ctx.openVersion(active);
  active.status = 'complete';
  get('seek').oninput({ target: { value: '80' } });
  get('waveform').onclick({ clientX: 50 });
  get('back-audio').onclick();
  await get('play').onclick({ isTrusted: true });
  await get('replay').onclick();
  assert.deepEqual(requests, []);
  assert.deepEqual(actions, [80, 90, 40, 'toggle', 'replay']);
  assert.equal(active.mix, 'preview');
  // Opening the same ID from the library must still select the mastered recording.
  ctx.openVersion({ id: active.id, status: 'complete' });
  assert.equal(active.mix, 'track');
});

test('muting before playback preserves the last level for both players across reloads', () => {
  const saved = new Map();
  function reload() {
    const fields = new Map();
    const get = id => {
      if (!fields.has(id)) fields.set(id, {
        dataset: {}, setAttribute() {},
        get valueAsNumber() { return Number(this.value); },
      });
      return fields.get(id);
    };
    const levels = {};
    const source = read('app.js');
    const volume = source.slice(source.indexOf('function setupVolume()'), source.indexOf('\nsetupVolume();'));
    vm.runInNewContext(volume + '\nsetupVolume();', {
      $: get,
      stored: key => saved.get(key),
      store: (key, value) => saved.set(key, value),
      document: { addEventListener() {} },
      player: { setVolume(value) { levels.audio = value; } },
      score: { setVolume(value) { levels.score = value; } },
    });
    return { get, levels };
  }
  const first = reload();
  assert.deepEqual(first.levels, { audio: 1, score: 1 });
  const slider = first.get('volume');
  slider.value = 42;
  slider.oninput();
  first.get('volume-mute').onclick();
  const second = reload();
  assert.deepEqual(second.levels, { audio: 0, score: 0 });
  second.get('volume-mute').onclick();
  assert.deepEqual(second.levels, { audio: 0.42, score: 0.42 });
});

test('listener volume multiplies the service gain without changing the recording', async () => {
  const { AudioPlayer } = await import('data:text/javascript;base64,' + Buffer.from(read('player.js')).toString('base64'));
  const player = Object.create(AudioPlayer.prototype);
  player.setVolume(0.25, 0.8);
  const levels = [];
  player.context = { currentTime: 12 };
  player.output = { gain: { setTargetAtTime(level) { levels.push(level); } } };
  player.setVolume(0.5);
  player.setVolume(0);
  player.setVolume(1);
  assert.deepEqual(levels, [0.4, 0, 0.8]);
});

test('buffered playback without AudioWorklet uses the same volume control', async () => {
  // A plain HTTP page has no AudioWorklet. Exercise the actual fallback
  // connection, including audio queued before the first click.
  const levels = [];
  const output = {
    gain: { setTargetAtTime(level) { levels.push(level); } },
    connect() {},
  };
  let connected;
  class AudioContext {
    resume() {}
    createGain() { return output; }
    createAnalyser() { return { frequencyBinCount: 1 }; }
    createBuffer() { return { getChannelData: () => new Float32Array(1) }; }
    createBufferSource() {
      return { connect(node) { connected = node; }, start() {} };
    }
  }
  const source = read('player.js').replace(/^export /gm, '');
  const player = vm.runInNewContext(source + '\nnew AudioPlayer({}, () => {});', {
    AudioContext,
    ResizeObserver: class { observe() {} },
    setInterval() { return 1; },
    clearInterval() {},
    console: { warn() {} },
  });
  player.setVolume(0.25, 0.8);
  player.draw = () => {};
  player.data.push({ kind: 'chunk', start: 0, end: 1, samples: new Float32Array(2) });
  await player.toggle();
  assert.equal(connected, output);
  assert.equal(output.gain.value, 0.2);
  player.setVolume(0);
  assert.deepEqual(levels, [0]);
});

test('prompt source filters compose with search, language and genre, and leave saved prompts alone', () => {
  const source = read('prompts.js');
  const section = source.slice(source.indexOf('function collectionRows()'), source.indexOf('function fill('));
  const base = { language: 'en', family: 'Jazz', caption: 'Bright piano' };
  const page = vm.createContext({
    examples: [{ ...base, collection: 'Flash' }, { ...base, collection: 'YuE2 · WSB' }],
    mine: [{ ...base, name: 'Original' }],
    filters: { source: 'examples', collection: 'YuE2 · WSB', query: 'PIANO', family: 'Jazz', language: 'en' },
  });
  vm.runInContext(section, page);
  assert.deepEqual(page.pool(), [page.examples[1]]);
  page.filters.language = 'fr';
  assert.equal(page.pool().length, 0);
  page.filters.language = '';
  page.filters.source = 'mine';
  assert.deepEqual(page.pool(), page.mine);
});

function playbackFixture() {
  const allocations = [], starts = [], states = [];
  class AudioContext {
    constructor(options) {
      if (options) throw Object.assign(new Error('unsupported rate'), { name: 'NotSupportedError' });
      this.currentTime = 0;
      this.audioWorklet = { async addModule() { throw new Error('module blocked'); } };
    }
    resume() {}
    createGain() { return { gain: {}, connect() {} }; }
    createBuffer(channels, size, rate) {
      assert.equal(rate, 48000);
      const samples = Array.from({ length: channels }, () => new Float32Array(size));
      allocations.push(samples);
      return { getChannelData: channel => samples[channel] };
    }
    createBufferSource() {
      return {
        connect() {},
        start(time, offset) { starts.push({ time, offset, source: this }); },
        stop() { this.stopped = true; },
      };
    }
  }
  const source = read('player.js').replace(/^export /gm, '');
  const player = vm.runInNewContext(source + '\nnew AudioPlayer({}, report);', {
    AudioContext, report: state => states.push(state),
    ResizeObserver: class { observe() {} },
    setInterval() { return 1; }, clearInterval() {},
    console: { warn() {} }, devicePixelRatio: 1,
  });
  player.draw = () => {};
  return { player, allocations, starts, states };
}

test('unsupported sample rate and blocked worklet fall back to reusable, continuous stereo buffers', async () => {
  const { player, allocations, starts, states } = playbackFixture();
  const samples = new Float32Array(96000);
  samples.set([1, -1, 0.5, -0.5]);
  player.append(0, 48000, samples);
  player.seek(0.25);
  await player.toggle();
  player.append(48000, 96000, samples);
  assert.deepEqual(starts.map(s => [s.time, s.offset]), [[0, 0.25], [0.75, 0]]);
  assert.deepEqual([...allocations[0][0].slice(0, 2)], [1, 0.5]);
  assert.deepEqual([...allocations[0][1].slice(0, 2)], [-1, -0.5]);
  player.context.currentTime = 1;
  await player.toggle();
  assert.equal(player.position, 1.25);
  assert.ok(starts.every(s => s.source.stopped && !s.source.onended));
  await player.toggle();
  assert.equal(starts.at(-1).offset, 0.25);
  player.seek(1.5);
  assert.equal(starts.at(-1).offset, 0.5);
  starts.at(-1).source.onended();
  assert.equal(states.at(-1), 'buffering');
  player.append(96000, 144000, samples);
  assert.equal(states.at(-1), 'playing');
  player.finish();
  starts.at(-1).source.onended();
  assert.equal(states.at(-1), 'ended');
  await player.replay();
  assert.equal(starts.at(-3).offset, 0);
  assert.equal(allocations.length, 3);
  player.reset();
  assert.equal(player.node.chunks.length, 0);
  assert.equal(player.node.sources.size, 0);
});

test('a pending resume cannot play a different song after reset', async () => {
  const { player, starts } = playbackFixture();
  await player.initialize();
  let release;
  player.context.resume = () => new Promise(resolve => { release = resolve; });
  const first = player.toggle();
  player.reset();
  player.append(0, 1, new Float32Array(2));
  release();
  await first;
  assert.equal(player.requested, false);
  assert.equal(starts.length, 0);
});

test('waveform repaints on a new bar, cut, or recording and skips identical frames', () => {
  const { player } = playbackFixture();
  delete player.draw;
  let draws = 0;
  const ctx = { clearRect() { draws++; }, fillRect() {} };
  player.canvas = { clientWidth: 30, clientHeight: 10, getContext: () => ctx };
  player.append(0, 1, new Float32Array(2));
  player.position = 0.2;
  player.draw();
  assert.equal(draws, 1);
  player.position = 1.1;
  player.draw();
  player.cut = 0.00001;
  player.draw();
  assert.equal(draws, 3);
  player.reset();
  player.append(0, 1, new Float32Array(2));
  assert.equal(draws, 5);
});

test('idle worklet skips unchanged reports and still announces playback and starvation immediately', () => {
  const messages = [];
  let Processor;
  vm.runInNewContext(read('worklet.js'), {
    AudioWorkletProcessor: class { port = { postMessage: data => messages.push(data) }; },
    registerProcessor(name, type) { Processor = type; }, sampleRate: 48000,
  });
  const node = new Processor();
  const tick = () => node.process([], [[new Float32Array(128), new Float32Array(128)]]);
  for (let i = 0; i < 100; i++) tick();
  assert.equal(messages.length, 0);
  const send = data => node.port.onmessage({ data });
  send({ kind: 'chunk', start: 0, end: 128, samples: new Float32Array(256) });
  send({ kind: 'play', value: true });
  tick();
  tick();
  send({ kind: 'end' });
  tick();
  assert.deepEqual(messages.map(m => m.state), ['playing', 'buffering', 'ended']);
});

test('the first manual play click can unblock delayed autoplay', async () => {
  const { player, starts } = playbackFixture();
  await player.initialize();
  player.append(0, 1, new Float32Array(2));
  let grant;
  const permission = new Promise(resolve => { grant = resolve; });
  player.context.resume = () => permission;
  const autoplay = player.setPlaying(true);
  const click = player.toggle();
  grant();
  await Promise.all([autoplay, click]);
  assert.equal(starts.length, 1);
  assert.equal(player.requested, true);
});

function nativePlayback(fetch) {
  const panel = { open: false };
  const audio = {
    paused: true, hidden: true,
    pause() { this.paused = true; },
    removeAttribute(name) { delete this[name]; },
    load() {},
  };
  const fields = { 'native-player': panel, 'native-audio': audio, 'native-status': {} };
  const revoked = [];
  const { player } = playbackFixture();
  const source = read('app.js');
  const setup = source.slice(source.indexOf('function setupNativePlayback('), source.indexOf('const resetNativePlayback'));
  const reset = vm.runInNewContext(setup + '\nsetupNativePlayback()', {
    $: id => fields[id], active: { id: 'A' }, autoplay: false, fetch, player,
    t: key => key, AbortController,
    URL: { createObjectURL: () => 'blob:track', revokeObjectURL: url => revoked.push(url) },
  });
  return { panel, audio, player, revoked, reset, status: fields['native-status'] };
}

test('native audio loads on demand, yields to the main player and releases its MP3 on close', async () => {
  const requests = [];
  const { panel, audio, player, revoked } = nativePlayback(async path => {
    requests.push(path);
    return { ok: true, blob: async () => ({}) };
  });
  assert.deepEqual(requests, []);
  panel.open = true;
  await panel.ontoggle();
  assert.deepEqual(requests, ['/api/sessions/A/mp3']);
  assert.equal(audio.src, 'blob:track');
  assert.equal(audio.paused, true);
  player.append(0, 48000, new Float32Array(96000));
  await player.toggle();
  audio.paused = false;
  audio.onplay();
  assert.equal(player.requested, false);
  await player.toggle();
  assert.equal(audio.paused, true);
  panel.open = false;
  await panel.ontoggle();
  assert.equal(audio.src, undefined);
  assert.deepEqual(revoked, ['blob:track']);
});

test('switching songs during MP3 preparation discards a late reply', async () => {
  let finish, signal;
  const { panel, audio, reset } = nativePlayback((path, options) => {
    signal = options.signal;
    return new Promise(resolve => { finish = resolve; });
  });
  panel.open = true;
  const loading = panel.ontoggle();
  reset();
  assert.ok(signal.aborted);
  finish({ ok: true, blob: async () => ({}) });
  await loading;
  assert.equal(audio.hidden, true);
  assert.equal(audio.src, undefined);
});

test('a failed MP3 export leaves native playback closed and reports the error', async () => {
  const { panel, audio, status } = nativePlayback(async () => ({ ok: false, status: 500 }));
  panel.open = true;
  await panel.ontoggle();
  assert.equal(status.textContent, 'error.request');
  assert.equal(audio.hidden, true);
});
