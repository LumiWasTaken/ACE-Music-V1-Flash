// Run the settings form against the launch and service replies it edits.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const test = require('node:test');
const vm = require('node:vm');

const source = fs.readFileSync(path.resolve(__dirname, '../../web/app.js'), 'utf8');
const settings = source.slice(source.indexOf('const LAUNCH_SWITCHES='), source.indexOf('function runtimeFacts()'));

function context() {
  const fields = new Map();
  return vm.createContext({
    document: {
      querySelector: () => ({ value: 'manual' }),
      querySelectorAll: () => [],
    },
    $(key) {
      if (!fields.has(key)) fields.set(key, { value: '', addEventListener() {} });
      return fields.get(key);
    },
  });
}

test('manual edits preserve hidden choices without saving environment overrides', () => {
  const page = context();
  page.launch = {
    recommended: { runtime: 'vllm', low_vram: false },
    applied: { low_vram: true },
    saved: { mode: 'manual', with_drafter: false, compile_audio: true, kv_cache_memory_bytes: 2 ** 30 },
  };
  vm.runInContext(settings + '\nlaunchPlan=launch; fillLaunch(savedChoices(launch));', page);
  page.$('launch-loop-depth').value = '2';
  const save = () => vm.runInContext('launchChoices()', page);
  assert.equal(save().with_drafter, false);
  assert.equal(save().compile_audio, true);
  assert.equal(save().low_vram, false);
  assert.equal(save().kv_cache_memory_bytes, 2 ** 30);
  page.$('launch-kv_cache_mib').value = '';
  assert.equal('kv_cache_memory_bytes' in save(), false);
  page.document.querySelector = () => ({ value: 'auto' });
  page.document.querySelector = () => ({ value: 'off' });
});

test('CLI vLLM budgets take precedence and warn only when the value changed', () => {
  const page = context();
  vm.runInContext(settings, page);
  const launch = {
    saved: { mode: 'manual', gpu_memory_utilization: 0.5, kv_cache_memory_bytes: 2 ** 30 },
    applied: {},
  };
  const actual = page.appliedChoices(launch, {
    'gpu-memory-utilization': '0.50',
    'kv-cache-memory-bytes': String(2 ** 29),
  });
  assert.equal(actual.kv_cache_memory_bytes, 2 ** 29);
  assert.deepEqual(Array.from(page.overriddenChoices(launch, actual)), ['kv_cache_memory_bytes']);
});

test('ACE-Step has one selector and keeps both Flash tuning and CLI overrides', () => {
  const page = context();
  page.launch = {saved:{mode:'manual',precision:'int8',loop_depth:2}};
  page.DESKTOP_CLIENT = false;
  page.t = (key)=>key;
  page.$('directories-note').dataset = {};
  page.$('launch-step').querySelectorAll = () => [];
  const radios=['flash','ace-step-1.5','ace-step-1.0','yue2'].map(value=>({value}));
  page.document.querySelectorAll = selector => selector.includes('generation-model') ? radios : [];
  vm.runInContext(settings + '\nlaunchPlan=launch; showGenerationModel(launch);', page);
  const model=page.$('launch-model');
  assert.equal(model.value, 'flash');
  assert.equal(radios[0].checked, true);
  radios[1].checked=true;
  radios[1].onchange();
  assert.equal(model.value, 'ace-step-1.5');
  assert.equal(page.$('launch-flash').hidden, true);
  const save=()=>vm.runInContext('launchChoices()', page);
  assert.equal(save().step_lm, '4B');
  assert.equal(save().step_dit, 'xl-sft');
  assert.equal(save().step_vae, 'official');
  page.$('launch-step-vae').value='scragvae';
  model.onchange();
  assert.equal(save().step_vae, 'scragvae');
  assert.match(page.$('step-install').textContent,/--step-vae scragvae$/);
  page.$('launch-step-vae').value='official';
  assert.equal(save().precision, 'int8');
  for (const size of ['2B','4B']) for (const variant of ['sft','turbo']) {
    page.$('launch-step-size').value=size;
    page.$('launch-step-variant').value=variant;
    model.onchange();
    const dit=(size==='4B'?'xl-':'')+variant;
    assert.equal(save().step_dit, dit);
    assert.ok(page.$('step-install').textContent.endsWith('--step-dit '+dit));
  }
  model.value='yue2';
  model.onchange();
  assert.equal(save().model,'yue2');
  assert.equal(page.$('launch-native').hidden,false);
  assert.equal(page.$('launch-step').hidden,true);
  assert.equal(page.$('launch-flash').hidden,true);
  model.value='ace-step-1.0';
  model.onchange();
  assert.equal(save().model,'ace-step-1.0');
  assert.equal(page.$('launch-step10').hidden,false);
  assert.equal(page.$('launch-native').hidden,true);
  assert.equal(page.$('launch-step').hidden,true);
  assert.equal(page.$('launch-flash').hidden,true);
  page.launch.model_source='cli';
  vm.runInContext('showGenerationModel(launch)',page);
  assert.equal(model.disabled,true);
  assert.ok(radios.every(radio=>radio.disabled));
  assert.equal(save().model,undefined);
});

test('the composer identifies the running model independently of pending settings', () => {
  const page = context();
  page.lastInfo = { model: 'flash' };
  const button = page.$('generation-model');
  const details = page.$('model-details');
  const licenses = page.$('model-license-links');
  licenses.dataset = {};
  licenses.replaceChildren = (...items) => { licenses.items = items; };
  page.document.createElement = () => ({});
  vm.runInContext(fs.readFileSync(path.resolve(__dirname, '../../desktop/launcher/licenses.js'), 'utf8'), page);
  button.setAttribute = (key, value) => { button[key] = value; };
  const panel = page.$('model-switcher');
  panel.hidden = true;
  page.$('installed-models').replaceChildren = () => {};
  page.t = key => key;
  page.api = async () => ({ json: () => ({ model_source:'cli' }) });
  const model = source.slice(source.indexOf('function generationModel('), source.indexOf('const wholeSongModel='));
  vm.runInContext(model, page);
  page.showRunningModel({readiness:'warming'});
  assert.equal(button.hidden, true);
  page.showRunningModel({readiness:'ready', lm_backend:'mlx', audio_backend:'mlx', flash_precision:'4-bit'});
  assert.equal(button.textContent, 'Flash');
  assert.match(licenses.items[0].href, /Flash\/blob\/main\/LICENSE$/);
  button.onclick();
  assert.equal(details.textContent, 'Flash LM → DiT → Decoder · MLX · 4-bit');
  assert.equal(button['aria-expanded'], 'true');
  page.showRunningModel({readiness:'ready'});
  assert.equal(button.textContent, 'Flash');
  assert.ok(details.textContent.includes('DiT'));
  assert.equal(panel.hidden, false);
  button.onclick();
  assert.equal(panel.hidden, true);
  for (const [id, label] of [['yue2','YuE2'],['ace-step-1.0','ACE-Step 1.0']]) {
    page.showRunningModel({model:id});
    assert.equal(button.textContent, label);
  }
  for (const xl of [false,true]) for (const variant of ['SFT','Turbo']) {
    const dit = (xl ? 'xl-' : '') + variant.toLowerCase();
    page.showRunningModel({model:'ace-step-1.5', step_dit:dit, step_lm:'0.6B'});
    assert.equal(button.textContent, 'ACE-Step 1.5' + (xl ? ' XL' : '') + ' · ' + variant);
    assert.ok(details.textContent.startsWith('0.6B LM → ' + (xl ? '4B' : '2B')));
  }
  page.showRunningModel({ model:'audiocpp', family:'kokoro_tts', audiocpp:'kokoro', audio_kind:'tts' });
  assert.match(licenses.items[0].href, /audio\.cpp\/blob\/[a-f0-9]{40}\/LICENSE$/);
  assert.match(licenses.items[1].href, /#kokoro_tts$/);
  assert.match(licenses.items[2].href, /espeak-ng/);
});

test('LoRA uses the running model for discovery and retains tuning on load and unload', async () => {
  const page = context();
  const saved = { mode: 'manual', model: 'yue2', precision: 'int8', lora: '/private/a.safetensors', lora_scale: 0.75 };
  const requests = [];
  let restarts = 0;
  Object.assign(page, {
    lastInfo: {model: 'yue2'}, t: key => key, serverText: String,
    reloadAfterRestart() { restarts++; },
    async api(route, data) {
      if (route === '/api/launch') return { json: () => ({saved}) };
      assert.equal(route, '/api/settings');
      if (data) requests.push(data.launch);
      return { json: () => ({ models: '/models', audio: '/audio' }) };
    },
  });
  page.$('lora-dialog').showModal = () => {};
  page.$('lora-path').focus = () => {};
  vm.runInContext(source.slice(source.indexOf('function generationModel('), source.indexOf('const wholeSongModel=')), page);
  await page.$('lora-open').onclick();
  const link = new URL(page.$('lora-community').href);
  assert.equal(link.searchParams.get('search'), 'YuE2 LoRA');
  assert.equal(page.$('lora-path').value, saved.lora);
  assert.equal(page.$('lora-scale').value, 0.75);
  page.$('lora-path').value = ' /new/style.safetensors ';
  page.$('lora-scale').value = '0.5';
  await page.$('lora-form').onsubmit({ preventDefault() {} });
  assert.deepEqual({...requests[0]}, {...saved, lora: '/new/style.safetensors', lora_scale: 0.5});
  await page.$('lora-open').onclick();
  await page.$('lora-remove').onclick();
  assert.equal(requests[1].lora, null);
  assert.equal('lora_scale' in requests[1], false);
  assert.equal(requests[1].precision, 'int8');
  assert.equal(restarts, 2);

  page.lastInfo = { model: 'ace-step-1.5', step_dit: 'xl-sft' };
  await page.$('lora-open').onclick();
  const xl = new URL(page.$('lora-community').href);
  assert.equal(xl.searchParams.get('search'), 'acestep-1.5-xl-sft LoRA');
});

test('only ACE-Step 1.5 offers a streaming choice among additional models', () => {
  const page = context();
  const elements = {
    output: {}, streaming: { checked: true, dataset: {} }, duration: {}, max_duration: {},
    namedItem: () => ({ closest: () => ({}) }),
  };
  page.$('form').elements = elements;
  page.t = () => 'Auto';
  const controls = source.slice(source.indexOf('const wholeSongModel='), source.indexOf('function showModelReadiness'));
  const output = source.slice(source.indexOf('function showOutput()'),source.indexOf('\n}',source.indexOf('function showOutput()'))+2);
  vm.runInContext(controls + '\n' + output, page);
  for (const model of ['ace-step-1.5', 'yue2']) {
    const streaming = model === 'ace-step-1.5';
    // A cached capability from the previous model must not enable playback.
    page.lastInfo = { model, streaming: true };
    page.showGenerationControls(page.lastInfo);
    assert.equal(elements.streaming.disabled,!streaming);
    assert.equal(page.$('streaming-choice').hidden,!streaming);
    assert.equal(elements.streaming.checked,false);
    assert.equal(elements.duration.placeholder, '-1 · Auto');
    assert.equal(elements.duration.min, '-1');
    assert.equal(elements.max_duration.min, model === 'yue2' ? '1' : '10');
    assert.equal(page.$('yue2-plan').disabled, model !== 'yue2');
    if (streaming) {
      elements.streaming.checked = true;
      page.showGenerationControls(page.lastInfo);
      assert.equal(elements.streaming.checked,true);
    }
    assert.equal(page.$('output-choice').hidden,true);
  }
  page.lastInfo = { model:'ace-step-1.0', streaming:false };
  page.showGenerationControls(page.lastInfo);
  assert.equal(elements.streaming.disabled,true);
  assert.equal(page.$('flash-output').hidden,true);
  assert.equal(elements.duration.max,'240');
  assert.equal(elements.duration.placeholder, '-1 · Auto');
});

test('ACE-Step 1.5 playback starts at the end of the first packet without a Flash decoder event', async () => {
  const player = fs.readFileSync(path.resolve(__dirname, '../../web/player.js'), 'utf8');
  const { startsPlayback } = await import('data:text/javascript;base64,' + Buffer.from(player).toString('base64'));
  assert.equal(startsPlayback({}, false, false, 'ace-step-1.5'), false);
  assert.equal(startsPlayback({}, false, true, 'ace-step-1.5'), true);
  for (const model of ['flash', undefined]) {
    assert.equal(startsPlayback({}, false, true, model), false);
    assert.equal(startsPlayback({}, true, true, model), true);
    assert.equal(startsPlayback({retained:true}, false, false, model), true);
  }
});

test('covers use the recording on 1.5 and the score on YuE2', async () => {
  const page = context();
  const slot = source.slice(source.indexOf('// The reference slot in Create'), source.indexOf('$("reference-clear").onclick='));
  page.$('reference').dataset = {};
  page.$('yue2-plan').dataset = {};
  const plan = { value: 'off' };
  page.$('form').elements = { yue2_cot: plan, lyrics: { value: 'Keep my lyrics' } };
  let lookups = 0;
  Object.assign(page, {
    reference: null, lastInfo: { model: 'ace-step-1.5' },
    t: key => key, showGenerate() {}, wholeSongModel: () => true,
    async songScore() {
      lookups++;
      return { abc: 'K:C\nCDEF|', seconds: 32 };
    },
  });
  vm.runInContext(slot, page);
  const song = { id: 'a'.repeat(32), title: 'Source' };
  await page.setReference(song);
  assert.equal(lookups, 0);
  assert.equal(page.reference.direct, true);
  assert.equal(page.$('reference-note').textContent, 'reference.audio');
  page.lastInfo.model = 'yue2';
  await page.setReference(song);
  assert.equal(lookups, 1);
  assert.equal(page.reference.abc, 'K:C\nCDEF|');
  assert.equal(page.reference.direct, false);
  assert.equal(plan.value, 'melody');
  assert.equal(page.$('yue2-direct').disabled, true);
  plan.value = 'full';
  page.showReference();
  assert.equal(plan.value, 'full');
  assert.equal(page.$('form').elements.lyrics.value, 'Keep my lyrics');
  page.reference = null;
  page.applyStatic = () => {};
  page.showReference();
  assert.equal(plan.value, 'off');
  assert.equal(page.$('yue2-direct').disabled, false);
  page.lastInfo.model = 'ace-step-1.0';
  await page.setReference(song);
  assert.equal(page.reference, null);
});

test('quick switching shows installed recipes and waits for explicit confirmation', async () => {
  const page = context();
  const controls = source.slice(source.indexOf('function generationModel('), source.indexOf('const wholeSongModel='));
  const writes = [];
  let restarts = 0;
  let opened = false;
  Object.assign(page, {
    t: key => key,
    serverText: value => value,
    reloadAfterRestart: () => { restarts++; },
    async api(path, data) {
      assert.equal(path, '/api/settings');
      if (data) writes.push(data);
      return { json: () => ({ models:'/existing', audio:'/library' }) };
    },
  });
  vm.runInContext(controls, page);
  const found = {
    flash:true, step10:false, yue2:true,
    step15:[['4B','xl-sft','official'],['0.6B','turbo','scragvae']],
  };
  const launch = {saved:{mode:'manual', staged:true, loop_depth:3, model:'flash'}};
  assert.equal(page.installedChoices(found,{model_source:'cli'}).length,0);
  const choices = page.installedChoices(found,launch);
  assert.deepEqual(Array.from(choices,c=>c.model),['flash','yue2','ace-step-1.5','ace-step-1.5']);
  assert.equal(page.switchLabel(choices[3]),'ACE-Step 1.5 · Turbo · 0.6B LM · ScragVAE');
  const dialog = page.$('switch-dialog');
  dialog.showModal = () => { opened=true; };
  dialog.close = () => { opened=false; };
  page.confirmSwitch(choices[3],launch);
  assert.equal(opened,true);
  page.$('switch-cancel').onclick();
  assert.equal(opened,false);
  assert.equal(writes.length,0);
  page.confirmSwitch(choices[2],launch);
  await page.$('switch-confirm').onclick();
  assert.equal(restarts,1);
  assert.deepEqual(JSON.parse(JSON.stringify(writes)),[{
    models:'/existing', audio:'/library',
    launch:{mode:'manual', staged:true, loop_depth:3, model:'ace-step-1.5',
      step_lm:'4B', step_dit:'xl-sft', step_vae:'official'},
  }]);
  assert.equal(launch.saved.model,'flash');
});

test('YuE2 uses the same segmented radio controls as Flash and sends the backend mode names', () => {
  const html = fs.readFileSync(path.resolve(__dirname, '../../web/index.html'), 'utf8');
  const group = html.match(/<fieldset class="segment" id="yue2-plan" hidden disabled[\s\S]+?<\/fieldset>/)[0];
  const radios = [...group.matchAll(/type="radio" name="yue2_cot" value="(\w+)"([^>]*)>/g)];
  assert.deepEqual(radios.map(match=>match[1]),['full','melody','off']);
  assert.deepEqual(radios.filter(match=>match[2].includes('checked')).map(match=>match[1]),['full']);
  assert.match(radios[2][2], /id="yue2-direct"/);
});

test('audio.cpp respects the pin, saved build, compiled families and CLI ownership', () => {
  const page = context();
  const controls = source.slice(source.indexOf('function installedChoices('), source.indexOf('function switchLabel('));
  vm.runInContext(controls, page);
  const found = {
    flash:true, step15:[],
    audiocpp:{
      recommended:'stable', versions:['stable','other'],
      models:{voice:'tts', rain:'sfx', pop:'music'},
      supported:{stable:['pop','voice'], other:['rain']},
    },
  };
  const choices = launch => Array.from(page.installedChoices(found,launch), c=>c.audiocpp||c.model);
  assert.deepEqual(choices({}), ['flash','pop','voice']);
  assert.deepEqual(choices({saved:{audiocpp_version:'other'}}), ['flash','rain']);
  assert.deepEqual(choices({model_source:'cli'}), []);
  found.audiocpp.versions=['other'];
  assert.deepEqual(choices({}), ['flash']);
});

test('task previews only offer matching models and do not restart the service', async () => {
  const page = context();
  const rows = [];
  const calls = [];
  const inventory = {
    flash: true, step15: [],
    audiocpp: {
      recommended: 'stable', versions: ['stable'],
      models: {supertonic: 'tts', 'moss-sfx': 'sfx'},
    },
  };
  Object.assign(page, {
    DESKTOP_CLIENT: true, t: key => key, serverText: String,
    async api(path, data) {
      calls.push([path, data]);
      return {json: () => path === '/api/launch' ? {model: 'flash'} : inventory};
    },
  });
  page.document.querySelector = () => null;
  page.document.createElement = tag => ({
    tag, append(value) { this.textContent = value; },
  });
  page.$('generation-model').setAttribute = () => {};
  Object.assign(page.$('installed-models'), {
    replaceChildren() { rows.length = 0; },
    append(row) { rows.push(row); },
  });
  vm.runInContext(source.slice(source.indexOf('function generationModel('),
    source.indexOf('const wholeSongModel=')), page);
  for (const [task, name] of [['tts', 'Supertonic 3'], ['sfx', 'MOSS SoundEffect v2']]) {
    await page.openTaskModels(task, true);
    assert.deepEqual(rows.map(row => row.textContent), ['audio.cpp', name]);
    assert.equal(page.$('add-task-model').hidden, false);
  }
  assert.equal(calls.length, 4);
  assert.ok(calls.every(([path, data]) => !data && ['/api/launch', '/api/models/installed'].includes(path)));
});

test('speech and effects use the model fields and keep their drafts apart', () => {
  const page = context();
  const controls = source.slice(source.indexOf('const draftKey='), source.indexOf('function showModelReadiness('));
  const label = {dataset:{}};
  function element() {
    const row={querySelector:()=>label};
    return {dataset:{},value:'',closest:()=>row, append(){},add(){}};
  }
  const form=page.$('form');
  form.elements={caption:element(),lyrics:element(),duration:element(),max_duration:element(),seed:element()};
  const entries = new Map([['acemusic-restart-draft-tts', JSON.stringify({caption:'hello',lyrics:'',seed:'7'})]]);
  Object.assign(page, {
    t:key=>key,language:'en',
    sessionStorage:{getItem:key=>entries.get(key)||null,removeItem:key=>entries.delete(key)},
  });
  page.document.createElement=element;
  page.$('compose-title').dataset={};
  const fields=page.$('audio-task-fields');
  let inputs=[];
  Object.assign(fields,{
    dataset:{},replaceChildren(){inputs=[];},append(){},
    querySelectorAll:()=>inputs,
  });
  page.document.createElement=tag=>{
    const control=element();
    if(tag==='input') inputs.push(control);
    return control;
  };
  vm.runInContext(controls,page);
  page.restoreTaskDraft('sfx');
  assert.equal(form.elements.caption.value,'');
  const effect={
    audiocpp:'rain',audio_kind:'sfx',supports_duration:true,duration_max:30,
    audiocpp_fields:{negative_prompt:{type:'string',max_length:512}},
  };
  page.audioTaskFields(effect);
  assert.equal(label.textContent,'task.effect');
  assert.equal(form.elements.lyrics.disabled,true);
  assert.equal(page.$('plan-editor').hidden,false);
  assert.equal(form.elements.duration.max,'30');
  inputs[0].value='speech';
  page.audioTaskFields(effect);
  assert.equal(page.audioTaskOptions().negative_prompt,'speech');
  page.restoreTaskDraft('tts');
  assert.equal(form.elements.caption.value,'hello');
  page.audioTaskFields({
    audiocpp:'voice',audio_kind:'tts',
    audiocpp_fields:{speed:{type:'float',min:0.5,max:2,default:1.05}},
  });
  assert.equal(label.textContent,'task.text');
  assert.equal(page.$('plan-editor').hidden,true);
  assert.equal(page.audioTaskOptions().speed,1.05);
  assert.equal(page.audioTaskOptions().negative_prompt,undefined);
  page.audioTaskFields({audiocpp:'song',audio_kind:'music',supports_lyrics:true});
  assert.equal(form.elements.lyrics.disabled,false);
  assert.equal(page.$('random').hidden,false);
});

test('a restored model reports the failed switch and the available service log', () => {
  const page = context();
  const notices = [];
  vm.runInContext(settings, page);
  Object.assign(page, {
    error: text => notices.push(text),
    t: (key, values) => values ? values.path : key,
    showGenerationModel() {},
    showServiceLog() {},
    renderRuntime() {},
    lastInfo: null,
  });
  vm.runInContext('showLaunch({model_restored:true, log:"/tmp/service.log"})', page);
  vm.runInContext('showLaunch({model_restored:true})', page);
  vm.runInContext('showLaunch({})', page);
  assert.deepEqual(notices, ['model.restored /tmp/service.log', 'model.restored']);
});
