// Edit a score on the piano roll without a canvas or a sound device.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const test = require('node:test');

const web = path.resolve(__dirname, '../../web');
globalThis.ABCJS = require(path.join(web, 'vendor/abcjs-basic-min.js'));
globalThis.ResizeObserver = class { observe() {} };
globalThis.devicePixelRatio = 1;

async function open(source) {
  const script = fs.readFileSync(path.join(web, 'score.js'));
  const { Score } = await import('data:text/javascript;base64,' + script.toString('base64'));
  const handlers = {};
  const canvas = {
    clientWidth: 0, clientHeight: 0,
    addEventListener(type, handler) { handlers[type] = handler; },
    getBoundingClientRect: () => ({ left: 0, top: 0, width: 800, height: 280 }),
  };
  const score = new Score(canvas, () => {}, () => {}, assert.fail);
  score.update(source, true);
  return Object.assign(score, { handlers });
}
const header = key => `X:1\nM:4/4\nL:1/4\nQ:1/4=120\nK:${key}\n`;
const heard = score => score.model.notes.filter(note => note.startChar >= 0).map(note => note.pitch);

for (const [name, key, body, edit, expected, pitches] of [
  ['raising a note', 'C', 'C D C C|C4|', [0, 'pitch', 61], '^C D =C C|C4|', [61, 62, 60, 60, 60]],
  ['lowering a note of the key', 'D', 'F E F A|F4|', [0, 'pitch', 65], '=F E ^F A|F4|', [65, 64, 66, 69, 66]],
  ['moving off a sharp', 'C', '^C D C C|C4|', [0, 'pitch', 64], '=E D ^C C|C4|', [64, 62, 61, 61, 60]],
  ['deleting a flat', 'C', '_B A B G|B4|', [0, 'delete', 0], 'z A _B G|B4|', [69, 70, 67, 71]],
  ['moving a sharp later', 'C', '^C C D C|C4|', [0, 'move', 1], '^C ^C D C|C4|', [61, 61, 62, 61, 60]],
  ['moving a sharp into another bar', 'C', '^C D C E|C D C E|', [0, 'move', 2], 'D ^C E|^C =C D C E|', [62, 61, 64, 61, 60, 62, 60, 64]],
  ['a chord with a name', 'C', 'C D "C/G"[CEG] C|', [0, 'pitch', 61], '^C D "C/G"[=CEG] C|', [61, 62, 60, 64, 67, 60]],
  ['a note with its own accidental', 'C', 'C D ^C C|', [0, 'pitch', 59], '=B, D ^C C|', [59, 62, 61, 61]],
  ['nothing else to change', 'C', 'C D E C|', [1, 'pitch', 65], 'C =F E C|', [60, 65, 64, 60]],
]) test(`a piano roll edit keeps the pitch of the other notes in the bar: ${name}`, async () => {
  const score = await open(header(key) + body + '\n');
  score.edit(score.model.notes[edit[0]], edit[1], edit[2]);
  assert.deepEqual(heard(score), pitches);
  assert.equal(score.source, header(key) + expected + '\n');
});

test('a note added by a double click keeps the pitch of the other notes in the bar', async () => {
  const score = await open(header('C') + 'C D C C|C4|\n');
  // The empty roll shows 8 seconds and the 28 semitones from 48 to 75.
  Object.assign(score, { duration: 8, high: 75, rows: 28 });
  score.handlers.dblclick({ clientX: 30, clientY: (75 - 61) * 10 + 5 });
  assert.deepEqual(heard(score), [60, 61, 62, 60, 60, 60]);
  assert.equal(score.source, header('C') + 'C ^C D =C C|C4|\n');
});

test('a note is not moved onto a grace note, which has no place in the source', async () => {
  const score = await open(header('C') + 'C D {d}E F|\n');
  const note = score.model.notes[0];
  score.edit(note, 'move', 1);
  assert.equal(score.source, header('C') + 'D C {d}E F|\n');
});

test('an accidental does not change a later grace note', async () => {
  const score = await open(header('C') + 'C D {C}E C|\n');
  score.edit(score.model.notes[0], 'pitch', 61);
  assert.deepEqual(score.model.notes.map(note => note.pitch), [61, 62, 60, 64, 60]);
  assert.equal(score.source, header('C') + '^C D {=C}E C|\n');
});

test('a partial tie keeps the new accidental on the sounding chord member', async () => {
  const score = await open(header('C') + '^C D E [F-G]|[FC] C D E|\n');
  score.edit(score.model.notes[0], 'move', 2);
  assert.deepEqual(heard(score), [62, 64, 65, 67, 61, 60, 60, 62, 64]);
  assert.equal(score.source, header('C') + 'D E [F-G]|^C [F=C] C D E|\n');
});
