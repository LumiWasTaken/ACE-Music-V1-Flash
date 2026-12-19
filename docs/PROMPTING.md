# Prompting ACE Music V1 Flash

A song is made from two pieces of text: a **description** (the caption) of how it should sound, and optional **lyrics** with section tags. This page explains what the model reads, how to write each part, and which settings take over when wording is not enough.

The 200 built-in examples (`acemusic examples`, `acemusic/data/examples.json`) are the best reference: they cover 30 languages and 40 instrumentals, and they are the prompts of the ACE Music SongBench in [Results](RESULTS.md). Start from one that is close to what you want and change it.

## What the model reads

The language model receives exactly this (`acemusic/lm/contract.py`):

```text
# Caption
{your description}

# Lyric
{your lyrics, each line stripped of leading and trailing spaces}
```

It then writes a **plan**: tempo, key, metre, duration, language and its own restatement of the caption. After that it writes an optional score in ABC notation and then the music. Everything after the plan follows the plan, so a song goes where its plan goes. On the terminal `acemusic run` shows the plan as soon as it is written. Afterwards it is in `acemusic show ID --json`.

Two limits apply:

- The description is required. Description and lyrics together may be at most **4,096 characters**.
- Lyrics that are empty, or that contain only tags such as `[Intro]` or `[Guitar Solo]`, become `[Instrumental]`: the song has no sung words.

## The description

Say what a listener would hear. The training captions were written that way: genre, instruments, voice, mood, structure and sound of the mix. Good descriptions in the examples use one of two forms, and both work.

**A paragraph**:

```text
Classic barroom country: bright lead, shuffling drums and upright-style bass walking on the 2 and 4.
Fiddle answers the vocal lines, steel guitar swells in the turnarounds. Male vocals, tight stacked
harmonies on the hook. Energy builds from toe-tap to full line-dance by the final chorus.
```

**A list of tags**:

```text
Retrowave, punch drums, crunch guitars, female expressive vocal, background voices,
brass orchestra, saxophone solo, electric guitar solo, staccato strings
```

What to include, roughly in order of effect:

1. **Genre and style.** Be specific: "honky tonk", "synthwave", "metalcore" or "bossa nova" says more than "rock" or "electronic". A blend works ("ambient with chiptune undertones").
2. **Voice.** Gender, register and manner: "soft female vocal", "male tenor, belted chorus", "breathy whispered vocal", "gospel choir backing". For an instrumental, say "instrumental" and leave the lyrics empty.
3. **Instruments.** Name the ones that carry the song ("fingerpicked acoustic guitar, upright bass, brushed drums"). Unusual instruments work if named plainly ("oud, guzheng, pan flute").
4. **Mood and energy.** "warm", "melancholic", "confident and forward-moving", and how it changes ("builds to a powerful final chorus").
5. **Production.** "lo-fi", "clean modern drums", "wide, spacious mix", "vinyl crackle".
6. **Tempo.** "96 BPM" or "slow ballad tempo". Words in the description are a hint. To fix the tempo, use the setting described under [Settings that override the text](#settings-that-override-the-text).

The examples' descriptions run from about 30 to 600 characters, with a median of about 350. A sentence or two of concrete detail is usually enough. A long description leaves less room for lyrics within the 4,096-character limit.

Tips:

- Describe the sound rather than naming a reference artist. The training captions describe what is heard, so concrete words about the sound are what the model has learned to follow.
- Avoid contradictions such as "slow, high-energy dance track". The plan settles them one way, and not always the way you meant.
- The description can be in any language, but the examples and the training captions are mostly English. English descriptions with lyrics in the song's language are the safest combination.

## Lyrics

Write lyrics as lines, grouped into sections, each section starting with a tag in square brackets:

```text
[Intro - Driving Piano Rhythm, Clean Drums]
Hey hey hey hey

[Verse 1 - Male Lead, Tight Bass, Piano Comping]
今天就要出发
鼓点已经敲响

[Pre-Chorus - Guitar Accents, Snare Build]
不用想太多 也不必解释

[Chorus - Full Band, Confident Male Vocals, Bright Guitars]
今天就要出发 让步伐来回答

[Guitar Solo - Electric Guitar, Punch Drums]

[Outro - Piano Fades Out]
```

### Section tags

The tags most used in the examples are `[Intro]`, `[Verse 1]`, `[Verse 2]`, `[Pre-Chorus]`, `[Chorus]`, `[Post-Chorus]`, `[Bridge]`, `[Breakdown]`, `[Instrumental Break]`, `[Guitar Solo]`, `[Interlude]`, `[Final Chorus]` and `[Outro]`.

- **Add a short arrangement note after a dash**: `[Chorus - Full Band, Stacked Harmonies]`, `[Verse 1 - Whispered Female Vocal, Piano Only]`. This is how the training lyrics were tagged, and it is the most direct way to shape each part of a song: where the drums come in, who sings, where the solo goes.
- **Sections without lines are instrumental passages**: `[Guitar Solo - Twangy Telecaster Lick]` on its own line gives a solo there.
- **Number repeated verses** (`[Verse 1]`, `[Verse 2]`) and repeat the chorus words where the chorus returns. The model sings what is written; it does not repeat a chorus you wrote once.
- **Instrumentals** can still have a structure: a list of tags with no sung lines, as in the example below, sets the order of the sections.

```text
[Intro - Talkbox Synth Lead over Filtered Beat]

[Groove A - Driving G-Funk Beat, Rolling Bass]

[Hook - Bright Synth Whistle Lead, Claps]

[Breakdown - Bass and Kick Only]

[Outro - Beat Drops Out, Synth Tail]
```

### Lines

- Write sung lines as they should be sung: one phrase per line, in the language of the song. The model detects the language from the lyrics and writes it into the plan; the song can be in any of about 30 languages.
- Background vocals and ad-libs go in parentheses: `(Aaaah-ah-ah)`, `(oh yeah)`.
- Vocalizations are written out: `Whoo-ee!`, `Aaaaah`, `Na na na`.
- Keep lines singable: lines of similar length within a section, and no very long lines. A line that is too long is rushed.
- Leave out stage directions that are not tags, and characters that are not meant to be sung, such as numbering or emoji.

### Length

The amount of lyrics and the number of sections drive the length of the song when no duration is given: the plan picks a duration that fits what is written, at least 30 seconds. With `--duration`, write roughly as many lyrics as fit: a 3-minute pop song usually has two verses, a pre-chorus, two or three choruses and a bridge. Lyrics that do not fit the duration may be rushed or not all sung; lyrics that are too short leave long instrumental passages.

## Settings that override the text

Words in the description are suggestions to the plan. These settings write the value into the plan directly, so everything after it follows:

| What | Command line | HTTP API / web page |
| --- | --- | --- |
| Length | `--duration 180` (seconds, up to 600) | `duration`, `max_duration` |
| Tempo | | `bpm` |
| Key | | `keyscale`, spelled `"B♭ major"` or `"F# minor"` |
| Metre | | `timesignature`, the beats per bar (`3`, `4`, `6`) |
| Score first | `--abc` | `abc: true` |
| Follow a score | `--score song.abc` | `score` |
| Seed | `--seed 42` | `seed` |

The web page has fields for all of these under its options. [API](API.md) lists every field.

- Fix the tempo, key or metre when they matter, rather than describing them in words.
- The model can end a song a little before the requested duration; the result reports the actual length.
- **`--abc`** writes a score (melody and chords in ABC notation) before the music. The score can be saved as `.abc`, MIDI or MusicXML, and it can be edited and given back with `--score` to keep a melody while changing the style.
- **Seeds.** Each seed is a different song for the same prompt. When a prompt is nearly right, try a few seeds before rewriting it. A seed reproduces a song only with the same weights, backend, precision and concurrency.
- **Sampling** (`sampling` in the HTTP API and the web page) is set per stage: plan, score and music. The defaults are the evaluated settings; change them only to experiment. A lower music temperature gives safer, more repetitive songs; a higher one gives more variety and more mistakes.

## Covers and retakes

- **Cover** (`--cover song.mp3`): the original's melody and chords are kept through its score, and everything else comes from your description. Describe the new style, voice and instruments only; the cover takes the original's length, and its lyrics when you give none. See [Covers](COVER.md).
- **Retake** (`acemusic retake ID --at 30`): keeps the song up to that point and writes the rest again with a new seed. Use it when a song starts well and goes wrong later.

## Checklist

- [ ] The description names the genre, voice, main instruments and mood, without contradictions.
- [ ] The lyrics are in sections with tags, and the main sections have short arrangement notes.
- [ ] Repeated choruses are written out each time.
- [ ] There are enough lyrics for the length you want, or you set `--duration`.
- [ ] Tempo, key or metre that must be exact are set as values, not words.
- [ ] Description and lyrics together are under 4,096 characters.
- [ ] Try several seeds before rewriting a prompt that is nearly right.
