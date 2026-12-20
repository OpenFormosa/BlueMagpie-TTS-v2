# Markup

Inline markup controls timing, emphasis and pronunciation. Brackets mark a span, braces give its attributes; attributes
can be combined (`[行]{hang2 重}`) and spans can be nested.

| Markup | Meaning |
|---|---|
| `[文字]{1.5s}` | the span takes exactly 1.5 s |
| `[文字]{x1.3}` | the span is 1.3 × as long as it would be (`x0.8` = faster) |
| `[字]{重}`, `[字]{重重}` | emphasis, two strengths (also `!` and `!!`): longer and marked as prominent |
| `{0.5s}` | a pause of exactly 0.5 s |
| `{@3.2s}` | the speech that follows starts 3.2 s after the beginning (dubbing cue) |
| `{@3.2-5.0s}` | … and must be finished by 5.0 s (subtitle cue); see `fit` in [inference.md](inference.md) |
| `[行]{hang2}`, `[銀行]{yin2 hang2}` | Mandarin reading in pinyin with tone digit (5 or 0 = neutral), one syllable per character |
| `[行]{ㄏㄤˊ}` | the same in zhuyin |
| `[多謝]{台:to-siā}` | the span is said in Taiwanese with this Tâi-lô reading (tone marks or digits: `to1-sia7`; also `{tl:...}`) |
| `[台語]…` | Taiwanese speech ([taiwanese.md](taiwanese.md)) |

A span fixes the length of its own phones only. The pause slots between two spans, and around a span, are still planned
by the timing model, which may put a pause there. To reproduce a timing exactly, for example one taken from a recording
by forced alignment, write every gap yourself, including the gaps without a pause: `{0.00s}`.

```python
eng.synth('[今]{0.21s}{0.00s}[天]{0.18s}{0.00s}[天]{0.20s}{0.00s}[氣]{0.24s}{0.15s}[很]{0.19s}{0.00s}[好]{0.30s}。')
```

On 5 recordings timed this way (2026-12-20), spans alone came out up to 24 % longer than the recording, because the
timing model added pauses between characters; with `{0.00s}` in every gap the output was within 0 to 5 % of the
recording's speech length.

Durations are planned in 10 ms steps and rendered in 20 ms frames: cue starts are exact, span lengths exact to 10 ms,
and `duration=` makes the whole output exactly that long.

A chunk ends with at least 0.3 s of silence, so that its last syllable can fade out; the last 0.1 s of it fades to zero
(`end_pause` in [inference.md](inference.md)). A pause written at the very end (`…。{0.5s}`) sets that silence instead,
as written.

The Mandarin front end reads 唸 as 念 (niàn, the Taiwan reading; its dictionary only has diàn). A reading in the markup
still wins: `[唸]{dian4}`. `Engine(read_as={})` turns this off.

## Examples

```python
eng.synth('這件事[非常]{重}重要，{0.5s}請把[銀行]{yin2 hang2}的資料[再確認一次]{1.5s}。')
eng.synth('{@0.0-2.0s}第一句字幕。{@2.5-4.0s}第二句字幕。')        # subtitle cues
eng.synth('這家店的滷肉飯真的[好食]{台:hó-tsia̍h}，下次再來。')     # one Taiwanese word in a Mandarin sentence
eng.synth('他[還]{hai2}沒[還]{huan2}錢。')                          # polyphones
```

## Numbers

Digits are read by a small head on the LM states that decides between place-value reading (一千兩百八十) and digit by
digit (一二八零) from context; decimals and percentages are spelled by rule. In Taiwanese, numbers are read as
numerals in Taiwanese.
