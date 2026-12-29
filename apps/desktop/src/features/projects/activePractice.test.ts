import { describe, expect, it } from "vitest";
import type { ChordSegmentSchema, LyricsSegmentSchema } from "../../lib/api";
import { barsFromBeats, type AnalysisTimingBeat } from "../../lib/timingGrid";
import { activePracticeAt } from "./activePractice";

function chord(startSeconds: number, endSeconds: number, label: string): ChordSegmentSchema {
  return {
    confidence: 0.9,
    end_seconds: endSeconds,
    label,
    pitch_class: null,
    quality: null,
    start_seconds: startSeconds,
  };
}

const beats: AnalysisTimingBeat[] = [
  { index: 0, seconds: 0, bar_index: 0, beat_in_bar: 1 },
  { index: 1, seconds: 0.5, bar_index: 0, beat_in_bar: 2 },
  { index: 2, seconds: 1.0, bar_index: 0, beat_in_bar: 3 },
  { index: 3, seconds: 1.5, bar_index: 0, beat_in_bar: 4 },
  { index: 4, seconds: 2.0, bar_index: 1, beat_in_bar: 1 },
  { index: 5, seconds: 2.5, bar_index: 1, beat_in_bar: 2 },
  { index: 6, seconds: 3.0, bar_index: 1, beat_in_bar: 3 },
  { index: 7, seconds: 3.5, bar_index: 1, beat_in_bar: 4 },
];
const bars = barsFromBeats(beats, 4, 4);
const chords: ChordSegmentSchema[] = [chord(0, 2, "G"), chord(2, 4, "D")];
const lyrics: LyricsSegmentSchema[] = [
  {
    end_seconds: 2,
    start_seconds: 0,
    text: "Hello world",
    words: [
      { confidence: 0.9, end_seconds: 1, start_seconds: 0, text: "Hello" },
      { confidence: 0.9, end_seconds: 2, start_seconds: 1, text: "world" },
    ],
  },
  {
    end_seconds: 4,
    start_seconds: 2,
    text: "Again now",
    words: [
      { confidence: 0.9, end_seconds: 3, start_seconds: 2, text: "Again" },
      { confidence: 0.9, end_seconds: 4, start_seconds: 3, text: "now" },
    ],
  },
];

describe("activePracticeAt", () => {
  it("resolves chord, lyric, word and bar together for a given time", () => {
    expect(activePracticeAt({ bars, chords, lyrics, playbackTimeSeconds: 0.5 })).toEqual({
      chordIndex: 0,
      lyricIndex: 0,
      wordIndex: 0,
      barIndex: 0,
    });
    expect(activePracticeAt({ bars, chords, lyrics, playbackTimeSeconds: 1.25 })).toEqual({
      chordIndex: 0,
      lyricIndex: 0,
      wordIndex: 1,
      barIndex: 0,
    });
    expect(activePracticeAt({ bars, chords, lyrics, playbackTimeSeconds: 2.1 })).toEqual({
      chordIndex: 1,
      lyricIndex: 1,
      wordIndex: 0,
      barIndex: 1,
    });
  });

  it("keeps every lane on the same clock across a seek", () => {
    // Jumping from 0.5s to 3.25s must move all lanes in a single evaluation.
    const before = activePracticeAt({ bars, chords, lyrics, playbackTimeSeconds: 0.5 });
    const after = activePracticeAt({ bars, chords, lyrics, playbackTimeSeconds: 3.25 });
    expect(before.barIndex).toBe(0);
    expect(after).toEqual({
      chordIndex: 1,
      lyricIndex: 1,
      wordIndex: 1,
      barIndex: 1,
    });
  });

  it("returns -1 for every lane when all data is missing", () => {
    expect(activePracticeAt({ bars: [], chords: [], lyrics: [], playbackTimeSeconds: 1 })).toEqual({
      chordIndex: -1,
      lyricIndex: -1,
      wordIndex: -1,
      barIndex: -1,
    });
  });

  it("tolerates missing layers (bars only, chords only, lyrics only)", () => {
    expect(activePracticeAt({ bars, chords: [], lyrics: [], playbackTimeSeconds: 2.5 })).toEqual({
      chordIndex: -1,
      lyricIndex: -1,
      wordIndex: -1,
      barIndex: 1,
    });
    expect(activePracticeAt({ bars: [], chords, lyrics: [], playbackTimeSeconds: 2.5 })).toEqual({
      chordIndex: 1,
      lyricIndex: -1,
      wordIndex: -1,
      barIndex: -1,
    });
    expect(activePracticeAt({ bars: [], chords: [], lyrics, playbackTimeSeconds: 1.5 })).toEqual({
      chordIndex: -1,
      lyricIndex: 0,
      wordIndex: 1,
      barIndex: -1,
    });
  });

  it("treats non-finite playback time as 0 rather than throwing", () => {
    expect(
      activePracticeAt({ bars, chords, lyrics, playbackTimeSeconds: Number.NaN }),
    ).toEqual({ chordIndex: 0, lyricIndex: 0, wordIndex: 0, barIndex: 0 });
  });

  it("handles a pickup bar as bar index 0", () => {
    const pickupBars = barsFromBeats(
      [
        { index: 0, seconds: 0.5, bar_index: 0, beat_in_bar: 3 },
        { index: 1, seconds: 1.0, bar_index: 0, beat_in_bar: 4 },
        { index: 2, seconds: 1.5, bar_index: 1, beat_in_bar: 1 },
        { index: 3, seconds: 2.0, bar_index: 1, beat_in_bar: 2 },
      ],
      4,
      2.5,
    );
    expect(
      activePracticeAt({
        bars: pickupBars,
        chords: [],
        lyrics: [],
        playbackTimeSeconds: 0.75,
      }).barIndex,
    ).toBe(0);
    expect(
      activePracticeAt({
        bars: pickupBars,
        chords: [],
        lyrics: [],
        playbackTimeSeconds: 1.75,
      }).barIndex,
    ).toBe(1);
  });
});
