import { describe, expect, it } from "vitest";
import {
  barIndexAt,
  barsFromBeats,
  countInIntervalsForTiming,
  isPickupBar,
  nextTimedBeatIndex,
  normalizeAnalysisTimingGrid,
  normalizeLoopAlignmentMode,
  snapLoopPointToTiming,
  type AnalysisTimingBeat,
  type AnalysisTimingGrid,
} from "./timingGrid";

const timingGrid: AnalysisTimingGrid = {
  beats_per_bar: 4,
  meter: "4/4",
  source: "detected",
  downbeat_source: "source",
  downbeat_confidence: 0.82,
  meter_confidence: 0.91,
  beats: [
    { index: 0, seconds: 0, bar_index: 0, beat_in_bar: 1 },
    { index: 1, seconds: 0.48, bar_index: 0, beat_in_bar: 2 },
    { index: 2, seconds: 1.01, bar_index: 0, beat_in_bar: 3 },
    { index: 3, seconds: 1.5, bar_index: 0, beat_in_bar: 4 },
    { index: 4, seconds: 2.04, bar_index: 1, beat_in_bar: 1 },
  ],
  bars: [
    { index: 0, start_seconds: 0, end_seconds: 2.04 },
    { index: 1, start_seconds: 2.04, end_seconds: 4 },
  ],
};

describe("timing grid helpers", () => {
  it("normalizes loop modes and timing payloads", () => {
    expect(normalizeLoopAlignmentMode("beat")).toBe("beat");
    expect(normalizeLoopAlignmentMode("bad")).toBe("free");
    expect(normalizeAnalysisTimingGrid(timingGrid)?.beats).toHaveLength(5);
    expect(normalizeAnalysisTimingGrid({ beats: [], bars: [] })).toBeNull();
  });

  it("snaps loop points to beats or bars when timing exists", () => {
    expect(snapLoopPointToTiming(0.52, "free", timingGrid)).toBe(0.52);
    expect(snapLoopPointToTiming(0.52, "beat", timingGrid)).toBe(0.48);
    expect(snapLoopPointToTiming(1.8, "bar", timingGrid)).toBe(2.04);
    expect(snapLoopPointToTiming(1.8, "bar", null)).toBe(1.8);
  });

  it("uses local beat intervals for count-in timing", () => {
    const intervals = countInIntervalsForTiming({
      clickCount: 4,
      fallbackBeatSeconds: 0.5,
      sourceTempoBpm: 120,
      startTimeSeconds: 2.04,
      targetTempoBpm: 120,
      timingGrid,
    });
    expect(intervals[0]).toBeCloseTo(0.48, 3);
    expect(intervals[1]).toBeCloseTo(0.53, 3);
    expect(intervals[2]).toBeCloseTo(0.49, 3);
    expect(intervals[3]).toBeCloseTo(0.54, 3);
  });

  it("rejects doubled source gaps and keeps valid local variation", () => {
    const variedGrid: AnalysisTimingGrid = {
      ...timingGrid,
      beats: [
        { index: 0, seconds: 0, bar_index: 0, beat_in_bar: 1 },
        { index: 1, seconds: 0.48, bar_index: 0, beat_in_bar: 2 },
        { index: 2, seconds: 1.48, bar_index: 0, beat_in_bar: 3 },
        { index: 3, seconds: 1.99, bar_index: 0, beat_in_bar: 4 },
        { index: 4, seconds: 2.49, bar_index: 1, beat_in_bar: 1 },
      ],
    };
    const intervals = countInIntervalsForTiming({
        clickCount: 4,
        fallbackBeatSeconds: 0.5,
        sourceTempoBpm: 120,
        startTimeSeconds: 2.49,
        targetTempoBpm: 120,
        timingGrid: variedGrid,
      });
    expect(intervals[0]).toBeCloseTo(0.48, 6);
    expect(intervals[1]).toBeCloseTo(0.5, 6);
    expect(intervals[2]).toBeCloseTo(0.51, 6);
    expect(intervals[3]).toBeCloseTo(0.5, 6);
  });

  it("uses source BPM for validation and scales accepted gaps to displayed tempo", () => {
    const fastGrid: AnalysisTimingGrid = {
      ...timingGrid,
      beats: [
        { index: 0, seconds: 0, bar_index: 0, beat_in_bar: 1 },
        { index: 1, seconds: 0.24, bar_index: 0, beat_in_bar: 2 },
        { index: 2, seconds: 0.5, bar_index: 0, beat_in_bar: 3 },
        { index: 3, seconds: 0.75, bar_index: 0, beat_in_bar: 4 },
      ],
    };
    expect(
      countInIntervalsForTiming({
        clickCount: 3,
        fallbackBeatSeconds: 0.5,
        sourceTempoBpm: 240,
        startTimeSeconds: 0.75,
        targetTempoBpm: 120,
        timingGrid: fastGrid,
      }),
    ).toEqual([0.48, 0.52, 0.5]);
  });

  it("fills pre-song intervals from beat gaps without treating intro silence as a beat", () => {
    const introGrid: AnalysisTimingGrid = {
      ...timingGrid,
      beats: [
        { index: 0, seconds: 4, bar_index: 0, beat_in_bar: 1 },
        { index: 1, seconds: 4.5, bar_index: 0, beat_in_bar: 2 },
        { index: 2, seconds: 5, bar_index: 0, beat_in_bar: 3 },
      ],
    };
    expect(
      countInIntervalsForTiming({
        clickCount: 4,
        fallbackBeatSeconds: 0.5,
        sourceTempoBpm: 120,
        startTimeSeconds: 0,
        targetTempoBpm: 120,
        timingGrid: introGrid,
      }),
    ).toEqual([0.5, 0.5, 0.5, 0.5]);
  });

  it("finds the next timed beat without rescheduling old beats", () => {
    expect(
      nextTimedBeatIndex({
        lastPlaybackTimeSeconds: null,
        lastScheduledBeatIndex: null,
        playbackTimeSeconds: 0.5,
        timingGrid,
      }),
    ).toBe(2);
    expect(
      nextTimedBeatIndex({
        lastPlaybackTimeSeconds: 0.5,
        lastScheduledBeatIndex: 2,
        playbackTimeSeconds: 0.51,
        timingGrid,
      }),
    ).toBe(3);
  });

  it("resets scheduled beat lookup after a backward seek", () => {
    expect(
      nextTimedBeatIndex({
        lastPlaybackTimeSeconds: 1.5,
        lastScheduledBeatIndex: 3,
        playbackTimeSeconds: 0.49,
        timingGrid,
      }),
    ).toBe(2);
  });

  it("resets scheduled beat lookup after a forward seek", () => {
    expect(
      nextTimedBeatIndex({
        lastPlaybackTimeSeconds: 0.51,
        lastScheduledBeatIndex: 2,
        playbackTimeSeconds: 2.04,
        timingGrid,
      }),
    ).toBe(4);
  });
});

describe("barsFromBeats", () => {
  it("segments bars by downbeats from beat timestamps", () => {
    const bars = barsFromBeats(timingGrid.beats, 4, 4);
    expect(bars).toEqual([
      { index: 0, start_seconds: 0, end_seconds: 2.04, is_pickup: false },
      { index: 1, start_seconds: 2.04, end_seconds: 4, is_pickup: false },
    ]);
  });

  it("flags a leading partial bar as a pickup when the first beat is not beat 1", () => {
    const pickupBeats: AnalysisTimingBeat[] = [
      { index: 0, seconds: 0.5, bar_index: 0, beat_in_bar: 3 },
      { index: 1, seconds: 1.0, bar_index: 0, beat_in_bar: 4 },
      { index: 2, seconds: 1.5, bar_index: 1, beat_in_bar: 1 },
      { index: 3, seconds: 2.0, bar_index: 1, beat_in_bar: 2 },
      { index: 4, seconds: 2.5, bar_index: 1, beat_in_bar: 3 },
      { index: 5, seconds: 3.0, bar_index: 1, beat_in_bar: 4 },
      { index: 6, seconds: 3.5, bar_index: 2, beat_in_bar: 1 },
      { index: 7, seconds: 4.0, bar_index: 2, beat_in_bar: 2 },
    ];
    const bars = barsFromBeats(pickupBeats, 4, 4.5);
    expect(bars[0]).toEqual({
      index: 0,
      start_seconds: 0.5,
      end_seconds: 1.5,
      is_pickup: true,
    });
    expect(bars[1]).toEqual({
      index: 1,
      start_seconds: 1.5,
      end_seconds: 3.5,
      is_pickup: false,
    });
    expect(bars[2].index).toBe(2);
    expect(bars[2].is_pickup).toBe(false);
    expect(bars.every((bar) => bar.end_seconds > bar.start_seconds)).toBe(true);
    expect(isPickupBar(bars[0])).toBe(true);
    expect(isPickupBar(bars[1])).toBe(false);
  });

  it("preserves irregular (tempo-drifting) beat spacing instead of a constant period", () => {
    // Accelerating passage: gaps shrink from 0.60s to 0.30s across two bars.
    const driftingBeats: AnalysisTimingBeat[] = [
      { index: 0, seconds: 0.0, bar_index: 0, beat_in_bar: 1 },
      { index: 1, seconds: 0.60, bar_index: 0, beat_in_bar: 2 },
      { index: 2, seconds: 1.15, bar_index: 0, beat_in_bar: 3 },
      { index: 3, seconds: 1.65, bar_index: 0, beat_in_bar: 4 },
      { index: 4, seconds: 2.10, bar_index: 1, beat_in_bar: 1 },
      { index: 5, seconds: 2.50, bar_index: 1, beat_in_bar: 2 },
      { index: 6, seconds: 2.85, bar_index: 1, beat_in_bar: 3 },
      { index: 7, seconds: 3.15, bar_index: 1, beat_in_bar: 4 },
      { index: 8, seconds: 3.45, bar_index: 2, beat_in_bar: 1 },
    ];
    const bars = barsFromBeats(driftingBeats, 4, 4.0);
    expect(bars.map((bar) => bar.start_seconds)).toEqual([0.0, 2.10, 3.45]);
    expect(bars[0].end_seconds).toBe(2.10);
    expect(bars[1].end_seconds).toBe(3.45);
    // A constant 0.5s period would place bar 1 at 2.0s and bar 2 at 4.0s.
    expect(bars[1].start_seconds).not.toBeCloseTo(2.0, 2);
  });

  it("returns an empty list when there is no usable beat grid", () => {
    expect(barsFromBeats([], 4)).toEqual([]);
    expect(barsFromBeats([{ index: 0, seconds: 0, bar_index: 0, beat_in_bar: 1 }], 4)).toEqual([]);
    expect(barsFromBeats(null as unknown as AnalysisTimingBeat[], 4)).toEqual([]);
    expect(
      barsFromBeats(
        [
          { index: 0, seconds: 0, bar_index: 0, beat_in_bar: 1 },
          { index: 1, seconds: Number.NaN, bar_index: 0, beat_in_bar: 2 },
        ],
        4,
      ),
    ).toEqual([]);
  });

  it("synthesizes bar boundaries in beats_per_bar groups when no downbeat is marked", () => {
    const noDownbeats: AnalysisTimingBeat[] = [
      { index: 0, seconds: 0.0, bar_index: 0, beat_in_bar: 2 },
      { index: 1, seconds: 0.5, bar_index: 0, beat_in_bar: 2 },
      { index: 2, seconds: 1.0, bar_index: 0, beat_in_bar: 2 },
      { index: 3, seconds: 1.5, bar_index: 0, beat_in_bar: 2 },
      { index: 4, seconds: 2.0, bar_index: 0, beat_in_bar: 2 },
    ];
    const bars = barsFromBeats(noDownbeats, 4, 2.5);
    expect(bars.map((bar) => bar.start_seconds)).toEqual([0.0, 2.0]);
    expect(bars.map((bar) => bar.end_seconds)).toEqual([2.0, 2.5]);
    expect(bars.every((bar) => bar.is_pickup === false)).toBe(true);
  });
});

describe("barIndexAt", () => {
  const bars = barsFromBeats(timingGrid.beats, 4, 4);

  it("returns the index of the bar containing the time", () => {
    expect(barIndexAt(bars, 0)).toBe(0);
    expect(barIndexAt(bars, 2.0)).toBe(0);
    expect(barIndexAt(bars, 2.04)).toBe(1);
    expect(barIndexAt(bars, 3.99)).toBe(1);
  });

  it("returns -1 for times before the first bar", () => {
    expect(barIndexAt(bars, -0.01)).toBe(-1);
  });

  it("returns -1 with an empty bar list and for non-finite times", () => {
    expect(barIndexAt([], 1)).toBe(-1);
    expect(barIndexAt(bars, Number.NaN)).toBe(-1);
  });

  it("includes the last bar end exactly", () => {
    expect(barIndexAt(bars, 4)).toBe(1);
  });

  it("works with a pickup bar first", () => {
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
    expect(pickupBars[0].is_pickup).toBe(true);
    expect(barIndexAt(pickupBars, 0.75)).toBe(0);
    expect(barIndexAt(pickupBars, 1.6)).toBe(1);
  });
});
