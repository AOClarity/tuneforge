import { describe, expect, it, vi } from "vitest";
import type { AnalysisTimingBeat } from "../../lib/timingGrid";
import {
  ProjectClickScheduler,
  type ProjectClickCue,
} from "./projectClickScheduler";

function beatsAt(seconds: number[], beatsPerBar = 4): AnalysisTimingBeat[] {
  return seconds.map((value, index) => ({
    index,
    seconds: value,
    bar_index: Math.floor(index / beatsPerBar),
    beat_in_bar: (index % beatsPerBar) + 1,
  }));
}

function collectScheduler(
  beats: AnalysisTimingBeat[],
  extras: Partial<ConstructorParameters<typeof ProjectClickScheduler>[0]> = {},
) {
  let audioTime = 0;
  const cues: ProjectClickCue[] = [];
  const cancelSpies: Array<ReturnType<typeof vi.fn>> = [];
  const scheduler = new ProjectClickScheduler({
    beats,
    getAudioTime: () => audioTime,
    scheduleClick: (cue) => {
      cues.push(cue);
      const cancel = vi.fn();
      cancelSpies.push(cancel);
      return cancel;
    },
    ...extras,
  });

  return {
    scheduler,
    cues,
    cancelSpies,
    setAudioTime: (value: number) => {
      audioTime = value;
    },
  };
}

describe("ProjectClickScheduler", () => {
  it("emits one click per beat with beat-1 accented", () => {
    const { scheduler, cues } = collectScheduler(beatsAt([0, 0.5, 1.0, 1.5, 2.0]), {
      scheduleAheadSeconds: 10,
    });
    // Look ahead far enough to queue every beat in the grid.
    scheduler.tick({
      isPlaying: true,
      loopRange: null,
      playbackRate: 1,
      playbackTimeSeconds: 0,
    });

    expect(cues).toHaveLength(5);
    expect(cues.map((cue) => cue.beatIndex)).toEqual([0, 1, 2, 3, 4]);
    // Beat 1 of bar 1 is index 0; beat 1 of bar 2 is index 4.
    expect(cues.map((cue) => cue.accent)).toEqual([true, false, false, false, true]);
    // Every beat with default look-ahead should be scheduled for its beat time.
    expect(cues.map((cue) => cue.startTimeSeconds)).toEqual([0, 0.5, 1.0, 1.5, 2.0]);
  });

  it("keeps click timing accurate across irregular (tempo-drifting) beat spacing", () => {
    const drifting = beatsAt([0, 0.6, 1.15, 1.65, 2.1, 2.5, 2.85, 3.15, 3.45]);
    const { scheduler, cues } = collectScheduler(drifting, { scheduleAheadSeconds: 10 });
    scheduler.tick({
      isPlaying: true,
      loopRange: null,
      playbackRate: 1,
      playbackTimeSeconds: 0,
    });

    expect(cues.map((cue) => cue.beatIndex)).toEqual([0, 1, 2, 3, 4, 5, 6, 7, 8]);
    // Audio times follow the real beat timestamps, not a constant period.
    expect(cues.map((cue) => cue.startTimeSeconds)).toEqual([
      0, 0.6, 1.15, 1.65, 2.1, 2.5, 2.85, 3.15, 3.45,
    ]);
    expect(cues[4].startTimeSeconds).not.toBeCloseTo(2.0, 2);
  });

  it("scales click offsets by playback rate", () => {
    const { scheduler, cues } = collectScheduler(beatsAt([0, 0.5, 1.0]), {
      scheduleAheadSeconds: 1,
    });
    scheduler.tick({
      isPlaying: true,
      loopRange: null,
      playbackRate: 2,
      playbackTimeSeconds: 0,
    });
    // At 2x speed, a 0.5s beat gap maps to 0.25s of audio time.
    expect(cues.map((cue) => cue.startTimeSeconds)).toEqual([0, 0.25, 0.5]);
  });

  it("cancels queued clicks and re-anchors on a seek", () => {
    const { scheduler, cues, cancelSpies, setAudioTime } = collectScheduler(
      beatsAt([0, 0.5, 1.0, 1.5, 2.0, 2.5]),
      { scheduleAheadSeconds: 10 },
    );
    // First frame: queues the first three beats within a wide look-ahead.
    scheduler.tick({
      isPlaying: true,
      loopRange: null,
      playbackRate: 1,
      playbackTimeSeconds: 0,
    });
    const cuesBeforeSeek = cues.length;
    expect(cuesBeforeSeek).toBeGreaterThan(0);
    expect(cancelSpies.some((spy) => spy.mock.calls.length > 0)).toBe(false);
    const spiesBeforeSeek = cancelSpies.length;

    // Seek forward: future clicks are cancelled and the scheduler re-anchors.
    const audioTimeAtSeek = 10;
    setAudioTime(audioTimeAtSeek);
    scheduler.tick({
      isPlaying: true,
      loopRange: null,
      playbackRate: 1,
      playbackTimeSeconds: 2.0,
    });

    expect(
      cancelSpies.slice(0, spiesBeforeSeek).every((spy) => spy.mock.calls.length > 0),
    ).toBe(true);
    const afterSeek = cues.slice(cuesBeforeSeek);
    expect(afterSeek.length).toBeGreaterThan(0);
    expect(afterSeek[0].beatIndex).toBe(4);
    // The re-anchored beat sounds immediately at the new audio position.
    expect(afterSeek[0].startTimeSeconds).toBe(audioTimeAtSeek);
  });

  it("does not re-emit already-scheduled beats across consecutive frames", () => {
    const { scheduler, cues } = collectScheduler(beatsAt([0, 0.5, 1.0, 1.5, 2.0]), {
      scheduleAheadSeconds: 1,
    });
    scheduler.tick({
      isPlaying: true,
      loopRange: null,
      playbackRate: 1,
      playbackTimeSeconds: 0,
    });
    const firstFrame = cues.length;
    scheduler.tick({
      isPlaying: true,
      loopRange: null,
      playbackRate: 1,
      playbackTimeSeconds: 0.1,
    });
    expect(cues.length).toBeGreaterThanOrEqual(firstFrame);
    // Each beat index is scheduled at most once without a seek.
    const indexes = cues.map((cue) => cue.beatIndex);
    expect(new Set(indexes).size).toBe(indexes.length);
  });

  it("emits nothing for an empty or single-beat grid", () => {
    const empty = collectScheduler([]);
    empty.scheduler.tick({
      isPlaying: true,
      loopRange: null,
      playbackRate: 1,
      playbackTimeSeconds: 0,
    });
    expect(empty.cues).toEqual([]);
    expect(empty.scheduler.hasBeatGrid).toBe(false);

    const single = collectScheduler(beatsAt([0]));
    single.scheduler.tick({
      isPlaying: true,
      loopRange: null,
      playbackRate: 1,
      playbackTimeSeconds: 0,
    });
    expect(single.cues).toEqual([]);
    expect(single.scheduler.hasBeatGrid).toBe(false);
  });

  it("emits nothing when the transport is not playing", () => {
    const { scheduler, cues } = collectScheduler(beatsAt([0, 0.5, 1.0]));
    scheduler.tick({
      isPlaying: false,
      loopRange: null,
      playbackRate: 1,
      playbackTimeSeconds: 0,
    });
    expect(cues).toEqual([]);
  });

  it("schedules a count-in burst before playback start", () => {
    const { scheduler, cues } = collectScheduler(beatsAt([0, 0.5, 1.0, 1.5]), {
      countInClickCount: 4,
      countInAtSeconds: 0,
      getAudioTime: () => 100,
      sourceTempoBpm: 120,
      targetTempoBpm: 120,
    });
    expect(scheduler.scheduleCountIn()).toBe(true);
    expect(cues).toHaveLength(4);
    expect(cues.every((cue) => cue.countIn)).toBe(true);
    // First count-in click is accented; the rest are plain.
    expect(cues[0].accent).toBe(true);
    expect(cues.slice(1).every((cue) => !cue.accent)).toBe(true);
    // Clicks start after a small lead delay and step by the beat interval.
    expect(cues[0].startTimeSeconds).toBeCloseTo(100.035, 3);
    expect(cues[1].startTimeSeconds).toBeCloseTo(100.535, 3);
    expect(cues[2].startTimeSeconds).toBeCloseTo(101.035, 3);
  });

  it("does not re-issue a count-in for the same anchor twice", () => {
    const { scheduler, cues } = collectScheduler(beatsAt([0, 0.5, 1.0, 1.5]), {
      countInClickCount: 2,
      countInAtSeconds: 0,
    });
    expect(scheduler.scheduleCountIn()).toBe(true);
    expect(scheduler.scheduleCountIn()).toBe(false);
    expect(cues).toHaveLength(2);
  });

  it("clears pending clicks and marks the epoch on cancel()", () => {
    const { scheduler, cues, cancelSpies } = collectScheduler(beatsAt([0, 0.5, 1.0]), {
      scheduleAheadSeconds: 10,
    });
    scheduler.tick({
      isPlaying: true,
      loopRange: null,
      playbackRate: 1,
      playbackTimeSeconds: 0,
    });
    expect(cues).toHaveLength(3);
    const epochBefore = scheduler.currentEpoch;

    scheduler.cancel();
    expect(scheduler.currentEpoch).toBeGreaterThan(epochBefore);
    expect(cancelSpies.every((spy) => spy.mock.calls.length > 0)).toBe(true);

    // After cancel, a fresh tick from the same position re-anchors.
    scheduler.tick({
      isPlaying: true,
      loopRange: null,
      playbackRate: 1,
      playbackTimeSeconds: 0,
    });
    expect(cues.length).toBeGreaterThan(3);
  });

  it("drops queued clicks on a loop wrap and reschedules from loop start", () => {
    const { scheduler, cues, cancelSpies } = collectScheduler(
      beatsAt([0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0]),
      { scheduleAheadSeconds: 10 },
    );
    const loopRange = { start_seconds: 0, end_seconds: 2.0 };
    scheduler.tick({
      isPlaying: true,
      loopRange,
      playbackRate: 1,
      playbackTimeSeconds: 1.9,
    });
    const beforeWrap = cues.length;
    expect(beforeWrap).toBeGreaterThan(0);
    const spiesBeforeWrap = cancelSpies.length;

    // Loop wraps back to the loop start.
    scheduler.tick({
      isPlaying: true,
      loopRange,
      playbackRate: 1,
      playbackTimeSeconds: 0.0,
    });

    expect(
      cancelSpies.slice(0, spiesBeforeWrap).every((spy) => spy.mock.calls.length > 0),
    ).toBe(true);
    const afterWrap = cues.slice(beforeWrap);
    expect(afterWrap.length).toBeGreaterThan(0);
    expect(afterWrap[0].beatIndex).toBe(0);
    expect(afterWrap[0].startTimeSeconds).toBe(0);
  });
});
