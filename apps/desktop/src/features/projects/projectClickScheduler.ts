import type { AnalysisTimingBeat, AnalysisTimingGrid } from "../../lib/timingGrid";
import { countInIntervalsForTiming, nextTimedBeatIndex } from "../../lib/timingGrid";

/** A click cue emitted by the scheduler, ready to be turned into audio. */
export type ProjectClickCue = {
  /** Index into the timing grid's beat array (or the synthesized index). */
  beatIndex: number;
  /** Seconds on the audio clock when the click should sound. */
  startTimeSeconds: number;
  /** True on beat 1 of a bar (or the first count-in click). */
  accent: boolean;
  /** Seconds of the raw beat period, for audio voices that need it. */
  beatSeconds: number;
  /** Count-in clicks are not tied to a song beat. */
  countIn: boolean;
};

/** Transport state the scheduler reads on each tick. */
export type ProjectClickTransport = {
  /** Current playback position in the source timeline, in seconds. */
  playbackTimeSeconds: number;
  /** Whether the project transport is currently rolling. */
  isPlaying: boolean;
  /** Playback rate applied to the session (target/original tempo and stems). */
  playbackRate: number;
  /** Loop window in source-timeline seconds, or null when looping is off. */
  loopRange: { start_seconds: number; end_seconds: number } | null;
};

/** Sink that turns a cue into audio; returns a cancel handle, if any. */
export type ProjectClickSink = (cue: ProjectClickCue) => (() => void) | void;

export type ProjectClickSchedulerOptions = {
  /** Beat grid driving clicks. Empty grid yields no clicks. */
  beats: readonly AnalysisTimingBeat[];
  /** Beats per bar for synthesized downbeats when the grid lacks them. */
  beatsPerBar?: number;
  /** Seconds of audio-clock look-ahead to queue clicks within. */
  scheduleAheadSeconds?: number;
  /** Audio source; returns the sink, or null to disable audio (preview/tests). */
  scheduleClick: ProjectClickSink;
  /** Current audio clock in seconds; defaults to performance.now()/1000. */
  getAudioTime?: () => number;
  /**
   * Number of count-in clicks to fire before playback starts at
   * `countInStartSeconds`. 0 disables count-in.
   */
  countInClickCount?: number;
  /** Source-timeline position of the first beat the count-in leads into. */
  countInAtSeconds?: number | null;
  /** Source tempo (BPM) used to scale count-in intervals. */
  sourceTempoBpm?: number | null;
  /** Target tempo (BPM) used to scale count-in intervals. */
  targetTempoBpm?: number | null;
  /** On loop wrap, drop queued clicks beyond the loop end. */
  loopWrapGuard?: boolean;
};

const DEFAULT_SCHEDULE_AHEAD_SECONDS = 0.12;
const DEFAULT_BEATS_PER_BAR = 4;

/**
 * Drives project clicks from `timingGrid.beats` timestamps. It is deliberately
 * free of DOM/audio-device dependencies: callers inject the audio sink and the
 * clock, so the timing logic is testable in isolation.
 *
 * Lifecycle:
 * - `tick(transport)` on every scheduler frame while playing.
 * - `cancel()` on seek, loop jump, or stop: bumps an epoch so any queued
 *   click that fires afterwards is dropped and its cancel handle invoked.
 */
export class ProjectClickScheduler {
  private readonly beats: AnalysisTimingBeat[];
  private readonly beatsPerBar: number;
  private readonly scheduleAheadSeconds: number;
  private readonly scheduleClick: ProjectClickSink;
  private readonly getAudioTime: () => number;
  private readonly countInClickCount: number;
  private readonly countInAtSeconds: number | null;
  private readonly sourceTempoBpm: number | null;
  private readonly targetTempoBpm: number | null;
  private readonly loopWrapGuard: boolean;

  private lastPlaybackTimeSeconds: number | null = null;
  private lastScheduledBeatIndex: number | null = null;
  private epoch = 0;
  private countInScheduledFor: number | null = null;
  private cancelHandles = new Set<() => void>();

  constructor(options: ProjectClickSchedulerOptions) {
    this.beats = Array.isArray(options.beats)
      ? [...options.beats].filter((beat) => Number.isFinite(beat?.seconds))
      : [];
    this.beatsPerBar =
      typeof options.beatsPerBar === "number" && options.beatsPerBar >= 1
        ? Math.trunc(options.beatsPerBar)
        : DEFAULT_BEATS_PER_BAR;
    this.scheduleAheadSeconds =
      typeof options.scheduleAheadSeconds === "number" && options.scheduleAheadSeconds > 0
        ? options.scheduleAheadSeconds
        : DEFAULT_SCHEDULE_AHEAD_SECONDS;
    this.scheduleClick = options.scheduleClick;
    this.getAudioTime = options.getAudioTime ?? (() => performance.now() / 1000);
    this.countInClickCount = Math.max(0, Math.trunc(options.countInClickCount ?? 0));
    this.countInAtSeconds =
      typeof options.countInAtSeconds === "number" && Number.isFinite(options.countInAtSeconds)
        ? options.countInAtSeconds
        : null;
    this.sourceTempoBpm = positiveFinite(options.sourceTempoBpm);
    this.targetTempoBpm = positiveFinite(options.targetTempoBpm);
    this.loopWrapGuard = options.loopWrapGuard !== false;
  }

  /** True while the scheduler has usable beat data to click. */
  get hasBeatGrid() {
    return this.beats.length >= 2;
  }

  /** An opaque counter that advances on every `cancel()`; useful for tests. */
  get currentEpoch() {
    return this.epoch;
  }

  /**
   * Schedule a count-in burst of plain clicks leading into the playback start.
   * `anchorSeconds` is the source-timeline position the first beat begins at;
   * it defaults to the `countInAtSeconds` given to the constructor. Returns
   * true when a count-in was queued; repeated calls for the same anchor are a
   * no-op until `cancel()`.
   */
  scheduleCountIn(anchorSeconds?: number): boolean {
    const countInAtSeconds = anchorSeconds ?? this.countInAtSeconds;
    if (
      this.countInClickCount <= 0 ||
      countInAtSeconds === null ||
      !Number.isFinite(countInAtSeconds)
    ) {
      return false;
    }
    if (this.countInScheduledFor === countInAtSeconds) {
      return false;
    }
    this.countInScheduledFor = countInAtSeconds;
    const intervals = this.countInIntervalsFor(countInAtSeconds);
    // Clicks start after a short lead delay, then the last click's interval
    // elapses before the song's first beat (mirrors the web precount in
    // playback.tsx: click at t0, playback at t0 + sum(intervals)).
    let startSeconds = this.getAudioTime() + PRECOUNT_START_DELAY_SECONDS;
    intervals.forEach((interval, index) => {
      this.emitCue(this.epoch, {
        beatIndex: index,
        startTimeSeconds: startSeconds,
        accent: index === 0,
        beatSeconds: interval,
        countIn: true,
      });
      startSeconds += interval;
    });
    return true;
  }

  /**
   * Advance the scheduler one frame. Emits beat-accurate clicks for beats that
   * fall within the look-ahead window. A seek (jump beyond tolerance) or a
   * loop wrap cancels stale clicks and re-anchors without drifting.
   */
  tick(transport: ProjectClickTransport): void {
    if (!this.hasBeatGrid || !transport.isPlaying) {
      return;
    }
    const playbackTimeSeconds = Math.max(0, transport.playbackTimeSeconds);
    const playbackRate =
      Number.isFinite(transport.playbackRate) && transport.playbackRate > 0
        ? transport.playbackRate
        : 1;

    const jumped =
      this.lastPlaybackTimeSeconds !== null &&
      Math.abs(playbackTimeSeconds - this.lastPlaybackTimeSeconds) > JUMP_TOLERANCE_SECONDS;
    const wrapped = this.isLoopWrap(playbackTimeSeconds, transport.loopRange);
    if (jumped || wrapped) {
      this.cancelInternal();
    }

    let beatIndex = nextTimedBeatIndex({
      lastPlaybackTimeSeconds: this.lastPlaybackTimeSeconds,
      lastScheduledBeatIndex: this.lastScheduledBeatIndex,
      playbackTimeSeconds,
      timingGrid: this.asGrid(),
    });
    const scheduleUntilPlaybackSeconds =
      playbackTimeSeconds + this.scheduleAheadSeconds * playbackRate;

    while (
      beatIndex < this.beats.length &&
      this.beats[beatIndex].seconds <= scheduleUntilPlaybackSeconds
    ) {
      const beat = this.beats[beatIndex];
      const startTimeSeconds =
        this.getAudioTime() +
        Math.max(0, beat.seconds - playbackTimeSeconds) / playbackRate;
      this.emitCue(this.epoch, {
        beatIndex,
        startTimeSeconds,
        accent: beat.beat_in_bar === 1,
        beatSeconds: hasNextBeatPeriod(this.beats, beatIndex)
          ? this.beats[beatIndex + 1].seconds - beat.seconds
          : this.fallbackBeatSeconds(),
        countIn: false,
      });
      this.lastScheduledBeatIndex = beatIndex;
      beatIndex += 1;
    }

    this.lastPlaybackTimeSeconds = playbackTimeSeconds;
  }

  /**
   * Cancel all queued clicks and re-anchor the scheduler. Call on seek, loop
   * jump, stop, or when the transport is torn down.
   */
  cancel(): void {
    this.cancelInternal();
    this.lastPlaybackTimeSeconds = null;
    this.lastScheduledBeatIndex = null;
    this.countInScheduledFor = null;
  }

  /** Drop future clicks but keep the epoch counter moving. */
  private cancelInternal(): void {
    this.epoch += 1;
    for (const handle of this.cancelHandles) {
      try {
        handle();
      } catch {
        /* Cancelling an already-ended click is a no-op. */
      }
    }
    this.cancelHandles.clear();
  }

  private emitCue(epoch: number, cue: ProjectClickCue): void {
    if (epoch !== this.epoch) {
      return;
    }
    const handle = this.scheduleClick(cue);
    if (typeof handle === "function") {
      this.cancelHandles.add(handle);
    }
  }

  private isLoopWrap(
    playbackTimeSeconds: number,
    loopRange: { start_seconds: number; end_seconds: number } | null,
  ): boolean {
    if (!this.loopWrapGuard || !loopRange || this.lastPlaybackTimeSeconds === null) {
      return false;
    }
    const { start_seconds, end_seconds } = loopRange;
    if (!(end_seconds > start_seconds)) {
      return false;
    }
    return (
      this.lastPlaybackTimeSeconds >= end_seconds - JUMP_TOLERANCE_SECONDS &&
      playbackTimeSeconds <= start_seconds + JUMP_TOLERANCE_SECONDS
    );
  }

  private fallbackBeatSeconds(): number {
    if (this.targetTempoBpm && this.targetTempoBpm > 0) {
      return 60 / this.targetTempoBpm;
    }
    if (this.beats.length >= 2) {
      const span = this.beats[this.beats.length - 1].seconds - this.beats[0].seconds;
      if (span > 0) {
        return span / (this.beats.length - 1);
      }
    }
    return 0.5;
  }

  private countInIntervalsFor(startTimeSeconds: number) {
    return countInIntervalsForTiming({
      clickCount: this.countInClickCount,
      fallbackBeatSeconds: this.fallbackBeatSeconds(),
      sourceTempoBpm: this.sourceTempoBpm,
      startTimeSeconds,
      targetTempoBpm: this.targetTempoBpm,
      timingGrid: this.asGrid(),
    });
  }

  private asGrid(): AnalysisTimingGrid {
    return {
      beats_per_bar: this.beatsPerBar,
      meter: "4/4",
      source: "detected",
      downbeat_source: null,
      downbeat_confidence: null,
      meter_confidence: null,
      beats: this.beats,
      bars: [],
    };
  }
}

const JUMP_TOLERANCE_SECONDS = 0.2;
const PRECOUNT_START_DELAY_SECONDS = 0.035;

function positiveFinite(value: unknown): number | null {
  return typeof value === "number" && Number.isFinite(value) && value > 0 ? value : null;
}

function hasNextBeatPeriod(beats: readonly AnalysisTimingBeat[], index: number) {
  return index + 1 < beats.length && beats[index + 1].seconds > beats[index].seconds;
}
