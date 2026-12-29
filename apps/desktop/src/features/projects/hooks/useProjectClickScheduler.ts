import { useEffect, useMemo, useRef } from "react";
import { scheduleMetronomeClick } from "../../tools/metronomeSound";
import { usePlayback } from "../playback-context";
import { playbackRateForSession } from "../playbackUtils";
import {
  ProjectClickScheduler,
  type ProjectClickCue,
  type ProjectClickTransport,
} from "../projectClickScheduler";

export type UseProjectClickSchedulerOptions = {
  /** Enable project clicks. */
  enabled: boolean;
  /** Optional audio context override for tests/previews. */
  audioContext?: AudioContext | null;
  /** Count-in click count; 0 disables count-in. */
  countInClickCount?: number;
};

/**
 * Wires the pure `ProjectClickScheduler` to the project transport: it ticks on
 * every animation frame while playing, reads the live playback snapshot, and
 * cancels queued clicks on seek / loop wrap / stop.
 *
 * The web click sink uses `scheduleMetronomeClick`, the same voice as the
 * standalone metronome, so accents sound identical to the tool page.
 */
export function useProjectClickScheduler(options: UseProjectClickSchedulerOptions) {
  const { enabled, audioContext = null, countInClickCount = 0 } = options;
  const { getPlaybackSnapshot, isPlaying, session } = usePlayback();
  const schedulerRef = useRef<ProjectClickScheduler | null>(null);
  const frameRef = useRef<number | null>(null);

  const timingGrid = session?.timingGrid ?? null;

  const sink = useMemo(
    () => (cue: ProjectClickCue) => {
      if (!audioContext) {
        return undefined;
      }
      return scheduleMetronomeClick({
        accent: cue.accent,
        audioContext,
        startTimeSeconds: cue.startTimeSeconds,
      });
    },
    [audioContext],
  );

  const scheduler = useMemo(
    () =>
      new ProjectClickScheduler({
        beats: timingGrid?.beats ?? [],
        beatsPerBar: timingGrid?.beats_per_bar ?? 4,
        countInClickCount,
        scheduleClick: sink,
      }),
    [countInClickCount, sink, timingGrid],
  );

  useEffect(() => {
    schedulerRef.current = scheduler;
    return () => {
      scheduler.cancel();
      if (schedulerRef.current === scheduler) {
        schedulerRef.current = null;
      }
    };
  }, [scheduler]);

  useEffect(() => {
    if (!enabled || !isPlaying) {
      scheduler.cancel();
      return;
    }
    const tick = () => {
      const snapshot = getPlaybackSnapshot();
      const session = snapshot.session;
      if (!session || !snapshot.isPlaying) {
        scheduler.cancel();
      } else {
        const transport: ProjectClickTransport = {
          isPlaying: snapshot.isPlaying,
          loopRange: session.loopRange
            ? {
                end_seconds: session.loopRange.endSeconds,
                start_seconds: session.loopRange.startSeconds,
              }
            : null,
          playbackRate: playbackRateForSession(session),
          playbackTimeSeconds: snapshot.playbackTimeSeconds,
        };
        scheduler.tick(transport);
      }
      frameRef.current = window.requestAnimationFrame(tick);
    };
    frameRef.current = window.requestAnimationFrame(tick);
    return () => {
      if (frameRef.current !== null) {
        window.cancelAnimationFrame(frameRef.current);
        frameRef.current = null;
      }
    };
  }, [enabled, getPlaybackSnapshot, isPlaying, scheduler]);

  return {
    cancel: () => scheduler.cancel(),
    scheduler,
  };
}
