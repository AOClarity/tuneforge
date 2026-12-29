import { useMemo } from "react";
import type { AnalysisTimingGrid, PracticedBar } from "../../../lib/timingGrid";
import { barIndexAt, isPickupBar } from "../../../lib/timingGrid";
import { formatPlaybackClock } from "../projectViewUtils";

export type BarGridProps = {
  /** Bars rendered by the ruler, ordered by `start_seconds`. */
  bars: readonly PracticedBar[];
  /** Source beat grid; used to draw minor ticks inside each bar. */
  timingGrid: AnalysisTimingGrid | null;
  /** Playback position on the source timeline; highlights the containing bar. */
  playbackTimeSeconds: number;
  /** Total song length in seconds; bounds the trailing edge of the last bar. */
  durationSeconds: number;
  /** Which bar contains the playhead (from the unified active selector). */
  activeBarIndex: number;
  /** Seek to the given source-timeline position when a bar is clicked. */
  onSeekTo: (timeSeconds: number) => void;
  /** Number of bars outside the viewport to keep mounted on each side. */
  overscanBars?: number;
};

const DEFAULT_OVERSCAN_BARS = 4;

/**
 * Horizontal, virtualised bar ruler aligned to the same time axis as the chord
 * lane. Bars are sized proportionally to their source-timeline duration and
 * only those intersecting the viewport (plus a small overscan window) are
 * mounted, so very long songs stay cheap. A pickup bar is labelled "Pickup"
 * instead of a bar number. Clicking a bar seeks to its start. Renders nothing
 * when there are no bars — it never throws on empty data.
 */
export function BarGrid({
  bars,
  timingGrid,
  playbackTimeSeconds,
  durationSeconds,
  activeBarIndex,
  onSeekTo,
  overscanBars = DEFAULT_OVERSCAN_BARS,
}: BarGridProps) {
  const safeBars = useMemo(() => (Array.isArray(bars) ? bars : []), [bars]);
  const safeDuration = Number.isFinite(durationSeconds) && durationSeconds > 0
    ? durationSeconds
    : null;
  const safeOverscan = Number.isFinite(overscanBars) && overscanBars >= 0
    ? Math.trunc(overscanBars)
    : DEFAULT_OVERSCAN_BARS;

  // Visible window derived from the playback position so long songs mount only
  // the bars around the playhead (± one nominal viewport of bars plus overscan).
  const window = useMemo(() => {
    if (safeBars.length === 0) {
      return { startIndex: 0, endIndex: 0 };
    }
    const gridStart = safeBars[0].start_seconds;
    const lastBar = safeBars[safeBars.length - 1];
    const gridEnd = safeDuration ?? Math.max(lastBar.end_seconds, lastBar.start_seconds + 1);
    const playhead = Math.max(gridStart, Math.min(gridEnd, playbackTimeSeconds));
    const viewportBars = 12;
    const playheadBarIndex = barIndexAt(safeBars, playhead);
    const anchorIndex =
      playheadBarIndex >= 0
        ? playheadBarIndex
        : safeBars.findIndex((bar) => bar.start_seconds > playhead);
    const centerIndex = anchorIndex >= 0 ? anchorIndex : safeBars.length - 1;
    const halfWindow = viewportBars + safeOverscan;
    return {
      startIndex: Math.max(0, centerIndex - halfWindow),
      endIndex: Math.min(safeBars.length, centerIndex + halfWindow + 1),
    };
  }, [playbackTimeSeconds, safeBars, safeDuration, safeOverscan]);

  if (safeBars.length === 0) {
    return null;
  }

  const visibleBars = safeBars.slice(window.startIndex, window.endIndex);
  const beatsByBar = groupBeatsByBar(timingGrid);

  return (
    <div
      className="bar-grid"
      role="group"
      aria-label="Bar grid"
      aria-setsize={safeBars.length}
    >
      <div aria-hidden="true" className="bar-grid__edge" />
      {visibleBars.map((bar, index) => {
        const barIndexInAll = window.startIndex + index;
        const barDuration = bar.end_seconds - bar.start_seconds;
        const widthWeight = barDuration > 0 ? barDuration : 0.5;
        const isActive = barIndexInAll === activeBarIndex;
        const isPickup = isPickupBar(bar);
        const beats = beatsByBar.get(bar.index) ?? [];
        return (
          <button
            key={`${bar.index}-${bar.start_seconds}-${barIndexInAll}`}
            className={`bar-grid__bar${isActive ? " bar-grid__bar--active" : ""}${
              isPickup ? " bar-grid__bar--pickup" : ""
            }`}
            type="button"
            aria-current={isActive ? "true" : undefined}
            aria-label={`${isPickup ? "Pickup bar" : `Bar ${bar.index + 1}`} at ${formatPlaybackClock(bar.start_seconds)}`}
            style={{ flexGrow: widthWeight }}
            onClick={() => onSeekTo(bar.start_seconds)}
          >
            <span className="bar-grid__bar-number">{isPickup ? "Pickup" : bar.index + 1}</span>
            {beats.length > 1 ? (
              <span className="bar-grid__beats" aria-hidden="true">
                {beats.slice(1).map((beat) => (
                  <span className="bar-grid__beat" key={beat.index} />
                ))}
              </span>
            ) : null}
          </button>
        );
      })}
      <div aria-hidden="true" className="bar-grid__edge" />
    </div>
  );
}

function groupBeatsByBar(
  timingGrid: AnalysisTimingGrid | null,
): Map<number, AnalysisTimingGrid["beats"]> {
  const grouped = new Map<number, AnalysisTimingGrid["beats"]>();
  if (!timingGrid) {
    return grouped;
  }
  for (const beat of timingGrid.beats) {
    if (!Number.isFinite(beat.bar_index)) {
      continue;
    }
    const current = grouped.get(beat.bar_index) ?? [];
    current.push(beat);
    grouped.set(beat.bar_index, current);
  }
  for (const beats of grouped.values()) {
    beats.sort((first, second) => first.seconds - second.seconds);
  }
  return grouped;
}
