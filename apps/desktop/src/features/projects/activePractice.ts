import type { ChordSegmentSchema, LyricsSegmentSchema, LyricsWordSchema } from "../../lib/api";
import { barIndexAt, type PracticedBar } from "../../lib/timingGrid";
import {
  findActiveChordIndex,
  findActiveLyricsIndex,
  findActiveLyricsWordIndex,
} from "./projectViewUtils";

export type ActivePractice = {
  chordIndex: number;
  lyricIndex: number;
  wordIndex: number;
  barIndex: number;
};

/**
 * Single derived selector for the synced practice view: given a playback time
 * it resolves the active chord, active lyric segment, active lyric word and
 * active bar together so every lane advances in lockstep.
 *
 * Pure and total: empty/missing lanes yield -1 rather than throwing.
 */
export function activePracticeAt({
  bars,
  chords,
  lyrics,
  playbackTimeSeconds,
}: {
  bars: readonly PracticedBar[];
  chords: readonly ChordSegmentSchema[];
  lyrics: readonly LyricsSegmentSchema[];
  playbackTimeSeconds: number;
}): ActivePractice {
  const time = Number.isFinite(playbackTimeSeconds) ? playbackTimeSeconds : 0;
  const chordIndex = findActiveChordIndex([...chords], time);
  const lyricIndex = findActiveLyricsIndex([...lyrics], time);
  const lyricSegment = lyricIndex >= 0 ? lyrics[lyricIndex] : null;
  const wordIndex = lyricSegment?.words?.length
    ? findActiveLyricsWordIndex(
        lyricSegment.words as LyricsWordSchema[],
        time,
      )
    : -1;
  const barIndex = barIndexAt(bars, time);
  return { chordIndex, lyricIndex, wordIndex, barIndex };
}
