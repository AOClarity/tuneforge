import { fireEvent, screen } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import {
  renderApp,
  resetAppTestHarness,
  setProjectAnalysis,
  setProjectChords,
  setProjectLyrics,
} from "../../../test/appTestHarness";

beforeEach(resetAppTestHarness);
afterEach(() => vi.restoreAllMocks());

const timingAnalysis = {
  project_id: "proj_123",
  estimated_key: "G major",
  key_confidence: 0.82,
  estimated_reference_hz: 440,
  tuning_offset_cents: 0,
  tempo_bpm: 120,
  analysis_version: "v1",
  created_at: "2026-04-18T13:16:00.000Z",
  timing: {
    beats_per_bar: 4,
    source: "detected",
    beats: [
      { index: 0, seconds: 0, bar_index: 0, beat_in_bar: 1 },
      { index: 1, seconds: 0.5, bar_index: 0, beat_in_bar: 2 },
      { index: 2, seconds: 1, bar_index: 0, beat_in_bar: 3 },
      { index: 3, seconds: 1.5, bar_index: 0, beat_in_bar: 4 },
      { index: 4, seconds: 2, bar_index: 1, beat_in_bar: 1 },
      { index: 5, seconds: 2.5, bar_index: 1, beat_in_bar: 2 },
    ],
    bars: [
      { index: 0, start_seconds: 0, end_seconds: 2 },
      { index: 1, start_seconds: 2, end_seconds: 4 },
    ],
  },
};

const chords = {
  project_id: "proj_123",
  backend: "librosa",
  source_artifact_id: "art_source",
  source_segments: [
    {
      start_seconds: 0,
      end_seconds: 2,
      label: "G",
      display_label: "G",
      pitch_class: 7,
      quality: "major",
    },
    {
      start_seconds: 2,
      end_seconds: 4,
      label: "C",
      display_label: "C",
      pitch_class: 0,
      quality: "major",
    },
  ],
  timeline: [
    {
      start_seconds: 0,
      end_seconds: 2,
      label: "G",
      display_label: "G",
      pitch_class: 7,
      quality: "major",
    },
    {
      start_seconds: 2,
      end_seconds: 4,
      label: "C",
      display_label: "C",
      pitch_class: 0,
      quality: "major",
    },
  ],
  has_user_edits: false,
  created_at: "2026-04-18T13:16:00Z",
  updated_at: "2026-04-18T13:16:00Z",
};

const lyrics = {
  project_id: "proj_123",
  backend: "librosa",
  source_artifact_id: "art_source",
  segments: [
    {
      start_seconds: 0,
      end_seconds: 2,
      text: "Hello world",
      words: [
        { text: "Hello", start_seconds: 0, end_seconds: 1, confidence: 0.9 },
        { text: "world", start_seconds: 1, end_seconds: 2, confidence: 0.9 },
      ],
    },
    {
      start_seconds: 2,
      end_seconds: 4,
      text: "Goodbye now",
      words: [
        { text: "Goodbye", start_seconds: 2, end_seconds: 3, confidence: 0.9 },
        { text: "now", start_seconds: 3, end_seconds: 4, confidence: 0.9 },
      ],
    },
  ],
  has_user_edits: false,
  created_at: "2026-04-18T13:16:00Z",
  updated_at: "2026-04-18T13:16:00Z",
};

async function renderSyncedPracticeSurface() {
  setProjectAnalysis("proj_123", timingAnalysis);
  setProjectChords("proj_123", chords);
  setProjectLyrics("proj_123", lyrics);
  renderApp(["/projects/proj_123"]);
  await screen.findByRole("heading", { name: "Demo Song" });
  fireEvent.click(screen.getByRole("tab", { name: "Playback" }));
  await screen.findByRole("group", { name: "Bar grid" });
}

describe("PlaybackPracticeSurface (synced practice view)", () => {
  it("renders the now-playing strip, bar grid, chord lane and lyrics together", async () => {
    await renderSyncedPracticeSurface();

    // Now-playing strip: current bar, chord and active word.
    const strip = screen.getByRole("group", { name: "Now playing" });
    expect(strip).toBeInTheDocument();
    expect(strip.textContent).toContain("Bar");

    // Bar grid from the timing fixture.
    expect(screen.getByRole("group", { name: "Bar grid" })).toBeInTheDocument();
    expect(document.querySelectorAll(".bar-grid__bar")).toHaveLength(2);

    // Lyrics lead sheet with word-timed tokens and chord markers.
    expect(
      screen.getByRole("group", { name: "Lyrics and chords lead sheet" }),
    ).toBeInTheDocument();
    expect(document.querySelectorAll(".lead-sheet-word")).toHaveLength(4);
    expect(document.querySelectorAll(".lead-sheet-chord").length).toBeGreaterThan(0);
  });

  it("toggles the project click on and off", async () => {
    await renderSyncedPracticeSurface();

    const clickButton = screen.getByRole("button", { name: "Click" });
    expect(clickButton).toHaveAttribute("aria-pressed", "false");
    fireEvent.click(clickButton);
    expect(clickButton).toHaveAttribute("aria-pressed", "true");
    fireEvent.click(clickButton);
    expect(clickButton).toHaveAttribute("aria-pressed", "false");
  });

  it("seeks when a bar in the grid is clicked", async () => {
    await renderSyncedPracticeSurface();

    const bars = document.querySelectorAll<HTMLButtonElement>(".bar-grid__bar");
    expect(bars.length).toBe(2);
    fireEvent.click(bars[1]);
    expect(bars[1]).toHaveClass("bar-grid__bar--active");
  });
});
