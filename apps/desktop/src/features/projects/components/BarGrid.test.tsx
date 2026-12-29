import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import type { AnalysisTimingGrid, PracticedBar } from "../../../lib/timingGrid";
import { BarGrid } from "./BarGrid";

function fixtureTimingGrid(): AnalysisTimingGrid {
  return {
    beats_per_bar: 4,
    meter: "4/4",
    source: "detected",
    downbeat_source: "source",
    downbeat_confidence: 0.8,
    meter_confidence: 0.9,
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
  };
}

function fixtureBars(): PracticedBar[] {
  return [
    { index: 0, start_seconds: 0, end_seconds: 2, is_pickup: false },
    { index: 1, start_seconds: 2, end_seconds: 4, is_pickup: false },
  ];
}

describe("BarGrid", () => {
  it("renders bars from a fixture grid and seeks on click", () => {
    const onSeekTo = vi.fn();
    render(
      <BarGrid
        bars={fixtureBars()}
        timingGrid={fixtureTimingGrid()}
        playbackTimeSeconds={0}
        durationSeconds={4}
        activeBarIndex={0}
        onSeekTo={onSeekTo}
      />,
    );

    const group = screen.getByRole("group", { name: "Bar grid" });
    expect(group).toBeInTheDocument();
    const barButtons = screen.getAllByRole("button");
    expect(barButtons).toHaveLength(2);
    expect(barButtons[0]).toHaveAccessibleName(/Bar 1/);
    expect(barButtons[1]).toHaveAccessibleName(/Bar 2/);

    fireEvent.click(barButtons[1]);
    expect(onSeekTo).toHaveBeenCalledWith(2);
  });

  it("highlights the active bar", () => {
    render(
      <BarGrid
        bars={fixtureBars()}
        timingGrid={fixtureTimingGrid()}
        playbackTimeSeconds={2.4}
        durationSeconds={4}
        activeBarIndex={1}
        onSeekTo={vi.fn()}
      />,
    );

    const buttons = screen.getAllByRole("button");
    expect(buttons[1]).toHaveAttribute("aria-current", "true");
    expect(buttons[0]).not.toHaveAttribute("aria-current");
    expect(buttons[1]).toHaveClass("bar-grid__bar--active");
  });

  it("labels a pickup bar instead of numbering it", () => {
    const pickupBars: PracticedBar[] = [
      { index: 0, start_seconds: 0, end_seconds: 1, is_pickup: true },
      { index: 1, start_seconds: 1, end_seconds: 3, is_pickup: false },
    ];
    render(
      <BarGrid
        bars={pickupBars}
        timingGrid={fixtureTimingGrid()}
        playbackTimeSeconds={0}
        durationSeconds={3}
        activeBarIndex={0}
        onSeekTo={vi.fn()}
      />,
    );

    const buttons = screen.getAllByRole("button");
    expect(buttons[0]).toHaveClass("bar-grid__bar--pickup");
    expect(buttons[0]).toHaveAccessibleName(/Pickup bar/);
    expect(buttons[0].querySelector(".bar-grid__bar-number")).toHaveTextContent("Pickup");
  });

  it("renders nothing without bar data and never throws", () => {
    const { container } = render(
      <BarGrid
        bars={[]}
        timingGrid={null}
        playbackTimeSeconds={0}
        durationSeconds={0}
        activeBarIndex={-1}
        onSeekTo={vi.fn()}
      />,
    );

    expect(container).toBeEmptyDOMElement();
    expect(screen.queryByRole("group", { name: "Bar grid" })).not.toBeInTheDocument();
  });

  it("virtualises long songs: mounts only a window of bars", () => {
    const manyBars: PracticedBar[] = Array.from({ length: 400 }, (_, index) => ({
      index,
      start_seconds: index * 2,
      end_seconds: index * 2 + 2,
      is_pickup: false,
    }));
    render(
      <BarGrid
        bars={manyBars}
        timingGrid={null}
        playbackTimeSeconds={200}
        durationSeconds={800}
        activeBarIndex={100}
        onSeekTo={vi.fn()}
      />,
    );

    const rendered = screen.getAllByRole("button");
    expect(rendered.length).toBeGreaterThan(0);
    expect(rendered.length).toBeLessThan(manyBars.length);
  });
});
