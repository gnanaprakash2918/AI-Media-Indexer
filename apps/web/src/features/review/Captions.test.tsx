import { afterEach, expect, it, vi } from "vitest";
import { act, cleanup, render } from "@testing-library/react";
import type { Client } from "../../api/client";
import { CaptionLines, TimedCaptions } from "./Captions";

afterEach(cleanup);

it("uses exclusive cue ends, literal text and separate directions for overlapping speakers", () => {
  const cues = [
    { id: "a", text: "<b>speaker</b>", start_ms: 5, end_ms: 10 },
    { id: "b", text: "مرحبا", language: "ar", start_ms: 8, end_ms: 11 },
  ];
  const view = render(<CaptionLines cues={cues} at={8} />);
  expect(view.getByText("<b>speaker</b>").tagName).toBe("SPAN");
  expect(view.getByText("مرحبا").dir).toBe("auto");
  view.rerender(<CaptionLines cues={cues} at={10} />);
  expect(view.queryByText("<b>speaker</b>")).toBeNull();
  expect(view.getByText("مرحبا")).toBeTruthy();
  view.rerender(<CaptionLines cues={cues} at={11} />);
  expect(view.container.textContent).toBe("");
});

it("keeps overlapping windows seamless and discards a late reply on a recording change", async () => {
  const start = 360000000;
  const cue = {
    id: "a",
    text: "Earlier recording",
    start_ms: start + 29000,
    end_ms: start + 34000,
  };
  let finish!: (data: unknown) => void;
  const api = vi
    .fn<Client>()
    .mockResolvedValueOnce({ items: [cue] })
    .mockImplementationOnce(
      () =>
        new Promise((resolve) => {
          finish = resolve;
        }),
    )
    .mockResolvedValueOnce({ items: [{ ...cue, text: "Current recording" }] });
  const player = (video: string, at: number) => (
    <TimedCaptions
      api={api as Client}
      video={video}
      at={start + at}
      end={start + 120000}
    />
  );
  const view = render(player("one", 29000));
  expect(await view.findByText(cue.text)).toBeTruthy();
  view.rerender(player("one", 29999));
  expect(api).toHaveBeenCalledTimes(1);
  view.rerender(player("one", 30000));
  expect(view.getByText(cue.text)).toBeTruthy();
  expect(api.mock.calls[1][0]).toBe(
    "/videos/one/window?start_ms=360030000&end_ms=360090000",
  );
  view.rerender(player("two", 31000));
  expect(view.queryByText(cue.text)).toBeNull();
  expect(api.mock.calls[1][1]?.signal?.aborted).toBe(true);
  await act(async () => finish({ items: [cue] }));
  expect(await view.findByText("Current recording")).toBeTruthy();
  expect(view.queryByText(cue.text)).toBeNull();
});
