import { expect, it, vi } from "vitest";
import { render, screen } from "@testing-library/react";
import { Health } from "./Health";
it("reports an offline API", async () => {
  vi.stubGlobal("fetch", vi.fn().mockRejectedValue(new Error()));
  render(<Health />);
  expect(await screen.findByText("API unavailable")).toBeTruthy();
  vi.unstubAllGlobals();
});
