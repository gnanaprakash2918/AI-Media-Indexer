import { expect, it, vi } from "vitest";
import { fireEvent, render } from "@testing-library/react";
import { RequestError } from "../../api/client";
import { LibrarySettings } from "./Settings";

it("keeps the current selection and explains duplicate names", async () => {
  const save = vi
    .fn()
    .mockRejectedValueOnce(new RequestError(409))
    .mockResolvedValue(undefined);
  const library = {
    id: "1",
    role: "reviewer",
    title: "Studio",
    generation: null,
    actions: [],
    epoch: "0",
  };
  const view = render(<LibrarySettings library={library} saveLibrary={save} />);
  const field = view.getByLabelText("Library name");
  fireEvent.change(field, { target: { value: " Workshop " } });
  fireEvent.click(view.getByText("Rename library"));
  await view.findByText(/in use/);
  expect(save).toHaveBeenCalledWith("Workshop", false);
  fireEvent.change(view.getByLabelText("Action"), {
    target: { value: "create" },
  });
  fireEvent.change(field, { target: { value: "Cuts" } });
  fireEvent.click(view.getByText("Create library"));
  await view.findByText(/Library created/);
  expect(save).toHaveBeenLastCalledWith("Cuts", true);
});
