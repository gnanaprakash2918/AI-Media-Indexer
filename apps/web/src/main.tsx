import { startDiagnostics } from "./telemetry";
import { createRoot } from "react-dom/client";
import { BrowserRouter } from "react-router-dom";
import "@fontsource-variable/inter/index.css";
import "@fontsource-variable/manrope/index.css";
import "./styles/tokens.css";
import "./styles/base.css";
import { App } from "./app/App";
try {
  if (localStorage.getItem("indexer-theme") === "light") {
    document.documentElement.dataset.theme = "light";
    document
      .querySelector('meta[name="theme-color"]')
      ?.setAttribute("content", "#f7f8fc");
  }
} catch {
  /* Start in dark mode when the preference is unavailable. */
}
startDiagnostics();
createRoot(document.getElementById("root")!).render(
  <BrowserRouter>
    <App />
  </BrowserRouter>,
);
