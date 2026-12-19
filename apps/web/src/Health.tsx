import { useEffect, useState } from "react";
export function Health() {
  const [status, setStatus] = useState("Connecting");
  useEffect(() => {
    const controller = new AbortController();
    let timer: number;
    async function check() {
      let online = false;
      try {
        const response = await fetch("/health/live", {
          signal: AbortSignal.any([
            controller.signal,
            AbortSignal.timeout(4000),
          ]),
          cache: "no-store",
        });
        online = response.ok && (await response.json()).status === "alive";
      } catch {
        if (controller.signal.aborted) return;
      }
      if (!controller.signal.aborted) {
        setStatus(online ? "API online" : "API unavailable");
        timer = window.setTimeout(check, online ? 20000 : 2000);
      }
    }
    void check();
    return () => {
      window.clearTimeout(timer);
      controller.abort();
    };
  }, []);
  return (
    <span
      role="status"
      className="health"
      data-online={status === "API online"}
    >
      {status}
    </span>
  );
}
