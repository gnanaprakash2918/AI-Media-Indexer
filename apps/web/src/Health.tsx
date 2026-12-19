import { useEffect, useState } from "react";
export function Health() {
  const [status, setStatus] = useState("Connecting");
  useEffect(() => {
    const controller = new AbortController();
    fetch("/health/live", { signal: controller.signal })
      .then((r) => r.json())
      .then((data) =>
        setStatus(data.status === "alive" ? "API online" : "API unavailable"),
      )
      .catch(() => {
        if (!controller.signal.aborted) setStatus("API unavailable");
      });
    return () => controller.abort();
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
