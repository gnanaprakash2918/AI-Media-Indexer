import { useEffect, useState } from "react";
import type { Client } from "./client";

export function useLoad<T>(api: Client, path: string) {
  const [value, set] = useState<T>();
  const [error, fail] = useState(false);
  useEffect(() => {
    const ac = new AbortController();
    fail(false);
    set(undefined);
    api<T>(path, { signal: ac.signal })
      .then((data) => {
        if (!ac.signal.aborted) set(data);
      })
      .catch(() => {
        if (!ac.signal.aborted) fail(true);
      });
    return () => ac.abort();
  }, [api, path]);
  return { value, error };
}
