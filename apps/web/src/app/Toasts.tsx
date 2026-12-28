import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useRef,
  useState,
  type ReactNode,
} from "react";
import Cancel01Icon from "@hugeicons/core-free-icons/Cancel01Icon";
import { Checkmark } from "./Checkmark";
import { Icon } from "./Icon";

type Notice = { id: number; topic: string; message: string };
const Notifications = createContext<(topic: string, message: string) => void>(
  () => {},
);
export const useNotify = () => useContext(Notifications);

function Toast({
  notice,
  dismiss,
}: {
  notice: Notice;
  dismiss: (id: number) => void;
}) {
  const remaining = useRef(5000);
  const [hover, setHover] = useState(false);
  const [focus, setFocus] = useState(false);
  useEffect(() => {
    if (hover || focus) return;
    const start = performance.now();
    const timer = setTimeout(() => dismiss(notice.id), remaining.current);
    return () => {
      clearTimeout(timer);
      remaining.current -= performance.now() - start;
    };
  }, [notice.id, hover, focus, dismiss]);
  return (
    <div
      className="toast"
      onMouseEnter={() => setHover(true)}
      onMouseLeave={() => setHover(false)}
      onFocus={() => setFocus(true)}
      onBlur={() => setFocus(false)}
    >
      <Checkmark />
      <span>{notice.message}</span>
      <button
        className="icon-button"
        aria-label={"Dismiss " + notice.message}
        onClick={() => dismiss(notice.id)}
      >
        <Icon icon={Cancel01Icon} size={16} />
      </button>
    </div>
  );
}

export function ToastProvider({ children }: { children: ReactNode }) {
  const sequence = useRef(0);
  const [items, setItems] = useState<Notice[]>([]);
  const notify = useCallback((topic: string, message: string) => {
    const item = { id: ++sequence.current, topic, message };
    setItems((list) => [
      ...list.filter((n) => n.topic !== topic).slice(-2),
      item,
    ]);
  }, []);
  const dismiss = useCallback(
    (id: number) => setItems((list) => list.filter((n) => n.id !== id)),
    [],
  );
  return (
    <Notifications.Provider value={notify}>
      {children}
      <div className="toast-stack" aria-live="polite" aria-relevant="additions">
        {items.map((notice) => (
          <Toast key={notice.id} notice={notice} dismiss={dismiss} />
        ))}
      </div>
    </Notifications.Provider>
  );
}
