import { createContext, useContext, useLayoutEffect, useRef, useState, type ReactNode, type RefObject } from "react";

type Request = { action: boolean; y: number } | null;
const Focus = createContext<RefObject<Request> | null>(null);

// The take owns focus only on entry or while replacing a control the learner used.
export function TakePhases({ children }: { children: ReactNode }) {
  const request = useRef<Request>({ action: false, y: window.scrollY });
  useLayoutEffect(() => {
    const release = () => { request.current = null; };
    // Removing controls can shorten the page. A scroll event for the new
    // layout arrives after the heading has already measured that position.
    const scrolled = () => { if (request.current?.y !== window.scrollY) release(); };
    window.addEventListener("scroll", scrolled);
    document.addEventListener("focusin", release);
    return () => {
      window.removeEventListener("scroll", scrolled);
      document.removeEventListener("focusin", release);
    };
  }, []);
  return <Focus.Provider value={request}>
    <div onClickCapture={event => {
      if ((event.target as Element).closest("button")) request.current = { action: true, y: window.scrollY };
    }}>{children}</div>
  </Focus.Provider>;
}

export function PhaseHeading({ children, testId, active, loading, actionOnly, className }: {
  children: string; testId?: string; active?: boolean; loading?: boolean; actionOnly?: boolean; className?: string;
}) {
  const request = useContext(Focus);
  // Check status can return to a bare action. Give it a heading only on
  // explicit entry, without duplicating the page title on a passive update.
  const [visible, setVisible] = useState(!actionOnly);
  const title = useRef<HTMLHeadingElement>(null);
  useLayoutEffect(() => {
    if (!request?.current) return;
    if (!request.current.action && !active) {
      if (!loading) request.current = null;
      return;
    }
    if (!title.current) return setVisible(true);
    title.current.focus({ preventScroll: true });
    // While sending, keep a focus target until the server answers. Moving
    // elsewhere in the meantime releases this one-shot request.
    request.current = loading ? { action: true, y: window.scrollY } : null;
    if (!loading) title.current.scrollIntoView?.({ block: "start" });
  }, [request, active, loading, children, visible]);
  if (!visible) return null;
  return <h3 ref={title} tabIndex={-1} style={{ scrollMarginBlockStart: "0.5rem" }} aria-live="polite" data-testid={testId} className={className}>{children}</h3>;
}
