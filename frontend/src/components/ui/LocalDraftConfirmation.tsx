import { useEffect, useRef, useState } from "react";
import { Button } from "@/components/ui/Button";
import { createTranslator } from "@/lib/i18n";
import { registerLocalDraftConfirmation, type LocalDraftConfirmation as Confirmation } from "@/lib/runtime/confirmLocalDraft";
import type { UiLocale } from "@/lib/state/sessionDraft";
import styles from "./LocalDraftConfirmation.module.css";

export const LocalDraftConfirmation = ({ locale }: { locale: UiLocale }) => {
  const translate = createTranslator(locale);
  const queue = useRef<Confirmation[]>([]);
  const restoreFocus = useRef<HTMLElement | null>(null);
  const settling = useRef(false);
  const dialog = useRef<HTMLDialogElement>(null);
  const body = useRef<HTMLDivElement>(null);
  const [request, setRequest] = useState<Confirmation | null>(null);
  const button = (action: "cancel" | "accept") =>
    dialog.current?.querySelector<HTMLButtonElement>(`[data-testid="local-confirm-${action}"]`);

  useEffect(() => {
    const unregister = registerLocalDraftConfirmation((next) => {
      if (queue.current.length === 0) restoreFocus.current = next.returnFocus;
      queue.current.push(next);
      setRequest(queue.current[0]);
    });
    return () => {
      unregister();
      queue.current.splice(0).forEach((pending) => pending.resolve(false));
    };
  }, []);

  useEffect(() => {
    if (!request) {
      const target = restoreFocus.current;
      if (target) requestAnimationFrame(() => { if (target.isConnected) target.focus(); });
      restoreFocus.current = null;
      return;
    }
    settling.current = false;
    const element = dialog.current;
    if (!element) return;
    if (typeof element.showModal === "function") element.showModal();
    else element.setAttribute("open", "");
    button("cancel")?.focus();
    return () => {
      if (typeof element.close === "function" && element.open) element.close();
      else element.removeAttribute("open");
    };
  }, [request]);

  const finish = (accepted: boolean) => {
    if (settling.current) return;
    settling.current = true;
    const current = queue.current.shift();
    if (accepted && current?.options?.restoreFocusOnAccept === false) restoreFocus.current = null;
    current?.resolve(accepted);
    setRequest(queue.current[0] ?? null);
  };

  if (!request) return null;
  return <dialog
    ref={dialog}
    className={styles.dialog}
    aria-modal="true"
    aria-labelledby="local-draft-confirm-title"
    aria-describedby="local-draft-confirm-message"
    onCancel={(event) => { event.preventDefault(); finish(false); }}
    onKeyDown={(event) => {
      if (event.key === "Escape") {
        event.preventDefault();
        finish(false);
      } else if (event.key === "Tab") {
        const focusable = [body.current, button("cancel"), button("accept")]
          .filter((element): element is HTMLDivElement | HTMLButtonElement => element != null);
        const current = focusable.indexOf(document.activeElement as HTMLDivElement | HTMLButtonElement);
        event.preventDefault();
        focusable[(current + (event.shiftKey ? focusable.length - 1 : 1)) % focusable.length]?.focus();
      }
    }}
  >
    <div ref={body} className={styles.body} role="region" aria-labelledby="local-draft-confirm-title" tabIndex={0}>
      <h2 id="local-draft-confirm-title">{request.options?.title ?? translate("common.confirm_title")}</h2>
      <p id="local-draft-confirm-message">{request.message}</p>
    </div>
    <div className={styles.actions}>
      <Button type="button" variant="secondary" onClick={() => finish(false)} data-testid="local-confirm-cancel">{request.options?.cancel ?? translate("common.cancel")}</Button>
      <Button type="button" variant="danger" onClick={() => finish(true)} data-testid="local-confirm-accept">{request.options?.accept ?? translate("common.confirm")}</Button>
    </div>
  </dialog>;
};
