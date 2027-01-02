export type LocalDraftConfirmation = {
  message: string;
  options?: { title?: string; cancel: string; accept: string; restoreFocusOnAccept?: boolean };
  returnFocus: HTMLElement | null;
  resolve: (accepted: boolean) => void;
};

const listeners: Array<(request: LocalDraftConfirmation) => void> = [];

export const registerLocalDraftConfirmation = (listener: (request: LocalDraftConfirmation) => void): (() => void) => {
  listeners.push(listener);
  return () => {
    const index = listeners.indexOf(listener);
    if (index >= 0) listeners.splice(index, 1);
  };
};

export const confirmLocalDraft = (
  message: string, returnFocus?: HTMLElement, options?: LocalDraftConfirmation["options"],
): Promise<boolean> => {
  const listener = listeners.at(-1);
  if (!listener || !message.trim()) return Promise.resolve(false);
  return new Promise((resolve) => listener({
    message,
    options,
    returnFocus: returnFocus ?? (document.activeElement instanceof HTMLElement ? document.activeElement : null),
    resolve,
  }));
};
