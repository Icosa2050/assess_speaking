export type LocalDraftConfirmation = {
  message: string;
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

export const confirmLocalDraft = (message: string, returnFocus?: HTMLElement): Promise<boolean> => {
  const listener = listeners.at(-1);
  if (!listener || !message.trim()) return Promise.resolve(false);
  return new Promise((resolve) => listener({
    message,
    returnFocus: returnFocus ?? (document.activeElement instanceof HTMLElement ? document.activeElement : null),
    resolve,
  }));
};
