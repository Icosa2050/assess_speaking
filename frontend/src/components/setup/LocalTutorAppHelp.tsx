import { useState } from "react";

import { Button } from "@/components/ui/Button";
import controls from "@/components/ui/controls.module.css";
import { LM_STUDIO_DOWNLOAD_URL, OLLAMA_DOWNLOAD_URL, OLLAMA_PULL_COMMAND } from "@/lib/setup/localTutor";

import styles from "./LocalTutorAppHelp.module.css";

type LocalTutorAppHelpProps = {
  translate: (key: string, vars?: Record<string, string | number>) => string;
};

/** Names the local tutor app, links to it, and offers the one model command to copy. */
export const LocalTutorAppHelp = ({ translate }: LocalTutorAppHelpProps) => {
  const [copyState, setCopyState] = useState<"idle" | "copied" | "failed">("idle");

  const copyCommand = async () => {
    try {
      await navigator.clipboard.writeText(OLLAMA_PULL_COMMAND);
      setCopyState("copied");
    } catch {
      setCopyState("failed");
    }
  };

  const linkClass = [controls.button, controls.secondary, styles.link].join(" ");

  return (
    <div className={styles.help} data-testid="runtime_setup.tutor_app">
      <div className={styles.links}>
        <a className={linkClass} href={OLLAMA_DOWNLOAD_URL} target="_blank" rel="noopener noreferrer">
          {translate("first_run.tutor_app_get_ollama")}
        </a>
        <a className={linkClass} href={LM_STUDIO_DOWNLOAD_URL} target="_blank" rel="noopener noreferrer">
          {translate("first_run.tutor_app_get_lmstudio")}
        </a>
      </div>
      <p>{translate("first_run.tutor_app_command")}</p>
      <div className={styles.command}>
        <code className={styles.code} data-testid="runtime_setup.tutor_app.command">{OLLAMA_PULL_COMMAND}</code>
        <Button size="small" onClick={() => void copyCommand()}>
          {translate("first_run.tutor_app_copy")}
        </Button>
      </div>
      <p
        role="status"
        className={[styles.copyStatus, copyState === "failed" ? styles.copyFailed : ""].filter(Boolean).join(" ")}
      >
        {copyState === "copied"
          ? translate("first_run.tutor_app_copied")
          : copyState === "failed"
            ? translate("first_run.tutor_app_copy_failed")
            : ""}
      </p>
    </div>
  );
};
