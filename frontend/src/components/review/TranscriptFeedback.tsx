import { useId, useState } from "react";
import styles from "./TranscriptFeedback.module.css";

type Suggestion = { original: string; suggestion: string; explanation: string; listenToCheck?: boolean };
type Translate = (key: string, vars?: Record<string, string | number>) => string;

type Segment = { text: string; suggestion?: Suggestion; suggestions?: Suggestion[] };
const isWordChar = (value: string | undefined): boolean => Boolean(value && /[\p{L}\p{N}_]/u.test(value));
export function transcriptSegments(transcript: string, suggestions: Suggestion[]): Segment[] {
  const matches: { start: number; end: number; suggestions: Suggestion[] }[] = [];
  const addAvailableMatches = (suggestion: Suggestion, firstOnly: boolean) => {
    if (!suggestion.original.trim() || !suggestion.suggestion.trim()) return;
    let start = transcript.indexOf(suggestion.original);
    let firstOverlap: { start: number; end: number } | null = null;
    while (start >= 0) {
      const end = start + suggestion.original.length;
      const wholePhrase = !(isWordChar(transcript[start - 1]) && isWordChar(suggestion.original[0])) &&
        !(isWordChar(transcript[end]) && isWordChar(suggestion.original.at(-1)));
      if (wholePhrase && !matches.some(match => start < match.end && end > match.start)) {
        matches.push({ start, end, suggestions: [suggestion] });
        if (firstOnly) return;
      } else if (wholePhrase && firstOnly && !firstOverlap) {
        firstOverlap = { start, end };
      }
      start = transcript.indexOf(suggestion.original, start + 1);
    }
    if (firstOnly && firstOverlap) {
      const merged = matches.filter(match => firstOverlap.start < match.end && firstOverlap.end > match.start);
      const kept = matches.filter(match => !merged.includes(match));
      matches.splice(0, matches.length, ...kept, {
        start: Math.min(firstOverlap.start, ...merged.map(match => match.start)),
        end: Math.max(firstOverlap.end, ...merged.map(match => match.end)),
        suggestions: [...merged.flatMap(match => match.suggestions), suggestion],
      });
    }
  };
  // First preserve one available location per suggestion, then mark every remaining free occurrence.
  for (const suggestion of suggestions) addAvailableMatches(suggestion, true);
  for (const suggestion of suggestions) addAvailableMatches(suggestion, false);
  matches.sort((a, b) => a.start - b.start);
  const segments: Segment[] = [];
  let cursor = 0;
  for (const match of matches) {
    if (match.start > cursor) segments.push({ text: transcript.slice(cursor, match.start) });
    segments.push({ text: transcript.slice(match.start, match.end), suggestion: match.suggestions[0], suggestions: match.suggestions });
    cursor = match.end;
  }
  if (cursor < transcript.length) segments.push({ text: transcript.slice(cursor) });
  return segments;
}

export function TranscriptFeedback({ transcript, suggestions, translate }: {
  transcript: string; suggestions: Suggestion[]; translate: Translate;
}) {
  const id = useId();
  const [open, setOpen] = useState<number | null>(null);
  const segments = transcriptSegments(transcript, suggestions);
  if (!segments.some(segment => segment.suggestion)) return null;
  let annotationIndex = -1;
  return <div className={styles.panel} data-testid="transcript-feedback">
    <p className={styles.label}>{translate("history_slice10.annotation_intro")}</p>
    <p className={styles.transcript}>{segments.map((segment, index) => {
      if (!segment.suggestion) return <span key={index}>{segment.text}</span>;
      annotationIndex += 1;
      const number = annotationIndex;
      const detailId = `${id}-annotation-${number}`;
      return <span key={index} className={styles.annotation}>
        <button type="button" className={styles.phrase} aria-expanded={open === number} aria-controls={detailId}
          aria-label={translate("history_slice10.annotation_label", { phrase: segment.text })}
          aria-describedby={open === number ? detailId : undefined} onClick={() => setOpen(open === number ? null : number)}>
          {segment.text}<span aria-hidden="true"> ✦</span>
        </button>
        <span id={detailId} className={styles.detail} hidden={open !== number}>
          {segment.suggestions?.map((suggestion, suggestionIndex) => <span key={suggestionIndex} style={{ display: "block" }}>
            {translate("history_slice10.annotation_suggestion", { suggestion: suggestion.suggestion })} {suggestion.explanation}
            {suggestion.listenToCheck ? ` ${translate("tutor.listen_to_check")}` : ""}
          </span>)}
        </span>
      </span>;
    })}</p>
  </div>;
}
