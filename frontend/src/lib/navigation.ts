export const INTERNAL_V5 = import.meta.env.VOSTAVO_INTERNAL_V5 === true;

export const PRACTICE_PATHS: readonly string[] = [
  "/runtime-setup",
  "/session-setup",
  "/speak",
  "/rehearsal",
  "/review",
];

export const isPracticePath = (pathname: string): boolean => PRACTICE_PATHS.includes(pathname);
