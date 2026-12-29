/** Upload and question limits for the CorpusFit résumé page. */

export const PAGE_LIMIT = 2500;
export const QUESTION_DAILY_LIMIT = 20;
/** Word, Markdown, plain-text, and .tab files are estimated at this many characters per page. */
export const CHARS_PER_PAGE = 3000;

export const ACCEPTED_EXTENSIONS = [".pdf", ".docx", ".txt", ".text", ".md", ".tab"] as const;
export const FILE_INPUT_ACCEPT = ACCEPTED_EXTENSIONS.join(",");
export const UNSUPPORTED_FILE_MESSAGE =
  "Upload PDF, Word (.docx), Markdown, plain text, or .tab files.";

export type PageMethod = "pdf-pages" | "character-estimate";

export function extensionOf(filename: string): string {
  const index = filename.lastIndexOf(".");
  return index >= 0 ? filename.slice(index).toLowerCase() : "";
}

export function isAcceptedFilename(filename: string): boolean {
  return (ACCEPTED_EXTENSIONS as readonly string[]).includes(extensionOf(filename));
}

export function findUnsupportedFilenames(files: readonly Pick<File, "name">[]): string[] {
  return files.filter((file) => !isAcceptedFilename(file.name)).map((file) => file.name);
}

export function estimatePagesFromText(text: string): number {
  const stripped = text.trim();
  if (!stripped) {
    return 0;
  }
  return Math.max(1, Math.ceil(stripped.length / CHARS_PER_PAGE));
}

/** Count `/Type /Page` objects in a PDF, ignoring `/Type /Pages`. */
export function countPdfPagesFromBytes(bytes: Uint8Array): number | null {
  const text = new TextDecoder("latin1").decode(bytes);
  const matches = text.match(/\/Type\s*\/Page(?!s)\b/g);
  if (!matches || matches.length === 0) {
    return null;
  }
  return matches.length;
}

export function totalPages(pages: number[]): number {
  return pages.reduce((sum, value) => sum + value, 0);
}

/** Pages already trained plus pages from documents added afterwards. */
export function combinedPageTotal(trainedPages: number, addedPages: number): number {
  return trainedPages + addedPages;
}

export function isOverPageLimit(total: number, limit = PAGE_LIMIT): boolean {
  return total > limit;
}

export function remainingQuestions(
  used: number,
  limit = QUESTION_DAILY_LIMIT,
): number {
  return Math.max(0, limit - used);
}

export function canAskQuestion(used: number, limit = QUESTION_DAILY_LIMIT): boolean {
  return used < limit;
}

/** Calendar day used for the daily question quota (UTC). */
export function utcDateKey(date = new Date()): string {
  return date.toISOString().slice(0, 10);
}
