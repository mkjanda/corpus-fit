import { existsSync, readFileSync, unlinkSync } from "fs";
import path from "path";
import { BRITANNICA_CORPUS_ID, isProtectedCorpusId } from "@/lib/corpus-sources";

export function encoderRoot(): string {
  const fromEnv = process.env.CORPUSFIT_ENCODER_DIR?.trim();
  if (fromEnv) {
    return fromEnv;
  }
  return path.join(process.cwd(), "services", "python", "var", "encoders");
}

export function encoderArtifactPaths(corpusId: number, root = encoderRoot()): string[] {
  const stem = String(corpusId);
  return [
    path.join(root, `${stem}.npz`),
    path.join(root, `${stem}.train.npz`),
    path.join(root, `${stem}.32.npz`),
    path.join(root, `${stem}.32.train.npz`),
  ];
}

export function encoderExists(corpusId: number, root = encoderRoot()): boolean {
  return existsSync(path.join(root, `${corpusId}.npz`));
}

/** Whether corpus ``corpusId`` still has a legacy autoencoder saved. */
export function isLegacyEncoder(corpusId: number, root = encoderRoot()): boolean {
  try {
    return !readFileSync(path.join(root, `${corpusId}.npz`)).includes("pca_mean.npy");
  } catch {
    return false;
  }
}

/** Delete saved encoder files for a user corpus. Corpus #1 is never touched. */
export function deleteEncoderArtifacts(corpusId: number, root = encoderRoot()): void {
  if (!Number.isInteger(corpusId) || corpusId === BRITANNICA_CORPUS_ID) {
    return;
  }
  if (isProtectedCorpusId(corpusId)) {
    return;
  }
  for (const filePath of encoderArtifactPaths(corpusId, root)) {
    try {
      unlinkSync(filePath);
    } catch (error) {
      const code = (error as NodeJS.ErrnoException).code;
      if (code !== "ENOENT") {
        throw error;
      }
    }
  }
}
