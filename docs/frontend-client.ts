export type Material = "cardboard" | "glass" | "metal" | "paper" | "plastic" | "trash";

export interface Prediction {
  label: Material;
  score: number;
  class_scores: Record<Material, number>;
  model: string;
  elapsed_ms: number;
  score_note: string;
}

/** Pass the backend URL supplied by its owner; let fetch set multipart headers. */
export async function classifyPicture(
  file: File,
  apiBaseUrl: string,
  signal?: AbortSignal,
): Promise<Prediction> {
  const form = new FormData();
  form.append("file", file);
  const response = await fetch(apiBaseUrl.replace(/\/+$/, "") + "/predict", {
    method: "POST",
    body: form,
    signal,
  });
  const payload = await response.json().catch(() => null);
  if (!response.ok) {
    const detail = payload?.detail;
    throw new Error(
      typeof detail === "string" ? detail : "Classification failed (HTTP " + response.status + ")",
    );
  }
  return payload as Prediction;
}
