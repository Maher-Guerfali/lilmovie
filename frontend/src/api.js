// Thin client for the AI Movie Studio API (proxied under /api in dev).
const BASE = "/api";

async function request(path, options = {}) {
  const response = await fetch(`${BASE}${path}`, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  if (!response.ok) {
    const detail = await response.text();
    throw new Error(`${response.status}: ${detail}`);
  }
  return response.json();
}

export const api = {
  health: () => request("/health"),
  characters: () => request("/characters"),
  datasetProgress: (id) => request(`/characters/${id}/dataset`),
  pendingImages: (id) => request(`/characters/${id}/images?verdict=pending`),
  generateBatch: (id) =>
    request(`/characters/${id}/dataset/batch`, { method: "POST" }),
  approveImages: (id, paths) =>
    request(`/characters/${id}/images/approve`, {
      method: "POST",
      body: JSON.stringify({ paths }),
    }),
  caption: (id) => request(`/characters/${id}/caption`, { method: "POST" }),
  train: (id) => request(`/characters/${id}/train`, { method: "POST" }),
  jobs: () => request("/jobs"),
  imageUrl: (id, path) =>
    `${BASE}/characters/${id}/images/file?path=${encodeURIComponent(path)}`,
};
