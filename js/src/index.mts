import { decodeResponse } from "./response.mts";

function requireEndpoint(endpoint) {
  if (typeof endpoint !== "string" || endpoint.length === 0) {
    throw new Error("TinyChain JS client requires a non-empty endpoint");
  }

  return endpoint;
}

function resolveUrl(endpoint, path) {
  if (typeof path !== "string" || path.length === 0) {
    throw new Error("TinyChain JS client requires a non-empty request path");
  }

  if (path.startsWith("http://") || path.startsWith("https://")) {
    return path;
  }

  return new URL(path, endpoint).toString();
}

function normalizeHeaders(headers, hasBody) {
  const normalized = new Headers(headers);
  if (!normalized.has("accept")) normalized.set("accept", "application/json");
  if (hasBody && !normalized.has("content-type")) normalized.set("content-type", "application/json");

  return normalized;
}

export function createTinyChainClient({ endpoint, maxMaterializationBytes = 64 * 1024 * 1024 } = {}) {
  const baseEndpoint = requireEndpoint(endpoint);
  if (!Number.isSafeInteger(maxMaterializationBytes) || maxMaterializationBytes <= 0) {
    throw new TypeError("expected a positive HTTP response byte bound");
  }

  return {
    endpoint: baseEndpoint,
    async request({ method = "GET", path = "/healthz", headers, body, signal } = {}) {
      const url = resolveUrl(baseEndpoint, path);
      const hasBody = body !== undefined;
      const response = await fetch(url, {
        method,
        redirect: "error",
        signal,
        headers: normalizeHeaders(headers, hasBody),
        body: hasBody ? JSON.stringify(body) : undefined
      });

      if (!response.ok) {
        await response.body?.cancel();
        throw new Error(
          `TinyChain request failed (${method} ${path}): HTTP ${response.status} ${response.statusText}`
        );
      }

      return decodeResponse(response, maxMaterializationBytes);
    },

    async get(path, options = {}) {
      return this.request({
        ...options,
        method: "GET",
        path
      });
    }
  };
}
