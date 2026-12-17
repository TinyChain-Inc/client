import { createTinyChainClient } from "@tinychain/js";

export function createTinyChainClientAdapter({ runtime = "server", ...options } = {}) {
  const client = createTinyChainClient(options);
  const packageName = "@tinychain/js";
  let requestCount = 0;

  return {
    source: "real",
    packageName,
    async fetchDemoData({ scope = "unknown" } = {}) {
      requestCount += 1;
      const payload = await client.get("/healthz");
      return {
        ...(payload && typeof payload === "object" ? payload : { value: payload }),
        source: "real",
        packageName,
        runtime,
        scope,
        endpoint: client.endpoint,
        requestCount,
        fetchedAt: new Date().toISOString(),
        message: "Loaded real TinyChain package and executed request(GET /healthz).",
      };
    },
  };
}
