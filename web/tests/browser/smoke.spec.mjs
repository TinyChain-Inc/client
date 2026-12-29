import { test, expect } from "@playwright/test";
import { close, createMockTinyChainServer, listen } from "../helpers/mockTinyChainServer.mjs";

const TINYCHAIN_MOCK_PORT = 18702;

let mockTinyChain;

test.beforeAll(async () => {
  mockTinyChain = createMockTinyChainServer({ cors: true });
  await listen(mockTinyChain, { port: TINYCHAIN_MOCK_PORT });
});

test.afterAll(async () => {
  if (mockTinyChain) {
    await close(mockTinyChain);
  }
});

// React 18.3 reports a hydration mismatch both as console errors (for example
// "Warning: Text content did not match") and as uncaught page errors ("Hydration
// failed because the initial UI does not match..."), so both are watched.
const HYDRATION_ERROR = /did not match|hydrat/i;

test("hydrates and refreshes TinyChain data in the browser", async ({ page }) => {
  const pageErrors = [];
  const hydrationErrors = [];
  page.on("pageerror", (error) => pageErrors.push(error.message));
  page.on("console", (message) => {
    if (message.type() === "error" && HYDRATION_ERROR.test(message.text())) {
      hydrationErrors.push(message.text());
    }
  });

  await page.goto("/", { waitUntil: "networkidle" });

  await expect(page.getByTestId("row-value-runtime")).toHaveText("server");
  await page.getByTestId("refresh-button").click();
  await expect(page.getByTestId("row-value-runtime")).toHaveText("browser");

  expect.soft(pageErrors, "uncaught page errors").toEqual([]);
  expect.soft(hydrationErrors, "hydration console errors").toEqual([]);
});
