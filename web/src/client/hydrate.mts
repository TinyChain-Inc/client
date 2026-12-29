import { AppRegistry } from "react-native-web";

import { App } from "../shared/App.mts";
import { APP_NAME, APP_ROOT_ID, WINDOW_STATE_KEY } from "../shared/constants.mts";
import { createTinyChainClientAdapter } from "../shared/tinychain/adapter.mts";

function readInitialState() {
  const value = window[WINDOW_STATE_KEY];
  if (value && typeof value === "object") {
    return value;
  }

  return {
    tinychain: {
      source: "bootstrap",
      packageName: "uninitialized",
      runtime: "browser",
      scope: "hydrate-bootstrap",
      endpoint: null,
      requestCount: 0,
      fetchedAt: new Date().toISOString(),
      message: "No initial state found in window.",
    },
  };
}

export async function hydrateTinyChainWebDemo() {
  const root = document.getElementById(APP_ROOT_ID);
  if (!root) {
    return;
  }

  const initialState = readInitialState();
  const tinychainClient = await createTinyChainClientAdapter({
    runtime: "browser",
    endpoint: initialState.tinychain?.endpoint,
  });

  // The server renders through AppRegistry, which wraps `App` in React Native
  // Web's AppContainer. Hydrate through the same registry so both trees match.
  AppRegistry.registerComponent(APP_NAME, () => App);
  AppRegistry.runApplication(APP_NAME, {
    initialProps: {
      initialData: initialState.tinychain,
      tinychainClient,
    },
    rootTag: root,
    hydrate: true,
  });
}

export { createTinyChainClientAdapter };
