import escapeHtml from "escape-html";
import serialize from "serialize-javascript";

export { escapeHtml };
export { renderDocument } from "./renderDocument.mts";

export function serializeForInlineScript(value) {
  return serialize(value, { isJSON: true });
}
