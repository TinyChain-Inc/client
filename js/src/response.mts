import { Tokenizer, TokenType } from "@streamparser/json";

const CHUNK_BYTES = 4096;
const MAX_DEPTH = 16;
const COLLECTIONS = new Set(["btree", "table", "tensor"].map(
  name => "/state/collection/" + name
));

function invalid(message) {
  return Object.assign(new Error(message), { code: "invalid_response" });
}

class Tokens {
  constructor(body, limit) {
    this.reader = body.getReader();
    this.limit = limit;
    this.offset = 0;
    this.bound = limit;
    this.pending = new Uint8Array();
    this.queue = [];
    this.index = 0;
    this.ended = false;

    // The tokenizer owns strings, numbers, escapes and UTF-8 across chunks.
    this.parser = new Tokenizer({ stringBufferSize: CHUNK_BYTES, numberBufferSize: CHUNK_BYTES });
    this.parser.onToken = token => this.queue.push(token);
    this.parser.onError = error => { throw invalid(error.message); };
  }

  async peek() {
    while (this.index === this.queue.length) {
      if (this.ended) return undefined;
      this.queue = [];
      this.index = 0;

      while (this.pending.length === 0) {
        const { done, value } = await this.reader.read();
        if (!this.reader) return undefined;
        if (done) {
          this.ended = true;
          this.parser.end();
          return this.queue[0];
        }

        this.pending = value;
      }

      const size = Math.min(this.pending.length, CHUNK_BYTES, this.bound - this.offset);
      if (size <= 0) {
        throw Object.assign(new Error("HTTP response value exceeds the byte bound"), {
          code: "payload_too_large"
        });
      }

      this.offset += size;
      this.parser.write(this.pending.subarray(0, size));
      this.pending = this.pending.subarray(size);
    }

    return this.queue[this.index];
  }

  async take(expected) {
    const token = await this.peek();
    if (!token || (expected !== undefined && token.token !== expected)) {
      throw invalid("unexpected JSON token in HTTP response");
    }

    this.queue[this.index++] = undefined;
    return token;
  }

  async finish() {
    if (await this.peek()) throw invalid("unexpected trailing JSON response data");
  }

  async close() {
    const reader = this.reader;
    if (!reader) return;
    this.reader = undefined;
    const done = this.ended;
    this.ended = true;
    this.parser = undefined;
    this.pending = new Uint8Array();
    this.queue = [];
    this.index = 0;

    try {
      if (!done) await reader.cancel();
    } finally {
      reader.releaseLock();
    }
  }
}

async function readValue(tokens, depth) {
  if (!depth) throw invalid("HTTP response nesting exceeds limit");
  const { token, value } = await tokens.take();
  switch (token) {
    case TokenType.LEFT_BRACE:
      return readMap(tokens, depth - 1);
    case TokenType.LEFT_BRACKET: {
      const result = [];
      if ((await tokens.peek())?.token === TokenType.RIGHT_BRACKET) {
        await tokens.take(TokenType.RIGHT_BRACKET);
        return result;
      }

      for (;;) {
        result.push(await readValue(tokens, depth - 1));
        const { token: separator } = await tokens.take();
        if (separator === TokenType.RIGHT_BRACKET) return result;
        if (separator !== TokenType.COMMA) throw invalid("expected a JSON array separator");
      }
    }
    case TokenType.NUMBER:
      if (!Number.isFinite(value)) throw invalid("JSON number exceeds the supported range");
      return value;
    case TokenType.STRING:
    case TokenType.TRUE:
    case TokenType.FALSE:
    case TokenType.NULL:
      return value;
    default:
      throw invalid("expected a JSON value in HTTP response");
  }
}

async function readMap(tokens, depth, firstKey) {
  const result = {};
  if (firstKey === undefined && (await tokens.peek())?.token === TokenType.RIGHT_BRACE) {
    await tokens.take(TokenType.RIGHT_BRACE);
    return result;
  }

  let key = firstKey ?? (await tokens.take(TokenType.STRING)).value;
  for (;;) {
    if (COLLECTIONS.has(key)) {
      throw Object.assign(new Error("nested HTTP collections must be requested separately"), {
        code: "unsupported"
      });
    }

    if (Object.hasOwn(result, key)) throw invalid("duplicate JSON response member");
    await tokens.take(TokenType.COLON);
    const value = await readValue(tokens, depth);
    Object.defineProperty(result, key, { value, enumerable: true, writable: true, configurable: true });
    const { token } = await tokens.take();
    if (token === TokenType.RIGHT_BRACE) return result;
    if (token !== TokenType.COMMA) throw invalid("expected a JSON object separator");
    key = (await tokens.take(TokenType.STRING)).value;
  }
}

function collectionRows(tokens, delimiter) {
  let active = false;
  return {
    [Symbol.asyncIterator]() { return this; },
    async next() {
      if (active) throw new TypeError("an HTTP row is already being read");
      if (!tokens.reader) return { done: true };
      active = true;
      // Bytes already tokenized after the delimiter count toward the next row.
      tokens.bound = delimiter.offset + 1 + tokens.limit;
      try {
        if (delimiter.token === TokenType.LEFT_BRACKET &&
            (await tokens.peek())?.token === TokenType.RIGHT_BRACKET) {
          delimiter = await tokens.take(TokenType.RIGHT_BRACKET);
        }
        if (delimiter.token === TokenType.RIGHT_BRACKET) {
          await tokens.take(TokenType.RIGHT_BRACKET);
          await tokens.take(TokenType.RIGHT_BRACE);
          await tokens.finish();
          await tokens.close();
          return { done: true };
        }

        const value = await readValue(tokens, MAX_DEPTH);
        delimiter = await tokens.take();
        if (delimiter.token !== TokenType.RIGHT_BRACKET && delimiter.token !== TokenType.COMMA) {
          throw invalid("expected a collection row separator");
        }
        return { done: false, value };
      } catch (error) {
        await tokens.close();
        throw error;
      } finally {
        active = false;
      }
    },

    async return() {
      await tokens.close();
      return { done: true };
    }
  };
}

export async function decodeResponse(response, limit) {
  if (response.status === 204) return undefined;
  const media = response.headers.get("content-type")?.split(";", 1)[0].trim().toLowerCase();
  if (media !== undefined && media !== "application/json") {
    await response.body?.cancel();
    throw invalid("unsupported response content type");
  }

  if (!response.body) {
    if (response.status === 201) return undefined;
    throw invalid("missing JSON response");
  }

  const tokens = new Tokens(response.body, limit);
  let retained = false;
  try {
    const first = await tokens.peek();
    if (!first && response.status === 201) return undefined;
    let result;
    if (first?.token === TokenType.LEFT_BRACE) {
      await tokens.take(TokenType.LEFT_BRACE);
      const token = await tokens.peek();
      const key = token?.token === TokenType.STRING ? (await tokens.take()).value : undefined;
      if (COLLECTIONS.has(key)) {
        await tokens.take(TokenType.COLON);
        await tokens.take(TokenType.LEFT_BRACKET);
        const schema = await readValue(tokens, MAX_DEPTH);
        await tokens.take(TokenType.COMMA);
        const open = await tokens.take(TokenType.LEFT_BRACKET);
        retained = true;
        return { [key]: [schema, collectionRows(tokens, open)] };
      }

      result = await readMap(tokens, MAX_DEPTH - 1, key);
    } else {
      result = await readValue(tokens, MAX_DEPTH);
    }
    await tokens.finish();
    return result;
  } finally {
    if (!retained) await tokens.close();
  }
}
