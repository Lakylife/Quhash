#!/usr/bin/env node
// Quhash v1, independent light verifier. Supply the expected context separately.
// No table, network connection or third-party packages are needed.
import { createHash } from 'node:crypto';
import { closeSync, constants, fstatSync, openSync, readSync, realpathSync } from 'node:fs';
import { fileURLToPath } from 'node:url';

const profiles = new Map([['demo', [0, 12]], ['lab', [1, 18]], ['field', [2, 25]]]);
const contextKeys = ['profile', 'network', 'height', 'anchor', 'header', 'target'];
const proofKeys = ['nonce', 'digest'];

function check(ok) {
  if (!ok) throw new TypeError('Invalid Quhash input.');
}

function shape(obj, keys) {
  check(obj && typeof obj === 'object' && !Array.isArray(obj)
    && Object.keys(obj).length === keys.length && keys.every(k => Object.hasOwn(obj, k)));
}

function uint64(s) {
  check(typeof s === 'string' && s.length <= 20 && /^(0|[1-9][0-9]*)$/.test(s));
  const n = BigInt(s);
  check(n <= 0xffffffffffffffffn);
  return n;
}

function bytes32(s) {
  check(typeof s === 'string' && s.length === 64 && /^[0-9a-f]{64}$/.test(s));
  return Buffer.from(s, 'hex');
}

function u32(n) {
  const b = Buffer.alloc(4);
  b.writeUInt32BE(n);
  return b;
}

function u64(n) {
  const b = Buffer.alloc(8);
  b.writeBigUInt64BE(n);
  return b;
}

function hash(...parts) {
  const h = createHash('sha256');
  for (const part of parts) h.update(part);
  return h.digest();
}

function evaluate(ctx, nonce) {
  shape(ctx, contextKeys);
  check(profiles.has(ctx.profile));
  check(Number.isInteger(ctx.network) && ctx.network >= 1 && ctx.network <= 0xffffffff);
  const [id, logRows] = profiles.get(ctx.profile);
  const height = uint64(ctx.height);
  const counter = uint64(nonce);
  const anchor = bytes32(ctx.anchor);
  const header = bytes32(ctx.header);
  const target = bytes32(ctx.target);
  check(target.some(b => b !== 0));
  const seed = hash('Quhash/1/epoch', Buffer.from([id]), u32(ctx.network),
                    u64(height / 4096n), anchor);
  const work = hash('Quhash/1/work', seed, u64(height), header, target);
  const bankSize = 2 ** (logRows - 3);
  let state = hash(work, u64(counter));
  for (let pass = 0; pass < 4; pass++) {
    const start = state[0] & 7;
    const stride = (state[1] & 7) | 1;
    for (let j = 0; j < 8; j++) {
      const bank = (start + j * stride) & 7;
      const index = bank * bankSize + (state.readUInt32BE(4) & (bankSize - 1));
      let row = hash(seed, u32(index));
      for (let r = 1; r < 32; r++) row = hash(row);
      state = hash(state, row);
    }
  }
  return { value: hash('Quhash/1/final', work, state), target };
}

export function digest(context, nonceString) {
  return evaluate(context, nonceString).value.toString('hex');
}

export function verify(context, proof) {
  try {
    shape(proof, proofKeys);
    const claimed = bytes32(proof.digest);
    const { value, target } = evaluate(context, proof.nonce);
    return value.equals(claimed) && value.compare(target) <= 0;
  } catch {
    return false;
  }
}

function readObject(path) {
  const limit = 4096;
  const fd = openSync(path, constants.O_RDONLY | constants.O_NONBLOCK);
  try {
    const stat = fstatSync(fd);
    check(stat.isFile() && stat.size <= limit);
    const buf = Buffer.alloc(limit + 1);
    let size = 0;
    while (size <= limit) {
      const n = readSync(fd, buf, size, buf.length - size, null);
      if (!n) break;
      size += n;
    }
    check(size <= limit);
    const text = new TextDecoder('utf-8', { fatal: true }).decode(buf.subarray(0, size));
    const obj = JSON.parse(text);
    // Both wire objects are flat. Ignore quoted strings when counting keys so
    // duplicates cannot disappear in JSON.parse. Reject non-integer number syntax.
    const syntax = text.replace(/"(?:\\.|[^"\\])*"/g, '""');
    check(syntax.split(':').length - 1 === Object.keys(obj).length && !/[.eE]/.test(syntax));
    return obj;
  } finally {
    closeSync(fd);
  }
}

function isMain() {
  if (import.meta.main !== undefined) return import.meta.main;
  // On older Node releases stdin and eval can put a non-path in argv[1].
  const entry = process.argv[1];
  if (!entry || entry === '-') return false;
  try {
    // Resolve both sides. --preserve-symlinks-main leaves a symlink in import.meta.url.
    return realpathSync(fileURLToPath(import.meta.url)) === realpathSync(entry);
  } catch {
    return false;
  }
}

if (isMain()) {
  if (process.argv.length !== 4) {
    console.error('Usage: node verify.mjs context.json proof.json');
    process.exitCode = 2;
  } else {
    let ok = false;
    try { ok = verify(readObject(process.argv[2]), readObject(process.argv[3])); }
    catch { /* Missing, oversized or malformed files are invalid. */ }
    console.log(ok ? 'Valid proof.' : 'Invalid proof or input file.');
    process.exitCode = ok ? 0 : 1;
  }
}
