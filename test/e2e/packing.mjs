/**
 * G-buffer `lognu` stretch + 8-bit grayscale PNG encode/decode (Node).
 *
 * Shader stores lognu in .r and exit in .g (exterior exit≥0.5; interior exit=0).
 * Stretch observed exterior [lognuMin, lognuMax] → [1, 255]; interior stays 0.
 */
import zlib from 'zlib';

/** Default dump size for fixture verification. */
export const EXPORT_W = 160;
export const EXPORT_H = 120;

/** Stretch one exterior lognu into 1..255 gray (interior stays 0). */
export function stretchGray(lognu, lognuMin, lognuMax) {
  if (lognu == null || !(lognu === lognu)) return 0;
  const span = lognuMax - lognuMin;
  if (!(span > 1e-12)) return 128;
  const g = Math.max(0, Math.min(1, (lognu - lognuMin) / span));
  return 1 + ((g * 254 + 0.5) | 0);
}

/**
 * @param {Float32Array|ArrayLike<number>} rgba  packed (lognu,exit,…) per pixel; exit in channel 1
 * @returns {{ gray: Uint8Array, lognuMin: number, lognuMax: number, exterior: number }}
 */
export function gbufferLognuToGray8(rgba, width, height) {
  const n = width * height;
  const out = new Uint8Array(n);
  let lognuMin = Infinity;
  let lognuMax = -Infinity;
  let exterior = 0;

  for (let i = 0; i < n; i++) {
    const o = i * 4;
    if (!(rgba[o + 1] > 0.5)) continue;
    const lognu = rgba[o];
    if (!(lognu === lognu)) continue; // NaN
    exterior++;
    if (lognu < lognuMin) lognuMin = lognu;
    if (lognu > lognuMax) lognuMax = lognu;
  }

  if (exterior === 0) {
    return { gray: out, lognuMin: 0, lognuMax: 0, exterior: 0 };
  }

  const span = lognuMax - lognuMin;
  for (let i = 0; i < n; i++) {
    const o = i * 4;
    if (!(rgba[o + 1] > 0.5)) {
      out[i] = 0;
      continue;
    }
    const lognu = rgba[o];
    if (!(lognu === lognu)) {
      out[i] = 0;
      continue;
    }
    out[i] = stretchGray(lognu, lognuMin, lognuMax);
  }

  return { gray: out, lognuMin, lognuMax, exterior };
}

/** Histogram / uniqueness stats for sanity-checking dumps. */
export function grayStats(gray) {
  let nonzero = 0;
  let sum = 0;
  let min = 255;
  let max = 0;
  const uniq = new Set();
  for (let i = 0; i < gray.length; i++) {
    const v = gray[i];
    if (v) nonzero++;
    sum += v;
    if (v < min) min = v;
    if (v > max) max = v;
    uniq.add(v);
  }
  const n = gray.length || 1;
  return {
    pixels: gray.length,
    nonzero,
    zeroFrac: 1 - nonzero / n,
    mean: sum / n,
    min: nonzero || max ? min : 0,
    max,
    unique: uniq.size,
  };
}

export function sampleGray(gray, width, x, y) {
  return gray[y * width + x];
}

function crc32(buf) {
  let c = ~0;
  for (let i = 0; i < buf.length; i++) {
    c ^= buf[i];
    for (let k = 0; k < 8; k++) {
      c = (c >>> 1) ^ (0xedb88320 & -(c & 1));
    }
  }
  return ~c >>> 0;
}

function u32(n) {
  const b = Buffer.alloc(4);
  b.writeUInt32BE(n >>> 0, 0);
  return b;
}

function chunk(type, data) {
  const typeBuf = Buffer.from(type, 'ascii');
  const len = u32(data.length);
  const crc = u32(crc32(Buffer.concat([typeBuf, data])));
  return Buffer.concat([len, typeBuf, data, crc]);
}

/** Node-side grayscale 8-bit PNG (no browser canvas). */
export function gray8ToPngBuffer(gray, width, height) {
  const ihdr = Buffer.alloc(13);
  ihdr.writeUInt32BE(width, 0);
  ihdr.writeUInt32BE(height, 4);
  ihdr[8] = 8; // bit depth
  ihdr[9] = 0; // grayscale
  ihdr[10] = 0;
  ihdr[11] = 0;
  ihdr[12] = 0;

  const stride = width + 1;
  const raw = Buffer.alloc(stride * height);
  for (let y = 0; y < height; y++) {
    const row = y * stride;
    raw[row] = 0; // filter none
    for (let x = 0; x < width; x++) {
      raw[row + 1 + x] = gray[y * width + x];
    }
  }

  const signature = Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]);
  return Buffer.concat([
    signature,
    chunk('IHDR', ihdr),
    chunk('IDAT', zlib.deflateSync(raw)),
    chunk('IEND', Buffer.alloc(0)),
  ]);
}

function paeth(a, b, c) {
  const p = a + b - c;
  const pa = Math.abs(p - a);
  const pb = Math.abs(p - b);
  const pc = Math.abs(p - c);
  if (pa <= pb && pa <= pc) return a;
  if (pb <= pc) return b;
  return c;
}

/** Decode 8-bit gray / RGB / RGBA PNG → { width, height, gray }. */
export function decodePngGray(buf) {
  if (buf[0] !== 0x89 || buf.toString('ascii', 1, 4) !== 'PNG') {
    throw new Error('not a PNG');
  }

  let off = 8;
  let width;
  let height;
  let bitDepth;
  let colorType;
  const idat = [];

  while (off < buf.length) {
    const len = buf.readUInt32BE(off);
    off += 4;
    const type = buf.toString('ascii', off, off + 4);
    off += 4;
    const data = buf.subarray(off, off + len);
    off += len + 4; // payload + CRC
    if (type === 'IHDR') {
      width = data.readUInt32BE(0);
      height = data.readUInt32BE(4);
      bitDepth = data[8];
      colorType = data[9];
    } else if (type === 'IDAT') {
      idat.push(data);
    } else if (type === 'IEND') {
      break;
    }
  }

  if (bitDepth !== 8) throw new Error(`unsupported bitDepth ${bitDepth}`);
  const bpp =
    colorType === 0 ? 1 :
    colorType === 2 ? 3 :
    colorType === 4 ? 2 :
    colorType === 6 ? 4 :
    null;
  if (!bpp) throw new Error(`unsupported colorType ${colorType}`);

  const stride = width * bpp;
  const raw = zlib.inflateSync(Buffer.concat(idat));
  const rgba = Buffer.alloc(height * stride);
  let i = 0;
  let prev = Buffer.alloc(stride);

  for (let y = 0; y < height; y++) {
    const filter = raw[i++];
    const row = raw.subarray(i, i + stride);
    i += stride;
    const cur = Buffer.alloc(stride);
    for (let x = 0; x < stride; x++) {
      const left = x >= bpp ? cur[x - bpp] : 0;
      const up = prev[x];
      const upLeft = x >= bpp ? prev[x - bpp] : 0;
      const v = row[x];
      if (filter === 0) cur[x] = v;
      else if (filter === 1) cur[x] = (v + left) & 255;
      else if (filter === 2) cur[x] = (v + up) & 255;
      else if (filter === 3) cur[x] = (v + ((left + up) >> 1)) & 255;
      else if (filter === 4) cur[x] = (v + paeth(left, up, upLeft)) & 255;
      else throw new Error(`unsupported PNG filter ${filter}`);
    }
    cur.copy(rgba, y * stride);
    prev = cur;
  }

  const gray = Buffer.alloc(width * height);
  for (let p = 0; p < gray.length; p++) gray[p] = rgba[p * bpp];
  return { width, height, gray };
}
