import { describe, expect, it } from "vitest";
import { AUDIO_RATE, AUDIO_TAG, encodeAudioChunk, resampleTo16k } from "./audio";

function tone(rate: number, hz: number, seconds = 0.25): Float32Array {
  const out = new Float32Array(Math.round(rate * seconds));
  for (let i = 0; i < out.length; i++) out[i] = 0.5 * Math.sin((2 * Math.PI * hz * i) / rate);
  return out;
}

/** Zero crossings per second ≈ 2 × frequency. */
function pitch(samples: Float32Array, rate: number): number {
  let crossings = 0;
  for (let i = 1; i < samples.length; i++) if ((samples[i - 1] ?? 0) < 0 !== (samples[i] ?? 0) < 0) crossings++;
  return crossings / (2 * (samples.length / rate));
}

describe("resampleTo16k", () => {
  it.each([48000, 44100, 16000, 8000])("keeps the length and pitch from %i Hz", (rate) => {
    const out = resampleTo16k(tone(rate, 440), rate);
    expect(out.length).toBeCloseTo(AUDIO_RATE / 4, -1);
    expect(pitch(out, AUDIO_RATE)).toBeCloseTo(440, -1);
  });
});

describe("encodeAudioChunk", () => {
  it("tags the chunk and writes clipped little-endian int16 at 16 kHz", () => {
    const buffer = encodeAudioChunk(new Float32Array([0, 0.5, -1, 2]), AUDIO_RATE);
    const bytes = new Uint8Array(buffer);
    expect(Array.from(bytes.slice(0, 4))).toEqual(Array.from(AUDIO_TAG));
    expect(new TextDecoder().decode(bytes.slice(0, 4))).toBe("VGA1");
    const view = new DataView(buffer, 4);
    expect([0, 1, 2, 3].map((i) => view.getInt16(i * 2, true))).toEqual([0, 16384, -32768, 32767]);
  });

  it("downsamples 48 kHz to a third of the samples", () => {
    const buffer = encodeAudioChunk(tone(48000, 300), 48000);
    expect((buffer.byteLength - 4) / 2).toBe(4000);
  });
});
