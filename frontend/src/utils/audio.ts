/**
 * Microphone audio for /ws/ingest (W4 P4): mono float samples at the AudioContext rate →
 * a binary message of AUDIO_TAG + little-endian int16 PCM at 16 kHz.
 */
export const AUDIO_TAG = new Uint8Array([0x56, 0x47, 0x41, 0x31]); // "VGA1"
export const AUDIO_RATE = 16000;

/** Box-filter then linearly resample to 16 kHz. */
export function resampleTo16k(samples: Float32Array, fromRate: number): Float32Array {
  if (fromRate === AUDIO_RATE || samples.length === 0) return samples;
  const ratio = fromRate / AUDIO_RATE;
  let source = samples;
  const width = Math.floor(ratio);
  if (width >= 2) {
    source = new Float32Array(samples.length);
    for (let i = 0; i < samples.length; i++) {
      let sum = 0;
      let n = 0;
      for (let k = i - Math.floor(width / 2); k < i - Math.floor(width / 2) + width; k++) {
        if (k >= 0 && k < samples.length) {
          sum += samples[k] ?? 0;
          n++;
        }
      }
      source[i] = sum / n;
    }
  }
  const length = Math.max(1, Math.round(samples.length / ratio));
  const out = new Float32Array(length);
  for (let i = 0; i < length; i++) {
    const pos = i * ratio;
    const lo = Math.min(Math.floor(pos), source.length - 1);
    const hi = Math.min(lo + 1, source.length - 1);
    const a = source[lo] ?? 0;
    out[i] = a + ((source[hi] ?? a) - a) * (pos - lo);
  }
  return out;
}

/** One ingest message: the tag, then int16 samples (clipped) at 16 kHz. */
export function encodeAudioChunk(samples: Float32Array, fromRate: number): ArrayBuffer {
  const pcm = resampleTo16k(samples, fromRate);
  const buffer = new ArrayBuffer(AUDIO_TAG.length + pcm.length * 2);
  new Uint8Array(buffer).set(AUDIO_TAG, 0);
  const view = new DataView(buffer, AUDIO_TAG.length);
  for (let i = 0; i < pcm.length; i++) {
    const s = Math.max(-1, Math.min(1, pcm[i] ?? 0));
    view.setInt16(i * 2, Math.round(s < 0 ? s * 32768 : s * 32767), true);
  }
  return buffer;
}

/** AudioWorklet that hands the main thread ~250 ms of mono samples at a time. */
export const TAP_WORKLET = `
class VgTap extends AudioWorkletProcessor {
  constructor() { super(); this.parts = []; this.count = 0; }
  process(inputs) {
    const channel = inputs[0] && inputs[0][0];
    if (channel) {
      this.parts.push(channel.slice(0));
      this.count += channel.length;
      if (this.count >= sampleRate / 4) {
        const out = new Float32Array(this.count);
        let offset = 0;
        for (const part of this.parts) { out.set(part, offset); offset += part.length; }
        this.port.postMessage(out, [out.buffer]);
        this.parts = []; this.count = 0;
      }
    }
    return true;
  }
}
registerProcessor("vg-tap", VgTap);
`;
