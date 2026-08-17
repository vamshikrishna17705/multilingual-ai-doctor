/**
 * audio-processor.js — AudioWorklet processor for the Clinic Voice Assistant
 *
 * Loaded inside the browser's AudioWorklet context via:
 *   await audioContext.audioWorklet.addModule('/static/audio-processor.js')
 *
 * What it does:
 *   1. Receives Float32 PCM frames from the microphone at the browser's native
 *      sample rate (typically 44 100 Hz or 48 000 Hz).
 *   2. Downsamples to 16 000 Hz using linear interpolation.
 *   3. Converts each sample from Float32 [-1, 1] to Int16 [-32768, 32767].
 *   4. Posts the Int16 ArrayBuffer back to the main thread so it can be sent
 *      over the WebSocket to FastAPI, which forwards it to Gemini Live as
 *      audio/pcm;rate=16000.
 */
class AudioCaptureProcessor extends AudioWorkletProcessor {
    constructor() {
        super();
        // Buffer to accumulate samples so we send reasonably-sized chunks
        // (~20 ms at 16 kHz = 320 samples).
        this._buffer = [];
        this._CHUNK_SAMPLES = 320; // 20 ms @ 16 kHz
    }

    process(inputs) {
        const channel = inputs[0]?.[0]; // mono mic channel (Float32)
        if (!channel || channel.length === 0) return true;

        // Downsample from sampleRate → 16 000 Hz
        const ratio = sampleRate / 16000;
        const outLen = Math.floor(channel.length / ratio);

        for (let i = 0; i < outLen; i++) {
            // Linear interpolation between two source samples
            const srcIdx = i * ratio;
            const lo = Math.floor(srcIdx);
            const hi = Math.min(lo + 1, channel.length - 1);
            const frac = srcIdx - lo;
            const sample = channel[lo] + frac * (channel[hi] - channel[lo]);

            // Clamp and convert Float32 → Int16
            const int16 = Math.max(-32768, Math.min(32767, Math.round(sample * 32767)));
            this._buffer.push(int16);

            // Flush once we have a full chunk
            if (this._buffer.length >= this._CHUNK_SAMPLES) {
                const chunk = new Int16Array(this._buffer.splice(0, this._CHUNK_SAMPLES));
                // Transfer ownership of the underlying ArrayBuffer (zero-copy)
                this.port.postMessage(chunk.buffer, [chunk.buffer]);
            }
        }

        return true; // keep the processor alive
    }
}

registerProcessor('audio-capture-processor', AudioCaptureProcessor);
