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
 *   3. Converts each sample from Float32 [-1.0, 1.0] to Int16 [-32768, 32767].
 *   4. Posts the Int16 ArrayBuffer back to the main thread so it can be sent
 *      over the WebSocket to FastAPI, which forwards it to Gemini Live as
 *      audio/pcm;rate=16000.
 */
class AudioCaptureProcessor extends AudioWorkletProcessor {
    constructor() {
        super();
        this._buffer = [];
        this._CHUNK_SAMPLES = 320; // 20 ms @ 16 kHz (640 bytes)
        this._phase = 0.0;
        this._floatSumSq = 0.0;
        this._floatPeak = 0.0;
        this._floatCount = 0;
    }

    process(inputs, outputs, parameters) {
        const channel = inputs[0]?.[0]; // mono mic channel (Float32)
        if (!channel || channel.length === 0) return true;

        if (outputs[0]?.[0]) {
            outputs[0][0].fill(0);
        }

        // Measure original input Float32 level
        for (let i = 0; i < channel.length; i++) {
            const abs = Math.abs(channel[i]);
            if (abs > this._floatPeak) this._floatPeak = abs;
            this._floatSumSq += channel[i] * channel[i];
            this._floatCount++;
        }

        if (sampleRate === 16000) {
            // Direct conversion when AudioContext is already 16,000 Hz
            for (let i = 0; i < channel.length; i++) {
                const sample = channel[i];
                const clamped = Math.max(-1.0, Math.min(1.0, sample));
                const int16 = clamped < 0 ? Math.round(clamped * 32768) : Math.round(clamped * 32767);
                this._buffer.push(int16);
            }
        } else {
            // High-fidelity phase-continuous downsampling to 16,000 Hz
            const ratio = sampleRate / 16000.0;
            let srcIdx = this._phase;

            while (srcIdx < channel.length) {
                const lo = Math.floor(srcIdx);
                const hi = Math.min(lo + 1, channel.length - 1);
                const frac = srcIdx - lo;
                const sample = channel[lo] + frac * (channel[hi] - channel[lo]);

                const clamped = Math.max(-1.0, Math.min(1.0, sample));
                const int16 = clamped < 0 ? Math.round(clamped * 32768) : Math.round(clamped * 32767);
                this._buffer.push(int16);

                srcIdx += ratio;
            }

            // Carry over remaining fractional phase to next 128-sample block
            this._phase = srcIdx - channel.length;
        }

        // Flush all complete 20ms chunks (320 samples = 640 bytes)
        while (this._buffer.length >= this._CHUNK_SAMPLES) {
            const chunk = new Int16Array(this._buffer.splice(0, this._CHUNK_SAMPLES));
            const floatRms = this._floatCount > 0 ? Math.sqrt(this._floatSumSq / this._floatCount) : 0;
            const floatPeak = this._floatPeak;

            this._floatSumSq = 0.0;
            this._floatPeak = 0.0;
            this._floatCount = 0;

            this.port.postMessage({
                pcm: chunk.buffer,
                floatRms: floatRms,
                floatPeak: floatPeak
            }, [chunk.buffer]);
        }

        return true; // keep processor active
    }
}

registerProcessor('audio-capture-processor', AudioCaptureProcessor);
