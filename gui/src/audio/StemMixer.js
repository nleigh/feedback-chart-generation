/**
 * StemMixer class
 * WebAudio API multi-track controller for decoding and synchronously playing
 * backing, guitar, and vocals audio stems with instant gain, solo, and mute controls.
 */
export default class StemMixer {
  /**
   * @param {AudioContext} [customAudioContext=null] - Optional existing AudioContext
   */
  constructor(customAudioContext = null) {
    const win = typeof window !== 'undefined' ? window : {};
    const AudioCtx =
      win.AudioContext ||
      win.webkitAudioContext ||
      class DummyAudioContext {
        constructor() {
          this.currentTime = 0;
          this.state = 'suspended';
          this.destination = {};
        }
        createGain() {
          const gainParam = {
            value: 1,
            setTargetAtTime(val) {
              gainParam.value = val;
            },
          };
          return {
            gain: gainParam,
            connect: () => {},
          };
        }
        createBufferSource() {
          return {
            buffer: null,
            connect: () => {},
            start: () => {},
            stop: () => {},
            onended: null,
          };
        }
        decodeAudioData(data, cb) {
          const buf = { duration: 100, numberOfChannels: 2, sampleRate: 44100 };
          if (cb) cb(buf);
          return Promise.resolve(buf);
        }
        resume() {
          this.state = 'running';
          return Promise.resolve();
        }
        close() {
          this.state = 'closed';
          return Promise.resolve();
        }
      };

    this.audioContext = customAudioContext || new AudioCtx();
    this.masterGainNode = this.audioContext.createGain();
    this.masterGainNode.connect(this.audioContext.destination);

    this.stems = new Map(); // stemName -> { buffer, gainNode, volume, isMuted, isSoloed }
    this.sourceNodes = new Map(); // stemName -> AudioBufferSourceNode
    this.isPlaying = false;
    this.startTime = 0;
    this.pauseOffset = 0;
    this.masterVolume = 1.0;
  }

  /**
   * Load and decode audio stem files concurrently
   * @param {Record<string, string>} stemMap - Map of stem names to file URLs / data URIs
   * @returns {Promise<boolean>} Success flag
   */
  async loadStems(stemMap) {
    const names = Object.keys(stemMap);
    const fetchPromises = names.map(async (name) => {
      const url = stemMap[name];
      const res = await fetch(url);
      if (!res.ok) {
        throw new Error(
          `Failed to load stem '${name}' from ${url}: HTTP status ${res.status}`
        );
      }
      const arrayBuffer = await res.arrayBuffer();
      const audioBuffer = await this.audioContext.decodeAudioData(arrayBuffer);

      const gainNode = this.audioContext.createGain();
      gainNode.connect(this.masterGainNode);

      this.stems.set(name, {
        buffer: audioBuffer,
        gainNode,
        volume: 1.0,
        isMuted: false,
        isSoloed: false,
      });
    });

    await Promise.all(fetchPromises);
    this._updateGains();
    return true;
  }

  /**
   * Register a pre-decoded AudioBuffer manually (useful for testing or memory buffers)
   * @param {string} name - Stem name (e.g. 'guitar', 'backing', 'vocals')
   * @param {AudioBuffer} buffer - Decoded AudioBuffer
   */
  addStemBuffer(name, buffer) {
    const gainNode = this.audioContext.createGain();
    gainNode.connect(this.masterGainNode);

    this.stems.set(name, {
      buffer,
      gainNode,
      volume: 1.0,
      isMuted: false,
      isSoloed: false,
    });
    this._updateGains();
  }

  /**
   * Synchronously play all loaded stems
   * @param {number} [offset] - Start position in seconds
   */
  async play(offset = null) {
    if (this.audioContext.state === 'suspended') {
      await this.audioContext.resume();
    }

    if (offset !== null) {
      this.pauseOffset = Math.max(0, offset);
    }

    // Stop existing source nodes if currently playing
    this._stopSourceNodes();

    const playTime = this.audioContext.currentTime;
    const startOffset = this.pauseOffset;

    for (const [name, stem] of this.stems.entries()) {
      if (!stem.buffer) continue;

      const source = this.audioContext.createBufferSource();
      source.buffer = stem.buffer;
      source.connect(stem.gainNode);
      source.start(playTime, startOffset);

      this.sourceNodes.set(name, source);
    }

    this.startTime = playTime - startOffset;
    this.isPlaying = true;
  }

  /**
   * Pause stem playback and record current position offset
   */
  pause() {
    if (!this.isPlaying) return;
    this.pauseOffset = this.getCurrentTime();
    this._stopSourceNodes();
    this.isPlaying = false;
  }

  /**
   * Stop stem playback and reset position offset to zero
   */
  stop() {
    this._stopSourceNodes();
    this.pauseOffset = 0;
    this.isPlaying = false;
  }

  /**
   * Seek playback to a specific timestamp
   * @param {number} timeInSeconds
   * @returns {Promise<void>}
   */
  async seek(timeInSeconds) {
    const newOffset = Math.max(0, timeInSeconds);
    this.pauseOffset = newOffset;

    if (this.isPlaying) {
      await this.play(newOffset);
    }
  }

  /**
   * Set output volume gain for a specific stem
   * @param {string} stemName
   * @param {number} volume - Volume multiplier (0.0 to 1.0)
   */
  setVolume(stemName, volume) {
    const stem = this.stems.get(stemName);
    if (stem) {
      stem.volume = Math.max(0, Math.min(1, volume));
      this._updateGains();
    }
  }

  /**
   * Set master volume output gain
   * @param {number} volume - Volume multiplier (0.0 to 1.0)
   */
  setMasterVolume(volume) {
    this.masterVolume = Math.max(0, Math.min(1, volume));
    if (this.masterGainNode && this.masterGainNode.gain) {
      this.masterGainNode.gain.value = this.masterVolume;
    }
  }

  /**
   * Mute or unmute a specific stem
   * @param {string} stemName
   * @param {boolean} isMuted
   */
  setMute(stemName, isMuted) {
    const stem = this.stems.get(stemName);
    if (stem) {
      stem.isMuted = Boolean(isMuted);
      this._updateGains();
    }
  }

  /**
   * Solo or unsolo a specific stem
   * @param {string} stemName
   * @param {boolean} isSoloed
   */
  setSolo(stemName, isSoloed) {
    const stem = this.stems.get(stemName);
    if (stem) {
      stem.isSoloed = Boolean(isSoloed);
      this._updateGains();
    }
  }

  /**
   * Get accurate current playback time in seconds
   * @returns {number} Timestamp in seconds
   */
  getCurrentTime() {
    if (!this.isPlaying) {
      return this.pauseOffset;
    }
    return Math.max(0, this.audioContext.currentTime - this.startTime);
  }

  /**
   * Get total track duration in seconds across loaded stem buffers
   * @returns {number} Max duration in seconds
   */
  getDuration() {
    let maxDuration = 0;
    for (const stem of this.stems.values()) {
      if (stem.buffer && stem.buffer.duration) {
        maxDuration = Math.max(maxDuration, stem.buffer.duration);
      }
    }
    return maxDuration;
  }

  /**
   * Helper to recalculate gain values with smooth exponential/linear ramping to prevent clicks/pops
   * @private
   */
  _updateGains() {
    let anySoloed = false;
    for (const stem of this.stems.values()) {
      if (stem.isSoloed) {
        anySoloed = true;
        break;
      }
    }

    const curTime = this.audioContext.currentTime || 0;

    for (const stem of this.stems.values()) {
      let targetGain = stem.volume;

      if (stem.isMuted) {
        targetGain = 0;
      } else if (anySoloed && !stem.isSoloed) {
        targetGain = 0;
      }

      if (stem.gainNode && stem.gainNode.gain) {
        if (typeof stem.gainNode.gain.setTargetAtTime === 'function') {
          // Smooth 15ms exponential transition to prevent digital audio popping
          stem.gainNode.gain.setTargetAtTime(targetGain, curTime, 0.015);
        } else {
          stem.gainNode.gain.value = targetGain;
        }
      }
    }
  }

  /**
   * Helper to stop and clear active source nodes
   * @private
   */
  _stopSourceNodes() {
    for (const source of this.sourceNodes.values()) {
      try {
        source.stop();
      } catch {
        // Ignore if already stopped
      }
    }
    this.sourceNodes.clear();
  }

  /**
   * Dispose and cleanup audio resources
   */
  async dispose() {
    this.stop();
    this.stems.clear();
    if (this.audioContext && typeof this.audioContext.close === 'function') {
      await this.audioContext.close();
    }
  }
}
