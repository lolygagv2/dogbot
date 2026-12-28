"""
BarkDetector - Unified bark detection system for WIM-Z

Combines three stages:
- Stage 1: BarkGate (signal processing - no ML)
- Stage 2: Emotion classification (optional TFLite)
- Stage 3: BarkAnalytics (per-dog tracking)

This is the main interface used by all modes/missions.
"""

import time
import logging
import threading
import queue
import numpy as np
from dataclasses import dataclass
from typing import Optional, Dict, Any, List

from .bark_gate import BarkGate, BarkGateConfig
from .bark_analytics import BarkAnalytics

logger = logging.getLogger(__name__)


@dataclass
class BarkEvent:
    """Represents a detected bark event"""
    timestamp: float
    dog_id: Optional[str]
    dog_name: Optional[str]
    distance: str          # 'close', 'mid', 'far'
    peak_energy: float
    duration_ms: int
    emotion: Optional[str] = None
    emotion_confidence: float = 0.0
    check: Optional[Dict[str, Any]] = None   # core/audio/bark_check.py record (None = not checked)


class BarkDetector:
    """
    Unified bark detection system.

    Combines signal processing (Stage 1), optional emotion classification
    (Stage 2), and per-dog analytics (Stage 3) into a single interface.

    Usage:
        detector = BarkDetector()
        detector.start()

        # In audio processing loop:
        event = detector.process_audio(audio_chunk, energy, dog_id="elsa")
        if event:
            print(f"Bark: {event.distance}, emotion={event.emotion}")

        # Get reports:
        summary = detector.get_dog_summary("elsa")
    """

    def __init__(self, config: Optional[BarkGateConfig] = None,
                 enable_emotion: bool = True,
                 spectral_threshold: float = 0.15):
        """
        Initialize bark detector.

        Args:
            config: Optional BarkGate configuration
            enable_emotion: Whether to run emotion classification (Stage 2)
            spectral_threshold: Minimum spectral bark score to accept (0.0-1.0)
        """
        # Stage 1: Signal processing
        self.gate = BarkGate(config)
        self.spectral_threshold = spectral_threshold

        # Stage 2: Emotion classification (lazy loaded)
        self.enable_emotion = enable_emotion
        self._classifier = None
        self._classifier_loaded = False

        # Background emotion classification thread
        self._emotion_queue: queue.Queue = queue.Queue(maxsize=2)
        self._emotion_thread: Optional[threading.Thread] = None
        self._emotion_stop = threading.Event()
        # Auto-disable timeout: raised from 500ms to 2000ms because with
        # SG lightweight pipeline freeing CPU, inference should be ~200-500ms
        self._emotion_timeout_ms = 2000

        # Stage 3: Analytics
        self.analytics = BarkAnalytics()

        # Audio buffer for emotion classification
        self._audio_buffer: List[np.ndarray] = []
        self._raw_buffer: List[Optional[np.ndarray]] = []
        self._chunk_times: List[float] = []
        self._buffer_duration_ms = 3000  # Keep 3 seconds of audio
        self._sample_rate = 22050  # Expected sample rate for classifier

        # State
        self.is_running = False

        logger.info(f"BarkDetector initialized (emotion={enable_emotion}, spectral_threshold={spectral_threshold})")

    def start(self):
        """Start the detector (non-blocking)"""
        self.is_running = True

        # Load classifier in background thread to avoid blocking mode changes
        # TensorFlow initialization takes 10-20 seconds
        if self.enable_emotion and not self._classifier_loaded:
            logger.info("Starting emotion classifier load in background...")
            loader_thread = threading.Thread(
                target=self._load_classifier_and_start_worker,
                daemon=True,
                name="ClassifierLoader"
            )
            loader_thread.start()
        elif self.enable_emotion and self._classifier:
            # Classifier already loaded, just start the worker
            self._start_emotion_worker()

        logger.info(f"BarkDetector started (emotion={self.enable_emotion}, classifier={'loading' if not self._classifier_loaded else ('loaded' if self._classifier else 'FAILED')})")

    def _load_classifier_and_start_worker(self):
        """Background thread to load classifier then start emotion worker"""
        self._load_classifier()
        if self._classifier and self.is_running:
            self._start_emotion_worker()

    def _start_emotion_worker(self):
        """Start the emotion classification worker thread"""
        if self._emotion_thread and self._emotion_thread.is_alive():
            return  # Already running
        self._emotion_stop.clear()
        self._emotion_thread = threading.Thread(
            target=self._emotion_worker,
            daemon=True,
            name="EmotionClassifier"
        )
        self._emotion_thread.start()
        logger.info("Emotion classifier background thread started")

    def stop(self):
        """Stop the detector"""
        self.is_running = False
        # Stop emotion thread
        self._emotion_stop.set()
        if self._emotion_thread and self._emotion_thread.is_alive():
            self._emotion_thread.join(timeout=3.0)
        logger.info("BarkDetector stopped")

    def _load_classifier(self):
        """Lazy load the emotion classifier"""
        if self._classifier_loaded:
            return

        try:
            from ai.bark_classifier import BarkClassifier
            self._classifier = BarkClassifier(
                model_path='/home/morgan/dogbot/ai/models/dog_bark_classifier.tflite',
                emotion_mapping_path='/home/morgan/dogbot/ai/models/emotion_mapping.json',
                sample_rate=22050,
                duration=3.0,
                n_mels=128
            )
            logger.info("Emotion classifier loaded")
        except Exception as e:
            logger.warning(f"Failed to load emotion classifier: {e}")
            self._classifier = None

        self._classifier_loaded = True

    def process_audio(self, audio_data: Optional[np.ndarray], energy: float,
                     dog_id: str = None, dog_name: str = None,
                     timestamp_ms: int = None, raw_audio: Optional[np.ndarray] = None,
                     raw_rate: Optional[int] = None,
                     context: Optional[Dict[str, Any]] = None) -> Optional[BarkEvent]:
        """
        Process audio and detect barks.

        Args:
            audio_data: Raw audio samples (for emotion classification)
            energy: Pre-computed audio energy (0.0-1.0+, typically RMS)
            dog_id: Dog identifier (for per-dog tracking)
            dog_name: Human-readable dog name
            timestamp_ms: Current timestamp in ms (auto-generated if not provided)

        Returns:
            BarkEvent if a bark was detected, None otherwise
        """
        if not self.is_running:
            return None

        if timestamp_ms is None:
            timestamp_ms = int(time.time() * 1000)

        # Buffer audio for emotion classification
        if audio_data is not None:
            self._audio_buffer.append(audio_data)
            # The same chunk before the gain (may be None) and when it arrived:
            # for the bark check's saved clip and its own_noise stamp only.
            self._raw_buffer.append(raw_audio)
            self._chunk_times.append(time.time())
            # Keep only recent audio
            while len(self._audio_buffer) > 10:
                self._audio_buffer.pop(0)
                self._raw_buffer.pop(0)
                self._chunk_times.pop(0)

        # Stage 1: Is this a bark?
        gate_result = self.gate.process_audio_chunk(energy, timestamp_ms)

        if not gate_result['is_bark']:
            return None

        # Stage 1b: Spectral filter — reject non-bark sounds
        # Dog barks have dominant energy in 400-1800Hz band.
        # Speech/clapping/ambient noise has more energy outside that band.
        # Use buffered audio (includes the bark itself, not just current chunk).
        if self._audio_buffer:
            buffered = np.concatenate(self._audio_buffer[-3:])  # Last ~1s of audio
            bark_score = self._spectral_bark_score(buffered)
            if bark_score < self.spectral_threshold:
                logger.info(f"Spectral reject: bark_score={bark_score:.2f} (need >={self.spectral_threshold:.2f})")
                return None
            logger.debug(f"Spectral pass: bark_score={bark_score:.2f}")

        # Bark detected! Build event
        event = BarkEvent(
            timestamp=time.time(),
            dog_id=dog_id,
            dog_name=dog_name,
            distance=gate_result['distance'],
            peak_energy=gate_result['peak'],
            duration_ms=gate_result['duration_ms']
        )

        # Stage 1c: real bark score (core/audio/bark_check.py, setting
        # `bark_check`). The same YAMNet test the Coach speak trick uses, on
        # the last 3 s heard. practice: scored, noted and saved only.
        # live: a sound that is not a bark stops here (kept as a loud noise).
        # Fails OPEN: no score = the sound goes on as before.
        if self._audio_buffer:
            try:
                from core.audio import bark_check
                n = min(3, len(self._audio_buffer))
                secs = sum(len(c) for c in self._audio_buffer[-n:]) / float(self._sample_rate)
                checked = bark_check.check(
                    [c.copy() for c in self._audio_buffer[-n:]], self._sample_rate,
                    extra={'distance': event.distance, 'peak_energy': round(float(event.peak_energy or 0.0), 4),
                           'duration_ms': event.duration_ms, 'dog_name': dog_name, **(context or {})},
                    raw_chunks=self._raw_buffer[-n:], raw_rate=raw_rate,
                    started=self._chunk_times[-n] - secs / n if self._chunk_times else None)
                event.check = checked
                if checked is not None and checked['drop']:
                    try:
                        from core.bus import publish_audio_event
                        publish_audio_event('loud_noise', {
                            'loudness_db': 20 * np.log10(max(event.peak_energy or 0.0, 1e-10)),
                            'duration_ms': event.duration_ms,
                            'notbark_confidence': 1.0 - checked['max_bark'],
                            'distance': event.distance,
                        })
                    except Exception as e:
                        logger.debug(f"loud_noise publish failed: {e}")
                    return None
            except Exception as e:
                logger.error(f"Bark check failed (emitting bark): {e}")

        # Stage 2: notbark veto + emotion — SYNCHRONOUS.
        # We classify BEFORE emitting the bark so a 'notbark' verdict rejects the
        # false positive outright (SG never reacts to speech/TV/music/robot audio).
        # This is the mechanism the retrained model relies on: strengthen the
        # 'notbark' class and non-barks get vetoed here in real time.
        # Fails OPEN: if the classifier isn't loaded yet or errors, we emit the
        # bark rather than risk dropping a real one. Warm inference is ~20-50ms.
        if self.enable_emotion and self._classifier_loaded and self._audio_buffer:
            try:
                snapshot = [chunk.copy() for chunk in self._audio_buffer]
                result = self._classify_emotion_from_chunks(snapshot)
                if result is not None:
                    if result['emotion'] == 'notbark':
                        logger.info(f"notbark veto (sync): rejecting false positive "
                                    f"(notbark={result['confidence']:.2f})")
                        # A vetoed event still means a LOUD sound passed the
                        # energy gate — publish it so Silent Guardian can note
                        # "heard loud noises" context before panic episodes.
                        try:
                            from core.bus import publish_audio_event
                            peak = event.peak_energy or 0.0
                            publish_audio_event('loud_noise', {
                                'loudness_db': 20 * np.log10(max(peak, 1e-10)),
                                'duration_ms': event.duration_ms,
                                'notbark_confidence': result['confidence'],
                                'distance': event.distance,
                            })
                        except Exception as e:
                            logger.debug(f"loud_noise publish failed: {e}")
                        return None
                    # Real bark — attach emotion immediately (no more conf=0.00)
                    event.emotion = result['emotion']
                    event.emotion_confidence = result['confidence']
            except Exception as e:
                logger.error(f"Synchronous notbark classification failed (emitting bark): {e}")
        elif not self.enable_emotion:
            logger.info("Emotion: skipped (disabled)")
        elif not self._classifier_loaded:
            logger.info("Emotion: skipped (classifier not loaded yet — emitting bark)")

        # Stage 3: Record analytics
        if dog_id:
            self.analytics.record_bark(
                dog_id=dog_id,
                duration_ms=event.duration_ms,
                distance=event.distance,
                peak_energy=event.peak_energy,
                emotion=event.emotion,
                dog_name=dog_name or ""
            )

        logger.info(f"BarkEvent: {event.distance}, peak={event.peak_energy:.3f}, "
                   f"duration={event.duration_ms}ms, emotion={event.emotion}, "
                   f"dog={event.dog_name or event.dog_id or 'unknown'}")

        return event

    def _spectral_bark_score(self, audio_data: np.ndarray) -> float:
        """
        Compute how bark-like a sound is using spectral analysis.

        Dog barks concentrate energy in 400-1800Hz. Returns ratio of energy
        in the bark band vs total energy. Barks typically score 0.4-0.8,
        speech/clapping/ambient score 0.1-0.3.

        Args:
            audio_data: Raw audio samples (expected 22050Hz sample rate)

        Returns:
            Score 0.0-1.0 (higher = more bark-like)
        """
        try:
            # FFT on the audio chunk
            fft = np.fft.rfft(audio_data)
            magnitudes = np.abs(fft)
            freqs = np.fft.rfftfreq(len(audio_data), d=1.0 / self._sample_rate)

            # Bark frequency band: 400-1800Hz (fundamental + first harmonics)
            bark_mask = (freqs >= 400) & (freqs <= 1800)
            total_energy = np.sum(magnitudes ** 2)

            if total_energy < 1e-10:
                return 0.0

            bark_energy = np.sum(magnitudes[bark_mask] ** 2)
            return float(bark_energy / total_energy)

        except Exception as e:
            logger.debug(f"Spectral analysis error: {e}")
            return 1.0  # Pass through on error

    def _classify_emotion(self) -> Optional[Dict[str, Any]]:
        """
        Run emotion classification on buffered audio.

        Returns:
            Dict with 'emotion' and 'confidence', or None
        """
        if not self.enable_emotion:
            return None

        # Lazy load classifier
        self._load_classifier()

        if self._classifier is None:
            return None

        try:
            # Concatenate buffered audio
            if not self._audio_buffer:
                return None

            audio = np.concatenate(self._audio_buffer)

            # Ensure correct length for model (3 seconds at 22050 Hz)
            expected_len = int(3.0 * self._sample_rate)
            if len(audio) > expected_len:
                audio = audio[-expected_len:]  # Take most recent
            elif len(audio) < expected_len:
                # Pad with zeros
                audio = np.pad(audio, (0, expected_len - len(audio)))

            # Run classifier
            result = self._classifier.predict(audio, confidence_threshold=0.3)
            logger.info(f"Classifier raw result: {result}")

            probs = result['all_probabilities']

            # Use notbark as a veto — if ML says it's not a bark, trust it
            notbark_conf = probs.get('notbark', 0.0)
            if notbark_conf > 0.5:
                logger.info(f"ML veto: notbark={notbark_conf:.2f} — rejecting as false positive")
                return {'emotion': 'notbark', 'confidence': notbark_conf, 'all_emotions': probs}

            bark_emotions = {k: v for k, v in probs.items() if k != 'notbark'}

            if not bark_emotions:
                logger.info("Classifier returned only 'notbark' — no bark emotions")
                return {'emotion': 'notbark', 'confidence': notbark_conf, 'all_emotions': probs}

            top_emotion = max(bark_emotions, key=bark_emotions.get)
            logger.info(f"Bark emotions: {bark_emotions}, top={top_emotion}")
            return {
                'emotion': top_emotion,
                'confidence': bark_emotions[top_emotion],
                'all_emotions': bark_emotions
            }

        except Exception as e:
            logger.error(f"Emotion classification error: {e}")
            import traceback
            logger.error(traceback.format_exc())
            return None

    def _emotion_worker(self):
        """Background thread that processes emotion classification jobs.

        Picks up audio snapshots from the queue, runs TF inference, and publishes
        a follow-up 'bark_emotion' event on the bus when classification completes.
        Auto-disables if inference consistently exceeds the timeout threshold.
        """
        logger.info("Emotion worker thread started")
        slow_count = 0  # Track consecutive slow inferences

        while not self._emotion_stop.is_set():
            try:
                # Block for up to 1s waiting for a job
                try:
                    job = self._emotion_queue.get(timeout=1.0)
                except queue.Empty:
                    continue

                audio_chunks = job['audio_chunks']
                bark_event = job['bark_event']
                dog_id = job.get('dog_id')
                dog_name = job.get('dog_name')

                # Reconstruct audio from snapshot
                if not audio_chunks:
                    continue

                t0 = time.time()
                emotion_result = self._classify_emotion_from_chunks(audio_chunks)
                elapsed_ms = (time.time() - t0) * 1000

                if emotion_result:
                    is_false_positive = emotion_result['emotion'] == 'notbark'
                    event_type = 'bark_false_positive' if is_false_positive else 'bark_emotion'

                    logger.info(f"Emotion (bg): {emotion_result['emotion']} "
                               f"({emotion_result['confidence']:.2f}) in {elapsed_ms:.0f}ms"
                               f"{' — FALSE POSITIVE' if is_false_positive else ''}")

                    # Publish follow-up event on the bus
                    try:
                        from core.bus import publish_audio_event
                        publish_audio_event(event_type, {
                            'emotion': emotion_result['emotion'],
                            'confidence': emotion_result['confidence'],
                            'all_emotions': emotion_result.get('all_emotions', {}),
                            'dog_id': dog_id,
                            'dog_name': dog_name,
                            'classification_ms': elapsed_ms,
                            'bark_timestamp': bark_event.timestamp
                        })
                    except Exception as e:
                        logger.warning(f"Failed to publish {event_type} event: {e}")
                else:
                    logger.info(f"Emotion (bg): None in {elapsed_ms:.0f}ms")

                # Auto-disable guard: if consistently too slow, disable
                if elapsed_ms > self._emotion_timeout_ms:
                    slow_count += 1
                    logger.warning(f"Emotion classification slow ({elapsed_ms:.0f}ms > "
                                  f"{self._emotion_timeout_ms}ms) [{slow_count}/3]")
                    if slow_count >= 3:
                        logger.warning("Emotion classification consistently too slow — disabling")
                        self.enable_emotion = False
                        break
                else:
                    slow_count = 0  # Reset on successful fast inference

            except Exception as e:
                logger.error(f"Emotion worker error: {e}")
                import traceback
                logger.error(traceback.format_exc())

        logger.info("Emotion worker thread stopped")

    def _classify_emotion_from_chunks(self, audio_chunks: List[np.ndarray]) -> Optional[Dict[str, Any]]:
        """Run emotion classification on a snapshot of audio chunks.

        Like _classify_emotion but takes explicit audio chunks instead of
        reading from the shared buffer (thread-safe).
        """
        if self._classifier is None:
            return None

        try:
            audio = np.concatenate(audio_chunks)

            # Ensure correct length for model (3 seconds at 22050 Hz)
            expected_len = int(3.0 * self._sample_rate)
            if len(audio) > expected_len:
                audio = audio[-expected_len:]
            elif len(audio) < expected_len:
                audio = np.pad(audio, (0, expected_len - len(audio)))

            result = self._classifier.predict(audio, confidence_threshold=0.3)
            logger.info(f"Classifier raw result: {result}")

            probs = result['all_probabilities']

            # Use notbark as a veto — if ML says it's not a bark, trust it
            notbark_conf = probs.get('notbark', 0.0)
            if notbark_conf > 0.5:
                logger.info(f"ML veto: notbark={notbark_conf:.2f} — rejecting as false positive")
                return {'emotion': 'notbark', 'confidence': notbark_conf, 'all_emotions': probs}

            bark_emotions = {k: v for k, v in probs.items() if k != 'notbark'}

            if not bark_emotions:
                logger.info("Classifier returned only 'notbark'")
                return {'emotion': 'notbark', 'confidence': notbark_conf, 'all_emotions': probs}

            top_emotion = max(bark_emotions, key=bark_emotions.get)
            logger.info(f"Bark emotions: {bark_emotions}, top={top_emotion}")
            return {
                'emotion': top_emotion,
                'confidence': bark_emotions[top_emotion],
                'all_emotions': bark_emotions
            }

        except Exception as e:
            logger.error(f"Emotion classification error: {e}")
            import traceback
            logger.error(traceback.format_exc())
            return None

    def process_energy_only(self, energy: float, dog_id: str = None,
                           dog_name: str = None) -> Optional[BarkEvent]:
        """
        Process energy without audio data (no emotion classification).

        Useful for simple bark detection without the overhead of
        buffering audio for the classifier.

        Args:
            energy: Audio energy level
            dog_id: Dog identifier
            dog_name: Human-readable name

        Returns:
            BarkEvent if bark detected, None otherwise
        """
        return self.process_audio(
            audio_data=None,
            energy=energy,
            dog_id=dog_id,
            dog_name=dog_name
        )

    # Analytics methods (delegate to Stage 3)

    def get_dog_summary(self, dog_id: str) -> Optional[Dict[str, Any]]:
        """Get bark summary for specific dog"""
        return self.analytics.get_dog_summary(dog_id)

    def get_all_summaries(self) -> Dict[str, Dict[str, Any]]:
        """Get bark summaries for all dogs"""
        return self.analytics.get_all_summaries()

    def get_global_summary(self) -> Dict[str, Any]:
        """Get aggregated summary across all dogs"""
        return self.analytics.get_global_summary()

    def get_gate_stats(self) -> Dict[str, Any]:
        """Get Stage 1 detection statistics"""
        return self.gate.get_stats()

    # Configuration

    def update_thresholds(self, base: float = None, close: float = None,
                         mid: float = None, far: float = None):
        """Update bark gate thresholds"""
        self.gate.update_thresholds(base, close, mid, far)

    def reset_analytics(self, dog_id: str = None):
        """Reset analytics for one or all dogs"""
        if dog_id:
            self.analytics.reset_dog(dog_id)
        else:
            self.analytics.reset_all()


# Singleton instance
_bark_detector_instance: Optional[BarkDetector] = None


def get_bark_detector(config: Optional[BarkGateConfig] = None,
                     enable_emotion: bool = True) -> BarkDetector:
    """
    Get or create the singleton BarkDetector instance.

    Args:
        config: Optional configuration (only used on first call)
        enable_emotion: Whether to enable emotion classification

    Returns:
        BarkDetector singleton instance
    """
    global _bark_detector_instance

    if _bark_detector_instance is None:
        _bark_detector_instance = BarkDetector(config, enable_emotion)

    return _bark_detector_instance
