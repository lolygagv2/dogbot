#!/usr/bin/env python3
"""
3-Stage AI Controller for TreatSensei DogBot - SINGLE MODEL VERSION
Uses dogpose_14.hef for BOTH detection and pose (YOLOv8-pose outputs both)
Stage 1: Dog Detection + Pose from single inference
Stage 2: (Combined with Stage 1 - no separate inference needed)
Stage 3: Behavior Analysis (CPU) - temporal keypoint analysis
"""

import numpy as np
import cv2
import time
import threading
import logging
import json
import torch
from typing import List, Dict, Tuple, Optional, Any
from pathlib import Path
from collections import deque
from dataclasses import dataclass
from core.dog_tracker import DogTracker
from core.event_publisher import DogEventPublisher
from core.dog_database import DogDatabase
from core.bus import EventBus
from services.ai.pose_validator import get_pose_validator, PoseValidatorConfig
from services.ai.geometric_classifier import get_geometric_classifier, GeometricConfig

# Set up logging
logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')

try:
    import hailo_platform as hpf
    HAILO_AVAILABLE = True
except ImportError:
    HAILO_AVAILABLE = False
    print("Warning: Hailo platform not available")

logger = logging.getLogger(__name__)

@dataclass
class Detection:
    """Dog detection result"""
    x1: int
    y1: int
    x2: int
    y2: int
    confidence: float

    @property
    def center(self) -> Tuple[int, int]:
        return ((self.x1 + self.x2) // 2, (self.y1 + self.y2) // 2)

    @property
    def width(self) -> int:
        return self.x2 - self.x1

    @property
    def height(self) -> int:
        return self.y2 - self.y1

@dataclass
class PoseKeypoints:
    """Dog pose keypoints result"""
    keypoints: np.ndarray  # Shape: (24, 3) - x, y, confidence
    detection: Detection

@dataclass
class BehaviorResult:
    """Behavior analysis result"""
    behavior: str
    confidence: float
    timestamp: float
    # Index into the detections list this result belongs to. Stage 3 skips
    # dogs (invalid pose, clipped box, cooldown), so the position in the
    # behaviors list is NOT the detection index — routing by list position
    # put Elsa's behavior on the other box (2026-10-03).
    dog_index: int = -1

class AI3StageControllerFixed:
    """3-Stage AI controller using working HEF direct API"""

    def __init__(self, config_path: str = "ai/models/config.json"):
        """Initialize 3-stage AI controller"""
        self.initialized = False
        self.config_path = config_path
        self.config = None

        # One network at a time on the chip: the detector's inference and the
        # Coach picture classifier (services/ai/pose_v2.py) take turns here.
        self.chip_lock = threading.Lock()
        self.aux_release_hooks = []      # called before the VDevice is released
        # VDevice for model loading
        self.vdevice = None
        self.model_loaded = False

        # Single model path (pose model does both detection + pose)
        self.model_path = None

        # TorchScript behavior model
        self.behavior_model = None
        self.behavior_model_path = None

        # Currently active model components
        self.active_hef = None
        self.active_network_group = None
        self.active_network_group_params = None
        self.active_input_vstreams_params = None
        self.active_output_vstreams_params = None
        self.active_input_info = None
        self.active_output_infos = None

        # Stage 3: Temporal behavior analysis
        self.T = 16  # Temporal window size (frames)
        self.pose_history = deque(maxlen=self.T)  # Stores list of keypoints per frame
        self.behaviors = ["stand", "sit", "lie", "spin"]  # Behavior classes (cross REMOVED - unreliable)

        # Frame dimensions for behavior normalization (updated each frame)
        self.current_frame_w = 640
        self.current_frame_h = 640
        self.behavior_cooldowns = {}  # Per-dog cooldowns
        self.cooldown_timers = {}
        self.prob_th = 0.7  # Behavior probability threshold
        self.behavior_confidence_threshold = 0.7  # Alias for behavior publishing

        # CRITICAL: Hailo inference rate limiting to prevent driver crashes
        # The Hailo driver crashes with "vdma_buffer_map ioctl failed" if called too frequently
        self._min_inference_interval = 0.100  # 100ms minimum between inference calls
        self._last_inference_time = 0.0
        self._cached_result = ([], [], [])  # (detections, poses, behaviors)
        self._inference_skip_count = 0  # Track how often we use cache

        # Camera settings
        self.camera_rotation = 0  # Fixed at 0 as per your notes
        self.input_size = (640, 640)

        # Load configuration
        self._load_config()

        # Initialize dog tracker with persistence rules
        self.dog_tracker = DogTracker(self.config) if self.config else None

        # Initialize event system and database
        self.event_bus = EventBus()
        self.event_publisher = DogEventPublisher(self.event_bus)
        self.dog_database = DogDatabase()

        # Initialize pose validator for filtering bad detections
        # BALANCED FOR BOTH CLOSE (10") AND FAR (10') DISTANCES:
        # - Close: may only see face + front paws, fluffy fur, front-facing
        # - Far: full body visible, can use more keypoints
        # - Geometry checks disabled - don't assume side-view
        validator_config = PoseValidatorConfig(
            min_keypoint_confidence=0.30,  # Moderate - works for both close and far
            min_visible_keypoints=4,       # Moderate - close has fewer, far has more
            blur_threshold=70.0,           # Moderate for motion
            min_bbox_area=2500,            # Allow smaller for far dogs
            temporal_window=4,             # Moderate temporal voting
            temporal_threshold=0.5,        # Looser - individual frames can be noisy
            cross_confidence_penalty=0.20, # Penalize cross (hard to detect reliably)
            enable_geometry_check=False,   # Disable - doesn't work for front-facing
        )
        self.pose_validator = get_pose_validator(validator_config)
        self._validation_enabled = True  # Can be disabled for debugging
        self._temporal_voting_enabled = True  # Can be disabled for debugging
        from services.ai.turn_tracker import TurnTracker
        self.turn_tracker = TurnTracker()
        self._lstm_spin_streak = {}  # dog_idx -> consecutive LSTM spin frames (anti-blip gate)
        # Per-stage timing profile (2026-07-25 FPS investigation): accumulates
        # seconds per stage, logged+reset every 50 processed frames.
        self._prof = {'setup': 0.0, 'infer': 0.0, 'parse': 0.0, 'teardown': 0.0, 'stage3': 0.0, 'n': 0}
        logger.info("PoseValidator initialized for behavior filtering")

        # Initialize geometric classifier as fallback for poor keypoint quality
        # Thresholds tuned for FRONT-FACING dogs (crowding robot for treats)
        # - Front-facing lying dog (sphinx pose): aspect ~0.8-0.95 (nearly square)
        # - Sitting dog: aspect > 1.15 (taller than wide)
        # - Standing dog: aspect 0.95-1.15 (roughly square)
        # Thresholds live in GeometricConfig's defaults (one place), re-checked
        # 2026-12-27 against owner-tagged frames after the keypoint map fix.
        geo_config = GeometricConfig()
        self.geometric_classifier = get_geometric_classifier(geo_config)
        self._use_geometric_fallback = True  # Enable geometric fallback
        self._geometric_confidence_threshold = 0.6  # Use geometric if LSTM below this
        self._force_geometric = False  # LSTM re-enabled 2026-04-27 with behavior_shared.ts (retrained on Pi-camera data)
        logger.info("GeometricClassifier initialized - LSTM enabled with geometric fallback")

    def _load_config(self):
        """Load configuration from JSON"""
        try:
            config_file = Path(self.config_path)
            if not config_file.exists():
                config_file = Path("ai/models/config.json")

            with open(config_file, 'r') as f:
                self.config = json.load(f)

            logger.info(f"Loaded config: {self.config}")

            # Update settings from config
            self.input_size = tuple(self.config["imgsz"])
            self.behavior_cooldowns = self.config["cooldown_s"]

        except Exception as e:
            logger.error(f"Failed to load config: {e}")
            # Use defaults
            self.config = {
                "imgsz": [640, 640],
                "behaviors": ["stand", "sit", "lie", "cross", "spin"],
                "prob_th": 0.7,
                "hef_path": "dogpose_14.hef",
                "detect_path": "dogdetector_14.hef"
            }

    def initialize(self) -> bool:
        """Initialize AI controller - load pose model (Hailo) and behavior model (TorchScript)"""
        if not HAILO_AVAILABLE:
            logger.error("Hailo platform not available")
            return False

        try:
            # Create VDevice
            logger.info("Creating VDevice for single-model inference")
            self.vdevice = hpf.VDevice()
            logger.info("VDevice created successfully")

            # Use pose model for everything (it outputs both detection boxes and keypoints).
            # HEF is arch-selected: the fleet mixes Hailo-8 (26 TOPS) and Hailo-8L
            # (13 TOPS) boards, and a HEF built for one is rejected by the other.
            from services.perception.hailo_arch import hef_for_arch
            self.model_path = Path("ai/models") / hef_for_arch(self.config["hef_path"])

            # Verify pose model exists
            if not self.model_path.exists():
                logger.error(f"Pose model not found: {self.model_path}")
                return False

            logger.info(f"Using single model for detection+pose: {self.model_path.name}")

            # Load the pose model (Hailo)
            if not self._load_model():
                logger.error("Failed to load pose model")
                return False
            logger.info("Pose model loaded successfully (provides both detection + keypoints)")

            # Load TorchScript behavior model (CPU) — camera-aware selection.
            # IMX500 vs IMX708 cameras produce different keypoint distributions
            # due to FOV differences, so each ships with its own trained model.
            from services.perception.camera_detect import behavior_model_for_camera
            override = (self.config.get("behavior_head_ts") or "").strip()
            model_name = override if override else behavior_model_for_camera()
            self.behavior_model_path = Path("ai/models") / model_name
            if self.behavior_model_path.exists():
                self.behavior_model = torch.jit.load(str(self.behavior_model_path), map_location="cpu").eval()
                logger.info(f"TorchScript behavior model loaded: {self.behavior_model_path.name}")
            else:
                logger.warning(f"Behavior model not found: {self.behavior_model_path}, using CPU heuristics")
                self.behavior_model = None

            # Update config-based settings
            self.T = self.config.get("T", 16)
            self.behaviors = self.config.get("behaviors", ["stand", "sit", "lie", "cross", "spin"])
            self.prob_th = self.config.get("prob_th", 0.7)
            self.behavior_cooldowns = self.config.get("cooldown_s", {})

            self.initialized = True
            logger.info("AI Controller initialized with single-model Hailo + TorchScript behavior")
            return True

        except Exception as e:
            logger.error(f"Failed to initialize AI controller: {e}")
            return False

    def _load_model(self) -> bool:
        """Load the pose model (does both detection and pose)"""
        if self.model_loaded:
            return True  # Already loaded

        # Verify VDevice is available
        if self.vdevice is None:
            logger.error("VDevice not available - cannot load model")
            return False

        try:
            # Load HEF
            self.active_hef = hpf.HEF(str(self.model_path))

            # Configure VDevice
            params = hpf.ConfigureParams.create_from_hef(
                hef=self.active_hef,
                interface=hpf.HailoStreamInterface.PCIe
            )

            network_groups = self.vdevice.configure(self.active_hef, params)
            self.active_network_group = network_groups[0]

            # Get stream info
            self.active_input_info = self.active_hef.get_input_vstream_infos()[0]
            self.active_output_infos = self.active_hef.get_output_vstream_infos()

            # Create parameters
            self.active_network_group_params = self.active_network_group.create_params()

            self.active_input_vstreams_params = hpf.InputVStreamParams.make_from_network_group(
                self.active_network_group,
                quantized=True,
                format_type=hpf.FormatType.UINT8
            )

            self.active_output_vstreams_params = hpf.OutputVStreamParams.make_from_network_group(
                self.active_network_group,
                quantized=False,
                format_type=hpf.FormatType.FLOAT32
            )

            self.model_loaded = True
            logger.info(f"Pose model loaded: {self.model_path.name}")
            return True

        except Exception as e:
            logger.error(f"Failed to load pose model: {e}")
            return False


    def process_frame_with_dogs(self, frame_4k: np.ndarray, aruco_markers: List[Tuple[int, float, float]] = None,
                                skip_behavior: bool = False) -> Dict:
        """
        Process frame with dog identification using ArUco markers

        Args:
            frame_4k: Input frame
            aruco_markers: List of (marker_id, cx, cy) tuples from ArUco detection
            skip_behavior: If True, skip Stage 2-3 (pose analysis + behavior classification).
                          Used by Silent Guardian which only needs dog detection for bark attribution.

        Returns:
            Dict with detections, poses, behaviors, and dog assignments
        """
        # Get basic detections
        detections, poses, behaviors = self.process_frame(frame_4k, skip_behavior=skip_behavior)

        # Suppress phantom duplicate boxes that overlap an ARUCO-identified dog.
        # YOLO NMS at IOU 0.5 can leave ~0.45-IOU overlaps; when two boxes contain
        # the same ARUCO marker, downstream stages wrongly treat them as two dogs.
        if aruco_markers:
            detections, poses, behaviors = self._deduplicate_aruco_overlaps(
                detections, poses, behaviors, aruco_markers
            )

        result = {
            'detections': detections,
            'poses': poses,
            'behaviors': behaviors,
            'dog_assignments': {},
            'dog_id_methods': {}  # Identification methods: aruco, color, persistence, unknown
        }

        # Apply dog tracking if available
        if self.dog_tracker and aruco_markers is not None:
            # Pass frame for color-based identification fallback
            assignments = self.dog_tracker.process_frame(detections, aruco_markers, frame=frame_4k)
            result['dog_assignments'] = assignments

            # Get identification methods from tracked dogs
            tracked_dogs = self.dog_tracker.get_tracked_dogs()
            for dog_name, dog_data in tracked_dogs.items():
                id_method = dog_data.get('id_method', 'unknown')
                # Find which detection index this dog name corresponds to
                for idx, assigned_name in assignments.items():
                    if assigned_name == dog_name:
                        result['dog_id_methods'][idx] = id_method

            # Add dog names to behaviors and publish events
            for idx, behavior in enumerate(behaviors):
                if idx in assignments:
                    behavior.dog_name = assignments[idx]
                    dog_name = assignments[idx]

                    # Get marker ID from dog name
                    marker_id = self.dog_tracker.dog_names.get(dog_name, None)

                    # Publish behavior detection event
                    if behavior.behavior and behavior.confidence > self.behavior_confidence_threshold:
                        self.event_publisher.publish_behavior_detected(
                            dog_name=dog_name,
                            dog_id=marker_id,
                            behavior=behavior.behavior,
                            confidence=behavior.confidence
                        )

                        # Record in database
                        self.dog_database.record_behavior(marker_id, behavior.behavior, behavior.confidence)

                        # NOTE: Treat dispensing is handled by CoachingEngine, NOT here
                        # Removed auto-dispense logic that was bypassing coaching validation

        return result

    def get_dog_progress_report(self, marker_id: int) -> str:
        """Generate progress report for a specific dog"""
        return self.dog_database.generate_progress_report(marker_id)

    def process_frame(self, frame_4k: np.ndarray, skip_behavior: bool = False) -> Tuple[List[Detection], List[PoseKeypoints], List[BehaviorResult]]:
        """
        Process full pipeline on 4K frame using single-model inference
        Returns: (detections, poses, behaviors)

        Args:
            frame_4k: Input frame
            skip_behavior: If True, skip Stage 3 behavior analysis (geometric classifier,
                          temporal voting, LSTM). Used by Silent Guardian to save CPU.

        CRITICAL: Rate-limited to prevent Hailo driver crashes.
        The Hailo DMA buffer allocation fails if inference is called too frequently.
        """
        if not self.initialized:
            return [], [], []

        try:
            current_time = time.time()

            # CRITICAL: Rate limiting to prevent Hailo driver crash
            # "hailo_vdma_buffer_map ioctl failed" occurs from rapid inference calls
            time_since_last = current_time - self._last_inference_time
            if time_since_last < self._min_inference_interval:
                self._inference_skip_count += 1
                # Log periodically to show rate limiting is working
                if self._inference_skip_count % 100 == 0:
                    logger.debug(f"Hailo rate limit: skipped {self._inference_skip_count} inference calls, using cache")
                # Detections/poses are fine to repeat (overlay, tracking); the
                # behaviors are NOT: the detector loop runs ~20 Hz and every
                # cached tick re-published the same BehaviorResult as a fresh
                # event, so a single inference satisfied the interpreter's
                # 2-event debounce and flicker reset the hold timer (2026-10-03).
                cached_dets, cached_poses, _ = self._cached_result
                return (cached_dets, cached_poses, [])

            # Run inference (rate limit passed)
            self._last_inference_time = current_time

            # Single inference gets both detections and poses
            detections, poses = self._run_combined_inference(frame_4k)

            if not detections:
                self._prof_tick()
                self._cached_result = (detections, [], [])
                return self._cached_result

            # Stage 3: Analyze behaviors from pose history (pass frame for validation)
            # Skip in lightweight mode (Silent Guardian) to free CPU for emotion classifier
            if skip_behavior:
                self._cached_result = (detections, poses, [])
                return self._cached_result

            _ts3 = time.perf_counter()
            behaviors = self._stage3_analyze_behavior(poses, frame_4k)
            self._prof['stage3'] += time.perf_counter() - _ts3
            self._prof_tick()

            # Cache the result
            self._cached_result = (detections, poses, behaviors)
            return self._cached_result

        except Exception as e:
            logger.error(f"Error processing frame: {e}")
            return self._cached_result  # Return cached result on error instead of empty

    def _prof_tick(self):
        """Count one completed inference; log + reset per-stage averages every 500 (~50s at 10Hz)."""
        self._prof['n'] += 1
        n = self._prof['n']
        if n >= 500:
            p = self._prof
            logger.info(
                f"[PROF] {n} inferences — avg ms: hailo_setup={p['setup']/n*1000:.1f} "
                f"infer={p['infer']/n*1000:.1f} parse={p['parse']/n*1000:.1f} "
                f"teardown={p['teardown']/n*1000:.1f} stage3={p['stage3']/n*1000:.1f}")
            self._prof = {'setup': 0.0, 'infer': 0.0, 'parse': 0.0, 'teardown': 0.0, 'stage3': 0.0, 'n': 0}

    def _run_combined_inference(self, frame_4k: np.ndarray) -> Tuple[List[Detection], List[PoseKeypoints]]:
        """Run single inference to get both detections and poses from pose model

        CRITICAL: Wrapped with robust error handling to prevent Hailo driver crashes
        from taking down the entire service. Common errors:
        - "hailo_vdma_buffer_map ioctl failed" - DMA resource exhaustion
        - HailoRTStatusException - Various driver errors
        """
        detections = []
        poses = []

        try:
            if not self.model_loaded:
                logger.error("Model not loaded")
                return [], []

            # Downsample 4K to 640x640 for inference
            h_4k, w_4k = frame_4k.shape[:2]
            # Store frame dimensions for proper behavior normalization
            self.current_frame_w = w_4k
            self.current_frame_h = h_4k
            frame_640 = cv2.resize(frame_4k, self.input_size)

            # Prepare input (BGR format)
            frame_input = frame_640

            if not self.active_network_group:
                raise RuntimeError("No active network group")

            try:
                _t0 = time.perf_counter()
                with self.chip_lock, self.active_network_group.activate(self.active_network_group_params):
                    with hpf.InferVStreams(self.active_network_group,
                                          self.active_input_vstreams_params,
                                          self.active_output_vstreams_params) as infer_pipeline:
                        _t1 = time.perf_counter()

                        # Prepare input - ensure UINT8 and correct shape
                        input_tensor = np.expand_dims(frame_input, axis=0).astype(np.uint8)
                        input_name = list(self.active_input_vstreams_params.keys())[0]
                        input_data = {input_name: input_tensor}

                        # Run inference - this is where Hailo driver crashes can occur
                        output_data = infer_pipeline.infer(input_data)
                        _t2 = time.perf_counter()

                        # Parse BOTH detections and keypoints from pose model output
                        detections, poses = self._parse_pose_model_output(output_data, w_4k, h_4k)
                        _t3 = time.perf_counter()

            except OSError as e:
                # Catch Hailo driver errors (ioctl failures, DMA errors)
                error_str = str(e).lower()
                if 'ioctl' in error_str or 'vdma' in error_str or 'hailo' in error_str:
                    logger.error(f"Hailo driver error (non-fatal): {e}")
                    # Increase rate limit temporarily to let driver recover
                    self._min_inference_interval = min(0.500, self._min_inference_interval * 2)
                    logger.warning(f"Increased inference interval to {self._min_inference_interval:.3f}s")
                else:
                    raise  # Re-raise non-Hailo errors
            else:
                # Successful inference: decay the interval back toward the
                # 0.1s base. Without this the doubling above was a one-way
                # ratchet — a single driver hiccup pinned the pipeline at
                # 2 FPS for the life of the process.
                if self._min_inference_interval > 0.100:
                    self._min_inference_interval = max(0.100, self._min_inference_interval * 0.9)
                # Accumulate per-stage timings (teardown = context-manager exit,
                # i.e. network-group deactivate + vstream destruction)
                _t4 = time.perf_counter()
                self._prof['setup'] += _t1 - _t0
                self._prof['infer'] += _t2 - _t1
                self._prof['parse'] += _t3 - _t2
                self._prof['teardown'] += _t4 - _t3

            return detections, poses

        except Exception as e:
            # Catch-all to prevent any crash from killing the service
            error_name = type(e).__name__
            if 'HailoRT' in error_name or 'Hailo' in error_name:
                logger.error(f"Hailo runtime error (non-fatal): {error_name}: {e}")
            else:
                logger.error(f"Combined inference error: {error_name}: {e}")
            return [], []

    def _parse_pose_model_output(self, outputs: Dict[str, np.ndarray], orig_w: int, orig_h: int) -> Tuple[List[Detection], List[PoseKeypoints]]:
        """Parse pose model output to get both detections and keypoints"""
        detections = []
        poses = []

        try:
            # Group outputs by scale for 640x640 input
            # Expected scales for 640x640: 80x80, 40x40, 20x20
            scales = {
                '80x80': {'bbox': None, 'kpts': None, 'conf': None},
                '40x40': {'bbox': None, 'kpts': None, 'conf': None},
                '20x20': {'bbox': None, 'kpts': None, 'conf': None}
            }

            # Map outputs based on shape patterns
            for layer_name, output in outputs.items():
                if len(output.shape) != 4:
                    continue

                h, w = output.shape[1], output.shape[2]
                channels = output.shape[3]

                scale_name = None
                output_type = None

                if (h, w) == (80, 80):
                    scale_name = '80x80'
                elif (h, w) == (40, 40):
                    scale_name = '40x40'
                elif (h, w) == (20, 20):
                    scale_name = '20x20'

                if scale_name and channels == 64:
                    output_type = 'bbox'
                elif scale_name and channels == 72:
                    output_type = 'kpts'
                elif scale_name and channels == 1:
                    output_type = 'conf'

                if scale_name and output_type:
                    scales[scale_name][output_type] = output

            # Find detections across all scales
            strides = [8, 16, 32]
            scale_names = ['80x80', '40x40', '20x20']
            scale_factors = (orig_w / 640, orig_h / 640)

            for scale_idx, scale_name in enumerate(scale_names):
                scale_data = scales[scale_name]

                if not all(scale_data[key] is not None for key in ['bbox', 'kpts', 'conf']):
                    continue

                bbox_out = scale_data['bbox']
                kpts_out = scale_data['kpts']
                conf_out = scale_data['conf']

                _, h, w, _ = bbox_out.shape
                stride = strides[scale_idx]

                # Vectorized confidence gate (2026-07-25, from [PROF] data):
                # sigmoid the whole grid in one numpy op, then decode only the
                # cells that pass (typically 0-20 of 8400 across all scales).
                # The old per-cell Python loop cost ~67ms/frame and was the
                # pipeline's main bottleneck (Hailo inference itself is 33ms).
                conf_map = 1.0 / (1.0 + np.exp(-np.clip(
                    conf_out[0, :, :, 0].astype(np.float32), -500, 500)))
                # 0.6 threshold: raised from 0.5 to prevent arms/objects being
                # classified as dogs.
                for _cell in np.argwhere(conf_map >= 0.6):
                    # Single-iteration inner loop keeps the original decode
                    # body's indentation intact (body below is unchanged).
                    for i, j in ((int(_cell[0]), int(_cell[1])),):
                        conf = float(conf_map[i, j])

                        # Decode bounding box from DFL format (64 channels = 4 sides * 16 bins)
                        bbox_raw = bbox_out[0, i, j, :]

                        # DFL decode: reshape to (4, 16), softmax, weighted sum
                        bbox_dfl = bbox_raw.reshape(4, 16)
                        # Softmax
                        bbox_dfl_exp = np.exp(bbox_dfl - np.max(bbox_dfl, axis=1, keepdims=True))
                        bbox_probs = bbox_dfl_exp / np.sum(bbox_dfl_exp, axis=1, keepdims=True)
                        # Weighted sum with bins 0-15
                        bins = np.arange(16)
                        dist = np.sum(bbox_probs * bins, axis=1)  # [left, top, right, bottom]

                        # Convert to coordinates
                        cx = (j + 0.5) * stride
                        cy = (i + 0.5) * stride
                        x1 = (cx - dist[0] * stride)
                        y1 = (cy - dist[1] * stride)
                        x2 = (cx + dist[2] * stride)
                        y2 = (cy + dist[3] * stride)

                        # Scale to original frame size
                        x1_scaled = int(x1 * scale_factors[0])
                        y1_scaled = int(y1 * scale_factors[1])
                        x2_scaled = int(x2 * scale_factors[0])
                        y2_scaled = int(y2 * scale_factors[1])

                        # Clamp to frame bounds
                        x1_scaled = max(0, min(x1_scaled, orig_w))
                        y1_scaled = max(0, min(y1_scaled, orig_h))
                        x2_scaled = max(0, min(x2_scaled, orig_w))
                        y2_scaled = max(0, min(y2_scaled, orig_h))

                        # Valid bounding box check
                        if x2_scaled <= x1_scaled or y2_scaled <= y1_scaled:
                            continue

                        detection = Detection(x1_scaled, y1_scaled, x2_scaled, y2_scaled, float(conf))
                        detections.append(detection)

                        # Decode keypoints (72 channels = 24 keypoints * 3 [x, y, conf])
                        kpts_raw = kpts_out[0, i, j, :]
                        kpts = np.zeros((24, 3), dtype=np.float32)

                        for k in range(24):
                            # Keypoint decoding - FIXED based on official Hailo YOLOv8 pose postprocessing
                            # Formula: kpts = stride * (raw * 2 - 0.5) + center
                            # Simplified: kpts = (raw * 2 + cell_pos) * stride (approximately)
                            raw_x = kpts_raw[k * 3]
                            raw_y = kpts_raw[k * 3 + 1]
                            kpts[k, 0] = (raw_x * 2 + j) * stride * scale_factors[0]
                            kpts[k, 1] = (raw_y * 2 + i) * stride * scale_factors[1]
                            kpts[k, 2] = 1.0 / (1.0 + np.exp(-kpts_raw[k * 3 + 2]))

                        # Check bounding box aspect ratio (dogs aren't door-shaped)
                        # This is the ONLY hard rejection - aspect ratio is reliable
                        bbox_width = x2_scaled - x1_scaled
                        bbox_height = y2_scaled - y1_scaled
                        aspect_ratio = bbox_height / max(bbox_width, 1)
                        if aspect_ratio > 2.5 or aspect_ratio < 0.25:
                            logger.debug(f"Rejecting detection: bad aspect ratio {aspect_ratio:.2f}")
                            detections.pop()
                            continue

                        # Log keypoint quality but DON'T reject - we use aspect ratio for classification
                        confident_kpts = np.sum(kpts[:, 2] > 0.3)
                        leg_keypoints = kpts[0:12, 2]   # legs are 0-11 (services/ai/dog_keypoints.py)
                        confident_legs = np.sum(leg_keypoints > 0.2)
                        if confident_kpts < 6:
                            logger.debug(f"Low keypoint confidence ({confident_kpts}/24) - will use aspect-only classification")

                        poses.append(PoseKeypoints(kpts, detection))

            # Apply NMS to remove duplicate detections
            if len(detections) > 1:
                detections, poses = self._apply_nms(detections, poses, iou_threshold=0.5)

            return detections, poses

        except Exception as e:
            logger.error(f"Error parsing pose model output: {e}")
            import traceback
            traceback.print_exc()
            return [], []

    def _apply_nms(self, detections: List[Detection], poses: List[PoseKeypoints], iou_threshold: float = 0.5) -> Tuple[List[Detection], List[PoseKeypoints]]:
        """Apply Non-Maximum Suppression to remove duplicate detections"""
        if len(detections) <= 1:
            return detections, poses

        # Sort by confidence
        indices = sorted(range(len(detections)), key=lambda i: detections[i].confidence, reverse=True)
        keep = []

        while indices:
            current = indices.pop(0)
            keep.append(current)

            remaining = []
            for idx in indices:
                iou = self._compute_iou(detections[current], detections[idx])
                if iou < iou_threshold:
                    remaining.append(idx)
            indices = remaining

        return [detections[i] for i in keep], [poses[i] for i in keep]

    def _compute_iou(self, det1: Detection, det2: Detection) -> float:
        """Compute IoU between two detections"""
        x1 = max(det1.x1, det2.x1)
        y1 = max(det1.y1, det2.y1)
        x2 = min(det1.x2, det2.x2)
        y2 = min(det1.y2, det2.y2)

        inter_area = max(0, x2 - x1) * max(0, y2 - y1)
        area1 = det1.width * det1.height
        area2 = det2.width * det2.height
        union_area = area1 + area2 - inter_area

        return inter_area / union_area if union_area > 0 else 0

    def _deduplicate_aruco_overlaps(self, detections, poses, behaviors, aruco_markers,
                                     iou_threshold: float = 0.3):
        """Drop phantom boxes that overlap an ARUCO-identified dog.

        Two passes:
          1. If multiple boxes contain the same marker center, keep the highest-
             confidence one and drop the others.
          2. For each remaining ARUCO-tagged box, drop any other box whose IOU
             with it exceeds `iou_threshold` (default 0.3). Preserves a genuine
             second untagged dog that sits apart from the tagged one.
        """
        if not detections or not aruco_markers:
            return detections, poses, behaviors

        def point_in_box(cx, cy, det):
            return det.x1 <= cx <= det.x2 and det.y1 <= cy <= det.y2

        drop = set()
        aruco_box_indices = {}  # marker_id -> kept detection index

        # Pass 1: per-marker dedup
        for marker_id, cx, cy in aruco_markers:
            containing = [i for i, d in enumerate(detections)
                          if i not in drop and point_in_box(cx, cy, d)]
            if not containing:
                continue
            best = max(containing, key=lambda i: detections[i].confidence)
            aruco_box_indices[marker_id] = best
            for i in containing:
                if i != best:
                    drop.add(i)
                    logger.debug(
                        f"Suppressed phantom dog box {i} (conf={detections[i].confidence:.2f}) "
                        f"sharing ARUCO {marker_id} with box {best}"
                    )

        # Pass 2: IOU suppression against ARUCO-tagged boxes
        for marker_id, aruco_idx in aruco_box_indices.items():
            for i, det in enumerate(detections):
                if i == aruco_idx or i in drop:
                    continue
                iou = self._compute_iou(detections[aruco_idx], det)
                if iou >= iou_threshold:
                    drop.add(i)
                    logger.debug(
                        f"Suppressed phantom dog box {i} IOU={iou:.2f} "
                        f"overlap with ARUCO {marker_id} (box {aruco_idx})"
                    )

        if not drop:
            return detections, poses, behaviors

        keep = [i for i in range(len(detections)) if i not in drop]
        new_dets = [detections[i] for i in keep]
        new_poses = [poses[i] for i in keep] if poses and len(poses) == len(detections) else poses
        new_behs = [behaviors[i] for i in keep] if behaviors and len(behaviors) == len(detections) else behaviors
        return new_dets, new_poses, new_behs

    def _stage3_analyze_behavior(self, poses: List[PoseKeypoints], frame: np.ndarray = None) -> List[BehaviorResult]:
        """Stage 3: Temporal behavior analysis using TorchScript model with pose validation"""
        behaviors = []

        if not poses:
            # Still add empty frame to history to maintain temporal consistency
            self.pose_history.append([])
            return behaviors

        try:
            # Store full PoseKeypoints objects (including bboxes) for proper normalization
            self.pose_history.append(poses)

            # Need enough temporal history
            if len(self.pose_history) < self.T:
                return behaviors

            # Use TorchScript model if available
            if self.behavior_model is not None:
                behaviors = self._analyze_with_torchscript(poses, frame)
            else:
                # Fallback to simple heuristics
                current_time = time.time()
                for i, pose in enumerate(poses):
                    behavior = self._classify_pose_heuristic(pose.keypoints)
                    if behavior and self._check_cooldown(behavior, i):
                        behaviors.append(BehaviorResult(behavior, 0.8, current_time, dog_index=dog_idx))
                        self._update_cooldown(behavior, i)

            return behaviors

        except Exception as e:
            logger.error(f"Stage 3 behavior error: {e}")
            return behaviors

    def _rules_must_agree(self, pose, lstm_behavior: str, lstm_prob: float, dog_idx: int = 0):
        """-> (behavior, confidence, method). The LSTM's sit / lie / stand is
        kept only when the keypoint rules say the same; else the rules win."""
        d = pose.detection
        geo_b, geo_c, geo_m = self.geometric_classifier.classify_still(
            pose.keypoints, (d.x1, d.y1, d.x2, d.y2), box_bottom_frac=d.y2 / float(self.input_size[1]))
        if geo_b == "unclear":
            return "unclear", 0.0, f"unclear_{geo_m}"
        if geo_b == lstm_behavior:
            return lstm_behavior, lstm_prob, "lstm"
        logger.debug(f"Dog {dog_idx}: LSTM {lstm_behavior}@{lstm_prob:.2f} overruled by rules "
                     f"{geo_b}@{geo_c:.2f} ({geo_m})")
        return geo_b, geo_c, f"geometric_overrules_lstm_{geo_m}"

    def _analyze_with_torchscript(self, current_poses: List[PoseKeypoints], frame: np.ndarray = None) -> List[BehaviorResult]:
        """Analyze behavior using TorchScript temporal model with pose validation"""
        behaviors = []
        current_time = time.time()

        try:
            # Get temporal sequence from history (now contains full PoseKeypoints objects)
            sequence = list(self.pose_history)

            # Defensive check: ensure sequence has valid data
            if not sequence:
                return behaviors

            # Filter out empty frame_poses and calculate max_dogs safely
            valid_frame_poses = [fp for fp in sequence if fp and len(fp) > 0]
            if not valid_frame_poses:
                return behaviors

            max_dogs = max(len(frame_poses) for frame_poses in valid_frame_poses)
            if max_dogs == 0:
                return behaviors

            # Track which dogs have valid poses in current frame (for validation)
            valid_dog_mask = [True] * max_dogs

            # Validate current poses if validation is enabled
            if self._validation_enabled and frame is not None and len(current_poses) > 0:
                for dog_idx, pose in enumerate(current_poses):
                    if dog_idx >= max_dogs:
                        break
                    det = pose.detection
                    bbox = (det.x1, det.y1, det.x2, det.y2)

                    validation = self.pose_validator.validate_pose(
                        frame, pose.keypoints, bbox, check_blur=True
                    )

                    if not validation.is_valid:
                        valid_dog_mask[dog_idx] = False
                        logger.debug(f"Dog {dog_idx} pose rejected: {validation.reason}")

            # Skip LSTM inference entirely when geometric is forced — saves significant CPU
            # LSTM result would just be overridden by geometric anyway
            if self._force_geometric:
                pass  # Skip straight to shared geometric classification loop below
            else:
                # Full LSTM path (currently disabled via _force_geometric=True)
                tensor_data = []

                for frame_idx, frame_poses in enumerate(sequence):
                    frame_data = []
                    for i in range(max_dogs):
                        if i < len(frame_poses):
                            pose = frame_poses[i]
                            kpts = pose.keypoints
                            if kpts.shape[0] >= 24 and kpts.shape[1] >= 2:
                                pose_data = kpts[:24, :2].copy()

                                det = pose.detection
                                x1, y1, x2, y2 = det.x1, det.y1, det.x2, det.y2
                                w = max(x2 - x1, 1e-6)
                                h = max(y2 - y1, 1e-6)

                                pose_data[:, 0] = np.clip((pose_data[:, 0] - x1) / w, 0, 1)
                                pose_data[:, 1] = np.clip((pose_data[:, 1] - y1) / h, 0, 1)
                            else:
                                pose_data = np.zeros((24, 2))
                            frame_data.append(pose_data)
                        else:
                            frame_data.append(np.zeros((24, 2)))
                    tensor_data.append(frame_data)

                tensor_input = torch.tensor(np.array(tensor_data), dtype=torch.float32)
                tensor_input = tensor_input - 0.5

                T_len = len(tensor_data)
                num_dogs = tensor_input.shape[1]

                tensor_input = tensor_input.transpose(0, 1)
                tensor_input = tensor_input.reshape(num_dogs, T_len, -1)

                with torch.no_grad():
                    output = self.behavior_model(tensor_input)

                probs = torch.softmax(output, dim=-1).numpy()
                probs = np.clip(probs, 0.0, 0.98)

                if probs.ndim == 1:
                    probs = probs.reshape(1, -1)

            # Get behaviors for each dog (shared path for both geometric-only and LSTM)
            if not self._force_geometric:
                dog_range = range(min(max_dogs, len(probs)))
            else:
                dog_range = range(max_dogs)

            for dog_idx in dog_range:
                # SPIN as movement over time (services/ai/turn_tracker.py): one
                # full turn of the body axis inside 4 s. Runs on every frame,
                # before the still-pose classifiers and their skips — a turning
                # dog is blurred and clipped more often than a posing one.
                if dog_idx < len(current_poses) and current_poses[dog_idx] is not None:
                    try:
                        _tp = current_poses[dog_idx]
                        _td = _tp.detection
                        _turned, _turn_conf = self.turn_tracker.update(
                            f"dog_{dog_idx}", _tp.keypoints, (_td.x1, _td.y1, _td.x2, _td.y2), current_time)
                    except Exception as e:
                        _turned, _turn_conf = False, 0.0
                        logger.debug(f"turn tracker: {e}")
                    if _turned:
                        self._lstm_spin_streak.pop(dog_idx, None)
                        if self._check_cooldown('spin', dog_idx):
                            _res = BehaviorResult('spin', _turn_conf, current_time, dog_index=dog_idx)
                            _res.method = 'turn'
                            behaviors.append(_res)
                            self._update_cooldown('spin', dog_idx)
                            logger.info(f"Behavior: spin (full turn, conf={_turn_conf:.2f})")
                        continue

                # Skip dogs with invalid poses (from validation) — applies to both paths
                if dog_idx < len(valid_dog_mask) and not valid_dog_mask[dog_idx]:
                    logger.debug(f"Skipping dog {dog_idx} due to invalid pose")
                    continue

                # Skip classification when the bbox is clipped at the top/bottom
                # frame edge: a truncated dog corrupts both classifiers — the
                # aspect ratio collapses into the 'lie' band (sitting dog reads
                # as lie) and the bbox-relative LSTM tensor rescales the whole
                # skeleton. Better no label than a confident wrong one; the
                # coach clip-reframe re-frames the dog within a second or two.
                if dog_idx < len(current_poses) and current_poses[dog_idx] is not None:
                    _det = current_poses[dog_idx].detection
                    _clip = 8  # px, same margin as the pan_tilt clip-reframe
                    _clipped = _det.y1 <= _clip or _det.y2 >= self.input_size[1] - _clip
                    _box_h = _det.y2 - _det.y1
                    # Only skip when the VISIBLE part is small (< half the
                    # frame): a tall sitting dog that merely touches an edge is
                    # still classifiable. The blanket skip starved stage 3 —
                    # 467 clipped skips vs ~100 classifications in the Sep 20-22
                    # coach sessions (2026-10-03).
                    if _clipped and _box_h < 0.5 * self.input_size[1]:
                        logger.debug(f"Skipping dog {dog_idx}: bbox clipped at frame edge (h={_box_h:.0f})")
                        continue

                if not self._force_geometric:
                    dog_probs = probs[dog_idx]
                    max_idx = np.argmax(dog_probs)
                    max_prob = float(dog_probs[max_idx])
                else:
                    max_idx = 0
                    max_prob = 0.0

                # Debug: log keypoint stats periodically (reduced frequency to save CPU)
                if dog_idx == 0:
                    if not hasattr(self, '_behavior_log_counter'):
                        self._behavior_log_counter = 0
                    self._behavior_log_counter += 1
                    if self._behavior_log_counter % 30 == 0:  # Every 30 frames (~3 sec) to reduce log spam
                        if not self._force_geometric:
                            dog_probs_local = probs[dog_idx]
                            prob_str = ", ".join([f"{b}:{p:.2f}" for b, p in zip(self.behaviors, dog_probs_local)])
                            max_behavior_idx = int(np.argmax(dog_probs_local))
                            max_behavior = self.behaviors[max_behavior_idx] if max_behavior_idx < len(self.behaviors) else "unknown"
                        else:
                            prob_str = "geometric-only"
                            max_behavior = "geometric"

                        if dog_idx < len(current_poses) and current_poses[dog_idx] is not None:
                            kpts = current_poses[dog_idx].keypoints
                            if kpts is not None and len(kpts) > 0:
                                kpt_confs = kpts[:, 2] if kpts.shape[1] > 2 else np.zeros(len(kpts))
                                visible_kpts = np.sum(kpt_confs > 0.3)
                                det = current_poses[dog_idx].detection
                                aspect = (det.y2 - det.y1) / max(det.x2 - det.x1, 1)
                                logger.debug(f"Behavior [{prob_str}] -> {max_behavior} | "
                                            f"kpts={visible_kpts}/24, aspect={aspect:.2f}")

                # Determine behavior - try geometric fallback first if conditions met
                behavior_name = None
                classification_method = "lstm"

                if self._use_geometric_fallback and dog_idx < len(current_poses):
                    pose = current_poses[dog_idx]
                    kpt_confs = pose.keypoints[:, 2]
                    visible_kpts = np.sum(kpt_confs > 0.25)

                    # Check keypoint spread - if all clustered, they're garbage
                    kpt_positions = pose.keypoints[:, :2]
                    confident_mask = kpt_confs > 0.25
                    if np.sum(confident_mask) > 3:
                        confident_kpts = kpt_positions[confident_mask]
                        kpt_spread = np.std(confident_kpts, axis=0).mean()
                        det = pose.detection
                        bbox_size = max(det.x2 - det.x1, det.y2 - det.y1, 1)
                        relative_spread = kpt_spread / bbox_size
                    else:
                        relative_spread = 0.0

                    # Use geometric if: FORCED or few keypoints OR LSTM low OR keypoints clustered
                    if (self._force_geometric or visible_kpts < 8 or
                        max_prob < self._geometric_confidence_threshold or
                        relative_spread < 0.15):  # Keypoints too clustered
                        det = pose.detection
                        bbox = (det.x1, det.y1, det.x2, det.y2)
                        dog_id_geo = f"dog_{dog_idx}"

                        # Calculate and log aspect ratio for debugging
                        bbox_width = det.x2 - det.x1
                        bbox_height = det.y2 - det.y1
                        aspect_ratio = bbox_height / max(bbox_width, 1)

                        geo_behavior, geo_conf, geo_method = self.geometric_classifier.classify(
                            pose.keypoints, bbox, dog_id_geo, box_bottom_frac=det.y2 / float(self.input_size[1])
                        )

                        # Only use geometric if it gives reasonable confidence
                        if geo_behavior == "unclear":
                            behavior_name = "unclear"
                            max_prob = 0.0
                            classification_method = f"unclear_{geo_method}"
                        elif geo_conf > 0.5:
                            behavior_name = geo_behavior
                            max_prob = geo_conf
                            classification_method = f"geometric_{geo_method}"
                            # Log at debug level to reduce spam (was info every frame)
                            logger.debug(f"GEOMETRIC: {geo_behavior} (conf={geo_conf:.2f}, method={geo_method}, "
                                        f"aspect={aspect_ratio:.2f}, kpts={visible_kpts}/24)")

                # Fall back to LSTM if geometric didn't produce result
                # NOTE: LSTM is mostly disabled (_force_geometric=True) due to poor keypoint quality
                if behavior_name is None and max_prob > self.prob_th:
                    # Safe bounds check for behaviors list
                    if self.behaviors and 0 <= max_idx < len(self.behaviors):
                        behavior_name = self.behaviors[max_idx]
                        classification_method = "lstm"
                        # Cross behavior removed from system - no post-processing needed

                # SIT override: the LSTM on this camera is biased toward 'stand'
                # — Sep 20-22 logs: "stand lstm" 58x vs "sit lstm" 3x, with
                # stand@0.98 at aspect 1.16-1.26, squarely in the geometric sit
                # band — and the geometric classifier was never consulted while
                # the LSTM was confident. Sit is the static, easy class: when the
                # box is sit-shaped and geometry says sit, geometry wins.
                if (classification_method == "lstm" and behavior_name in ("stand", "sit")
                        and dog_idx < len(current_poses) and current_poses[dog_idx] is not None):
                    _p = current_poses[dog_idx]
                    _d = _p.detection
                    _aspect = (_d.y2 - _d.y1) / max(_d.x2 - _d.x1, 1)
                    if _aspect >= 1.15:
                        _geo_b, _geo_c, _geo_m = self.geometric_classifier.classify(
                            _p.keypoints, (_d.x1, _d.y1, _d.x2, _d.y2), f"dog_{dog_idx}",
                            box_bottom_frac=_d.y2 / float(self.input_size[1]))
                        if _geo_b == "sit" and _geo_c >= 0.6:
                            logger.debug(f"Dog {dog_idx}: SIT override (lstm={behavior_name}@{max_prob:.2f}, "
                                         f"aspect={_aspect:.2f}, geo sit@{_geo_c:.2f})")
                            behavior_name = "sit"
                            max_prob = max(_geo_c, max_prob if behavior_name == "sit" else 0.0)
                            classification_method = f"geometric_sit_override_{_geo_m}"

                # Process the behavior if we have one
                # The LSTM may not decide sit / lie / stand alone (it called
                # every owner-tagged frame of 2026-12-27 wrong). Its label
                # stands only when the keypoint rules give the same one;
                # otherwise the rules' label is used. Applies to every mode.
                if (classification_method == "lstm" and behavior_name in ("stand", "sit", "lie")
                        and dog_idx < len(current_poses) and current_poses[dog_idx] is not None):
                    behavior_name, max_prob, classification_method = self._rules_must_agree(
                        current_poses[dog_idx], behavior_name, max_prob, dog_idx)

                # An unclear view (dog facing the camera with no rear points,
                # or seen from behind) is not a pose: report nothing for this
                # frame, so nothing can score, and keep watching.
                if behavior_name == "unclear":
                    self._unclear_count = getattr(self, '_unclear_count', 0) + 1
                    _now = time.time()
                    if _now - getattr(self, '_unclear_logged', 0.0) >= 5.0:
                        logger.info(f"Pose unclear ({classification_method}): no sit/lie/stand reported "
                                    f"({self._unclear_count} frames so far)")
                        self._unclear_logged = _now
                    continue

                if behavior_name is not None:
                    if behavior_name != "spin":
                        self._lstm_spin_streak.pop(dog_idx, None)
                    # SPIN bypasses temporal voting - it's a quick motion, not a held pose
                    # Temporal voting would average it out to "stand" since spin only lasts 1-2 frames
                    if behavior_name == "spin":
                        # ...but a SINGLE-frame LSTM spin is exactly how a
                        # stationary lying dog got labeled spin@98% at low FPS
                        # (2026-07-25): 16 frames at ~5 FPS spans ~3-4s and
                        # accumulated jitter reads as rotation. Require 2
                        # consecutive LSTM spin frames before accepting. The
                        # geometric path keeps its own multi-frame spin
                        # detector (aspect-history) and passes through as-is.
                        if classification_method == "lstm":
                            streak = self._lstm_spin_streak.get(dog_idx, 0) + 1
                            self._lstm_spin_streak[dog_idx] = streak
                            if streak < 4:  # was 2: still latched false spins on a stationary dog (Sep 22)
                                logger.debug(f"Dog {dog_idx}: LSTM spin streak {streak}/4 — awaiting confirmation")
                                continue
                        logger.debug("Spin bypasses temporal voting")
                    elif self._temporal_voting_enabled:
                        # Apply temporal voting for stable predictions (sit, stand, lie)
                        dog_id = f"dog_{dog_idx}"
                        stable_behavior, stable_conf, is_stable = self.pose_validator.temporal_vote(
                            dog_id, behavior_name, max_prob
                        )

                        if not is_stable:
                            logger.debug(f"Dog {dog_idx} behavior {behavior_name} unstable, waiting...")
                            continue

                        # Use temporally smoothed values
                        behavior_name = stable_behavior
                        max_prob = stable_conf

                    # Check cooldown
                    if self._check_cooldown(behavior_name, dog_idx):
                        behaviors.append(BehaviorResult(behavior_name, max_prob, current_time, dog_index=dog_idx))
                        self._update_cooldown(behavior_name, dog_idx)
                        logger.debug(f"Behavior: {behavior_name} (conf={max_prob:.2f}, method={classification_method})")

            return behaviors

        except IndexError as e:
            logger.warning(f"TorchScript behavior analysis index error (non-fatal): {e}")
            return behaviors
        except Exception as e:
            logger.error(f"TorchScript behavior analysis failed: {type(e).__name__}: {e}")
            return behaviors

    def _verify_cross_pose(self, keypoints: np.ndarray) -> bool:
        """
        Verify that front paws are actually crossed for "cross" behavior.

        Keypoint layout (24 keypoints):
        - 9: front left paw
        - 10: front right paw

        For crossed paws, the horizontal distance between paws should be small
        and ideally one paw should be positioned over/under the other.

        Args:
            keypoints: Shape (24, 3) - x, y, confidence per keypoint

        Returns:
            True if paws appear crossed, False otherwise
        """
        try:
            if keypoints.shape[0] < 11:
                return False

            # Get front paw keypoints (indices 9 and 10)
            # dogpose_14 order (services/ai/dog_keypoints.py): front paws 0 and 6
            left_paw = keypoints[0]   # x, y, conf
            right_paw = keypoints[6]

            # Check confidence - need both paws visible
            if left_paw[2] < 0.3 or right_paw[2] < 0.3:
                return True  # Can't verify - assume model is correct

            # Get normalized positions (already normalized to bbox in TorchScript input)
            # But here we have original pixel coords, need to use bbox-relative check
            # Paws should be close together horizontally for "cross"
            horizontal_dist = abs(left_paw[0] - right_paw[0])

            # Get approximate body width from shoulder keypoints (5 and 6)
            if keypoints.shape[0] >= 7:
                left_shoulder = keypoints[2]    # top of the front legs: 2 and 8
                right_shoulder = keypoints[8]
                if left_shoulder[2] > 0.3 and right_shoulder[2] > 0.3:
                    body_width = abs(left_shoulder[0] - right_shoulder[0])
                    if body_width > 0:
                        # Paws should be within 20% of body width for "cross"
                        # Tightened from 0.35 - was causing massive false positives
                        paw_ratio = horizontal_dist / body_width
                        is_crossed = paw_ratio < 0.20

                        if not is_crossed:
                            logger.debug(f"Cross verify: paw_ratio={paw_ratio:.2f} (>0.20 = NOT crossed)")

                        return is_crossed

            # Fallback: just check absolute horizontal distance
            # For 640px frame, crossed paws should be < 30px apart (tightened from 50)
            return horizontal_dist < 30

        except Exception as e:
            logger.error(f"Cross verification error: {e}")
            return False  # On error, reject cross - was causing false positives

    def _check_cooldown(self, behavior: str, dog_idx: int) -> bool:
        """Check if behavior is off cooldown"""
        key = f"{dog_idx}_{behavior}"
        if key not in self.cooldown_timers:
            return True

        elapsed = time.time() - self.cooldown_timers[key]
        cooldown_duration = self.behavior_cooldowns.get(behavior, 2.0)

        return elapsed > cooldown_duration

    def _update_cooldown(self, behavior: str, dog_idx: int):
        """Update cooldown timer for behavior"""
        key = f"{dog_idx}_{behavior}"
        self.cooldown_timers[key] = time.time()

    def _classify_pose_heuristic(self, keypoints: np.ndarray) -> Optional[str]:
        """Simple heuristic fallback for pose classification"""
        try:
            if not isinstance(keypoints, np.ndarray) or len(keypoints) < 12:
                return None

            body_points = keypoints[:12]
            if body_points.ndim == 2 and body_points.shape[1] >= 3:
                conf_mask = body_points[:, 2] > 0.3
                valid = body_points[conf_mask]
                if len(valid) < 4:
                    return None
            else:
                return None

            avg_y = np.mean(valid[:, 1])
            y_ratio = avg_y / 640

            if y_ratio > 0.72:
                return "lie"
            elif y_ratio < 0.35:
                return "stand"
            elif 0.45 <= y_ratio <= 0.68:
                return "sit"
            else:
                return "stand"

        except Exception:
            return None

    def _extract_crop_with_padding(self, frame: np.ndarray, detection: Detection, padding: float = 0.1) -> np.ndarray:
        """Extract crop from frame with padding"""
        h, w = frame.shape[:2]

        # Add padding
        width = detection.width
        height = detection.height
        pad_w = int(width * padding)
        pad_h = int(height * padding)

        # Calculate crop bounds with padding
        x1 = max(0, detection.x1 - pad_w)
        y1 = max(0, detection.y1 - pad_h)
        x2 = min(w, detection.x2 + pad_w)
        y2 = min(h, detection.y2 + pad_h)

        return frame[y1:y2, x1:x2]

    def unload_hailo(self) -> bool:
        """Sleep mode: stop using the Hailo and release it (network group, HEF,
        VDevice). With no open VDevice the hailo_pci driver puts the chip in
        D3. The TorchScript behavior model stays in RAM so wake is quick."""
        import gc
        self.model_loaded = False            # inference refuses from here on
        with self.chip_lock:                 # wait for a running inference, then let go
            for hook in self.aux_release_hooks:
                try:
                    hook()
                except Exception as e:
                    logger.warning(f"aux release hook: {e}")
        try:
            self.active_network_group = None
            self.active_network_group_params = None
            self.active_input_vstreams_params = None
            self.active_output_vstreams_params = None
            self.active_input_info = None
            self.active_output_infos = None
            self.active_hef = None
            vdev, self.vdevice = self.vdevice, None
            if vdev is not None:
                try:
                    vdev.release()
                except Exception as e:
                    logger.warning(f"VDevice release: {e}")
            del vdev
            gc.collect()
            logger.info("Hailo model unloaded, VDevice released")
            return True
        except Exception as e:
            logger.error(f"Hailo unload failed: {e}")
            return False

    def reload_hailo(self) -> bool:
        """Wake: open the VDevice again and load the pose model."""
        if self.model_loaded and self.vdevice is not None:
            return True
        try:
            self.vdevice = hpf.VDevice()
            ok = self._load_model()
            if ok:
                logger.info("Hailo model reloaded")
            return ok
        except Exception as e:
            logger.error(f"Hailo reload failed: {e}")
            return False

    def self_test(self, frame: np.ndarray) -> bool:
        """One real inference on `frame`; True when the Hailo answered.
        (_run_combined_inference swallows driver errors, so this talks to the
        network group directly.)"""
        if not self.model_loaded or frame is None:
            return False
        try:
            img = cv2.resize(frame, self.input_size)
            input_name = list(self.active_input_vstreams_params.keys())[0]
            data = {input_name: np.expand_dims(img, axis=0).astype(np.uint8)}
            with self.chip_lock, self.active_network_group.activate(self.active_network_group_params):
                with hpf.InferVStreams(self.active_network_group,
                                       self.active_input_vstreams_params,
                                       self.active_output_vstreams_params) as pipe:
                    out = pipe.infer(data)
            return bool(out) and all(v is not None and np.size(v) > 0 for v in out.values())
        except Exception as e:
            logger.error(f"Hailo self-test failed: {e}")
            return False

    def cleanup(self):
        """Clean up resources"""
        try:
            # Clear model references
            self.active_hef = None
            self.active_network_group = None
            self.active_network_group_params = None
            self.active_input_vstreams_params = None
            self.active_output_vstreams_params = None
            self.active_input_info = None
            self.active_output_infos = None
            self.model_loaded = False

            # Final VDevice cleanup
            if self.vdevice:
                self.vdevice = None

            self.initialized = False
            logger.info("AI Controller cleaned up")

        except Exception as e:
            logger.error(f"Error during cleanup: {e}")

    def get_status(self) -> Dict[str, Any]:
        """Get current status"""
        status = {
            "initialized": self.initialized,
            "hailo_available": HAILO_AVAILABLE,
            "model": self.config.get("hef_path", "N/A") if self.config else "N/A",
            "model_loaded": self.model_loaded,
            "input_size": self.input_size,
            "behavior_history_length": len(self.behavior_history),
            "vdevice_ready": self.vdevice is not None,
            "active_model_loaded": self.active_hef is not None,
            "validation_enabled": self._validation_enabled,
            "temporal_voting_enabled": self._temporal_voting_enabled,
        }

        # Add validator stats
        if hasattr(self, 'pose_validator'):
            status["validator_stats"] = self.pose_validator.get_stats()

        return status

    def set_validation_enabled(self, enabled: bool):
        """Enable or disable pose validation (for debugging)"""
        self._validation_enabled = enabled
        logger.info(f"Pose validation {'enabled' if enabled else 'disabled'}")

    def set_temporal_voting_enabled(self, enabled: bool):
        """Enable or disable temporal voting (for debugging)"""
        self._temporal_voting_enabled = enabled
        logger.info(f"Temporal voting {'enabled' if enabled else 'disabled'}")

    def reset_validator_stats(self):
        """Reset pose validator statistics"""
        if hasattr(self, 'pose_validator'):
            self.pose_validator.reset_stats()
            self.pose_validator.reset_temporal()
            logger.info("Pose validator stats and temporal history reset")