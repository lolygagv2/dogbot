"""
Geometric Behavior Classifier for Dogs
=======================================

Uses simple geometric heuristics instead of ML when keypoint quality is poor.
This is a fallback for the LSTM behavior model which requires good keypoint data.

Heuristics:
- SIT: Tall bbox (height > width), head at top, compact body
- STAND: Wide bbox (width > height), legs visible below body
- LIE: Very wide/flat bbox, body low and spread
- CROSS: Lying with paws close together (requires good paw keypoints)
- SPIN: Detected via rotation (requires temporal tracking)

Usage:
    from services.ai.geometric_classifier import GeometricClassifier

    classifier = GeometricClassifier()
    behavior, confidence, method = classifier.classify(keypoints, bbox)
"""

import numpy as np
import logging
from typing import Tuple, Optional, Dict, List
from dataclasses import dataclass
from collections import deque
import threading

from services.ai import dog_keypoints as _kp

logger = logging.getLogger(__name__)

UNCLEAR = "unclear"   # the view cannot show the pose: not a behavior, never scored


@dataclass
class GeometricConfig:
    """Configuration for geometric classification thresholds"""
    # Aspect ratio thresholds (height / width) - tuned from real testing
    # NOTE: Front-facing dogs (crowding robot for treats) look different than side-view!
    # - Front-facing lying dog (sphinx pose): aspect ~0.8-1.1 (nearly square)
    # - Side-view lying dog: aspect < 0.6 (flat/wide)
    # - Sitting dog: aspect > 1.15 (tall)
    # - Standing dog: fills the gap
    sit_min_aspect: float = 1.30      # was 1.15: a camera-facing lying dog measured 1.15-1.25, sitting 1.37+
    sit_max_aspect: float = 3.0       # Very tall when sitting upright
    stand_min_aspect: float = 1.05    # aspect-only fallback: 'undecided' band, never accepted
    stand_max_aspect: float = 1.30    # up to the sit threshold
    lie_max_aspect: float = 1.05      # box wider than tall, or nearly square

    # Keypoint position thresholds (normalized 0-1 within bbox)
    sit_head_max_y: float = 0.35      # Head should be in top 35% when sitting
    stand_head_max_y: float = 0.4     # Head in top 40% when standing
    lie_head_min_y: float = 0.3       # Head can be lower when lying

    # Rump height above the rear paws (box heights), from tagged frames 2026-12-27
    # Over both nights' saved frames (2026-12-27): sitting 0.13-0.42, standing 0.45-0.66.
    stand_rump_min_h: float = 0.44    # at or above: standing
    sit_rump_min_h: float = 0.10      # between this and stand_rump_min_h: sitting
    min_evidence_score: float = 0.40  # best score under this: no rule really fired -> unclear
    stand_back_level_min: float = 0.20  # tail base this far above the front elbows: standing
    behind_rear_paw_lower: float = 0.05  # rear paws this much lower than front paws: seen from behind...
    behind_box_bottom_min: float = 0.97  # ...when the box also reaches the bottom edge of the frame

    # Paw position thresholds for cross detection
    cross_paw_max_distance: float = 0.15  # Paws within 15% of bbox width

    # Confidence thresholds
    min_keypoint_conf: float = 0.25   # Minimum keypoint confidence to use
    high_conf_keypoints: int = 8      # Need this many for high confidence

    # Spin detection
    spin_rotation_threshold: float = 45.0  # Degrees of rotation to detect spin
    spin_history_frames: int = 10     # Frames to track for spin


class GeometricClassifier:
    """
    Classifies dog behavior using geometric heuristics.

    Works when ML model fails due to poor keypoint quality.
    """

    # Keypoint indices: dogpose_14 uses the Stanford-dogs layout, see
    # services/ai/dog_keypoints.py (the human-style order assumed here until
    # 2026-12-27 made "the head" two legs). The names below keep their old
    # meaning for the rules: shoulder / hip = top joint of the front / rear
    # leg, wrist / ankle = front / rear paw.
    NOSE = _kp.NOSE
    LEFT_EYE = _kp.LEFT_EYE
    RIGHT_EYE = _kp.RIGHT_EYE
    LEFT_EAR = _kp.LEFT_EAR_BASE
    RIGHT_EAR = _kp.RIGHT_EAR_BASE
    LEFT_SHOULDER = _kp.FRONT_LEFT_ELBOW
    RIGHT_SHOULDER = _kp.FRONT_RIGHT_ELBOW
    LEFT_ELBOW = _kp.FRONT_LEFT_KNEE
    RIGHT_ELBOW = _kp.FRONT_RIGHT_KNEE
    LEFT_WRIST = _kp.FRONT_LEFT_PAW      # Front left paw
    RIGHT_WRIST = _kp.FRONT_RIGHT_PAW    # Front right paw
    LEFT_HIP = _kp.REAR_LEFT_ELBOW
    RIGHT_HIP = _kp.REAR_RIGHT_ELBOW
    LEFT_KNEE = _kp.REAR_LEFT_KNEE
    RIGHT_KNEE = _kp.REAR_RIGHT_KNEE
    LEFT_ANKLE = _kp.REAR_LEFT_PAW       # Back left paw
    RIGHT_ANKLE = _kp.REAR_RIGHT_PAW     # Back right paw
    TAIL_BASE = _kp.TAIL_START

    def __init__(self, config: GeometricConfig = None):
        self.config = config or GeometricConfig()

        # Spin detection history per dog
        self._center_history: Dict[str, deque] = {}  # Track bbox center movement
        self._orientation_history: Dict[str, deque] = {}  # Legacy - keep for now
        self._handedness_history: Dict[str, deque] = {}  # Track left/right keypoint flips
        self._lock = threading.Lock()

        # The AI frame is always square. When the camera stream is not (720p
        # outside Coach), the AI frame is that picture squeezed sideways and
        # every box looks too tall. aspect_scale = stream height / stream
        # width puts box shapes back in true proportions (1.0 in Coach).
        self.aspect_scale = 1.0

        logger.info("GeometricClassifier initialized")

    def classify(self, keypoints: np.ndarray, bbox: Tuple[float, float, float, float],
                 dog_id: str = "default", box_bottom_frac: Optional[float] = None) -> Tuple[str, float, str]:
        """
        Classify behavior using geometric heuristics.

        Args:
            keypoints: Shape (24, 3) - x, y, confidence per keypoint
            bbox: (x1, y1, x2, y2) bounding box
            dog_id: Identifier for temporal tracking

        Returns:
            (behavior, confidence, method) where method is 'geometric' or 'aspect_only'
        """
        x1, y1, x2, y2 = bbox
        bbox_width = max(x2 - x1, 1)
        bbox_height = max(y2 - y1, 1)
        aspect_ratio = bbox_height / bbox_width * self.aspect_scale

        # Count confident keypoints
        if keypoints.shape[1] >= 3:
            confident_mask = keypoints[:, 2] >= self.config.min_keypoint_conf
            num_confident = np.sum(confident_mask)
        else:
            confident_mask = np.ones(len(keypoints), dtype=bool)
            num_confident = 0

        # Normalize keypoints to bbox (0-1)
        norm_kpts = self._normalize_keypoints(keypoints, bbox)

        # Check for spin first (requires temporal data)
        spin_detected, spin_conf = self._check_spin(norm_kpts, dog_id, confident_mask, bbox)
        if spin_detected:
            return "spin", spin_conf, "geometric_temporal"

        problem = self.view_problem(norm_kpts, confident_mask, box_bottom_frac)
        if problem:
            return UNCLEAR, 0.0, problem

        # If we have enough keypoints, use full geometric analysis
        if num_confident >= self.config.high_conf_keypoints:
            behavior, conf = self._classify_with_keypoints(norm_kpts, aspect_ratio, confident_mask)
            return behavior, conf, ("weak_or_conflicting" if behavior == UNCLEAR else "geometric")

        # Fallback to aspect ratio only
        behavior, conf = self._classify_by_aspect(aspect_ratio)
        return behavior, conf, "aspect_only"

    def classify_still(self, keypoints: np.ndarray, bbox: Tuple,
                       box_bottom_frac: Optional[float] = None) -> Tuple[str, float, str]:
        """sit / stand / lie for ONE frame, with no spin check and no history
        (so it can be called from any thread, for any dog, without disturbing
        the live classifier). -> (behavior, confidence, 'geometric' | 'aspect_only')."""
        x1, y1, x2, y2 = bbox
        aspect_ratio = max(y2 - y1, 1) / max(x2 - x1, 1) * self.aspect_scale
        keypoints = np.asarray(keypoints, dtype=float)
        if keypoints.ndim == 2 and keypoints.shape[1] >= 3:
            confident_mask = keypoints[:, 2] >= self.config.min_keypoint_conf
            norm_kpts = self._normalize_keypoints(keypoints, bbox)
            problem = self.view_problem(norm_kpts, confident_mask, box_bottom_frac)
            if problem:
                return UNCLEAR, 0.0, problem
            if int(np.sum(confident_mask)) >= self.config.high_conf_keypoints:
                behavior, conf = self._classify_with_keypoints(norm_kpts, aspect_ratio, confident_mask)
                return behavior, conf, ("weak_or_conflicting" if behavior == UNCLEAR else "geometric")
        else:
            return UNCLEAR, 0.0, "front_no_rear"
        behavior, conf = self._classify_by_aspect(aspect_ratio)
        return behavior, conf, "aspect_only"

    def view_problem(self, norm_kpts: np.ndarray, confident_mask: np.ndarray,
                     box_bottom_frac: Optional[float] = None) -> Optional[str]:
        """Why this view cannot show the pose, or None when it can.

        'front_no_rear': no rear-leg point and no tail base is visible (dog
            facing the camera): sit, stand and lie look alike.
        'from_behind': the rear paws are lower in the picture than the front
            paws (nearer the camera), or only rear paws are seen, AND the box
            reaches the bottom edge of the frame (box_bottom_frac = box bottom
            as a fraction of the frame height). A standing dog seen from
            behind read "sit" (tagged frames, 2026-12-27). The paw test alone
            also fired on dogs sitting side-on; on the 36 saved frames it
            fired on, every real rear view sat on the bottom edge (>= 0.99)
            and every side-on dog clear of it (<= 0.87). Without
            box_bottom_frac this check is skipped.
        The pose is then "unclear": never a success, keep watching."""
        if not any(confident_mask[i] for i in _kp.REAR_POINTS):
            return "front_no_rear"
        rear_y = self._get_average_y(norm_kpts, list(_kp.REAR_PAWS), confident_mask)
        front_y = self._get_average_y(norm_kpts, list(_kp.FRONT_PAWS), confident_mask)
        if (box_bottom_frac is not None and box_bottom_frac >= self.config.behind_box_bottom_min
                and rear_y is not None
                and (front_y is None or rear_y - front_y >= self.config.behind_rear_paw_lower)):
            return "from_behind"
        return None

    def _normalize_keypoints(self, keypoints: np.ndarray, bbox: Tuple) -> np.ndarray:
        """Normalize keypoints to 0-1 within bounding box"""
        x1, y1, x2, y2 = bbox
        w = max(x2 - x1, 1e-6)
        h = max(y2 - y1, 1e-6)

        norm = keypoints.copy()
        norm[:, 0] = (keypoints[:, 0] - x1) / w
        norm[:, 1] = (keypoints[:, 1] - y1) / h
        return norm

    def _classify_with_keypoints(self, norm_kpts: np.ndarray, aspect_ratio: float,
                                  confident_mask: np.ndarray) -> Tuple[str, float]:
        """Classify using keypoint positions + aspect ratio"""
        cfg = self.config

        # Get head position (average of nose, eyes, ears if confident)
        head_indices = list(_kp.HEAD)
        head_y = self._get_average_y(norm_kpts, head_indices, confident_mask)

        # Get front paw positions
        front_paw_indices = [self.LEFT_WRIST, self.RIGHT_WRIST]
        left_paw = norm_kpts[self.LEFT_WRIST] if confident_mask[self.LEFT_WRIST] else None
        right_paw = norm_kpts[self.RIGHT_WRIST] if confident_mask[self.RIGHT_WRIST] else None

        # Get body center (shoulders + hips)
        body_indices = [self.LEFT_SHOULDER, self.RIGHT_SHOULDER, self.LEFT_HIP, self.RIGHT_HIP]
        body_y = self._get_average_y(norm_kpts, body_indices, confident_mask)

        # Get back paw positions
        back_paw_y = self._get_average_y(norm_kpts, [self.LEFT_ANKLE, self.RIGHT_ANKLE], confident_mask)

        # Two measures of a raised rump, both in box heights, from the owner's
        # tagged frames of 2026-12-27 (tuning bursts only):
        #   rump_h     = tail base (12) above the rear paws   stand 0.57-0.66, sit 0.34-0.42
        #   back_level = tail base above the front elbows     stand 0.34-0.39, sit -0.01-0.09
        # The second one still works when the rear paws are hidden or misplaced.
        tail_y = norm_kpts[self.TAIL_BASE][1] if confident_mask[self.TAIL_BASE] else None
        front_elbow_y = self._get_average_y(norm_kpts, [self.LEFT_SHOULDER, self.RIGHT_SHOULDER], confident_mask)
        rump_h = (back_paw_y - tail_y) if (tail_y is not None and back_paw_y is not None) else None
        back_level = (front_elbow_y - tail_y) if (tail_y is not None and front_elbow_y is not None) else None
        rump_up = ((rump_h is not None and rump_h >= cfg.stand_rump_min_h)
                   or (back_level is not None and back_level >= cfg.stand_back_level_min))

        scores = {
            "sit": 0.0,
            "stand": 0.0,
            "lie": 0.0,
        }

        # --- SIT: tall box, head at the top, rump low but off the floor ---
        if cfg.sit_min_aspect <= aspect_ratio <= cfg.sit_max_aspect:
            scores["sit"] += 0.4
        if head_y is not None and head_y < cfg.sit_head_max_y:
            scores["sit"] += 0.3
        if not rump_up and rump_h is not None and rump_h >= cfg.sit_rump_min_h:
            scores["sit"] += 0.4

        # --- STAND: rump raised. Box shape says nothing about stand (tagged
        # standing frames ran from 0.79 to 1.22). ---
        if rump_up:
            scores["stand"] += 0.6
            if head_y is not None and head_y < cfg.stand_head_max_y:
                scores["stand"] += 0.2

        # --- LIE (kept strict): box wider than tall, rump not raised and not
        # seen sitting. Missing a lie is accepted; a wrong one is not. ---
        sit_rump = (not rump_up and rump_h is not None and rump_h >= cfg.sit_rump_min_h)
        if not rump_up and not sit_rump and aspect_ratio < cfg.lie_max_aspect:
            scores["lie"] += 0.55
            if head_y is not None and head_y > cfg.lie_head_min_y:
                scores["lie"] += 0.2

        # A raised rump (stand) in a clearly tall box (sit): the two signs
        # disagree, so the pose is not known.
        if rump_up and aspect_ratio >= cfg.sit_min_aspect:
            return UNCLEAR, 0.0

        # Find best match
        best_behavior = max(scores.keys(), key=lambda k: scores[k])
        best_score = scores[best_behavior]
        if best_score < cfg.min_evidence_score:
            return UNCLEAR, 0.0

        # Convert score to confidence (0.5-0.9 range)
        confidence = min(0.9, 0.5 + best_score * 0.4)

        return best_behavior, confidence

    def _classify_by_aspect(self, aspect_ratio: float) -> Tuple[str, float]:
        """
        Simple classification by aspect ratio only (height/width).

        Typical ranges for FRONT-FACING dogs (crowding robot for treats):
        - Lying (sphinx pose): aspect < 1.05 (wider than tall, front-facing can be nearly square)
        - Standing: aspect 1.05 - 1.15 (very narrow range — stand is ambiguous)
        - Sitting: aspect > 1.15 (taller than wide)
        """
        cfg = self.config

        if aspect_ratio < cfg.lie_max_aspect:
            # Clearly lying — low aspect
            conf = 0.80 if aspect_ratio < 0.75 else 0.70
            return "lie", conf
        elif aspect_ratio < 1.05:
            # Borderline lie/stand zone — favor lie (front-facing sphinx)
            return "lie", 0.60
        elif aspect_ratio >= cfg.sit_min_aspect:
            # Higher aspect = more confident it's sitting
            conf = 0.80 if aspect_ratio > 1.45 else 0.70
            return "sit", conf
        else:
            # Narrow middle range = standing (lower confidence)
            return "stand", 0.55

    def _get_average_y(self, norm_kpts: np.ndarray, indices: List[int],
                       confident_mask: np.ndarray) -> Optional[float]:
        """Get average Y position of specified keypoints"""
        valid_ys = []
        for idx in indices:
            if idx < len(norm_kpts) and idx < len(confident_mask) and confident_mask[idx]:
                valid_ys.append(norm_kpts[idx, 1])

        if valid_ys:
            return np.mean(valid_ys)
        return None

    def _check_spin(self, norm_kpts: np.ndarray, dog_id: str,
                    confident_mask: np.ndarray, bbox: Tuple[float, float, float, float] = None) -> Tuple[bool, float]:
        """
        Detect FAST spins (0.25 sec = 2-3 frames at 10fps).

        Key insight: During fast spin, keypoints are garbage (motion blur).
        But BBOX changes rapidly:
        - Aspect ratio swings (side->front->side = narrow->wide->narrow)
        - Center position moves

        We track FRAME-TO-FRAME DELTAS, not long-term statistics.
        High deltas in aspect + center over 3-5 frames = spin.
        """
        if bbox is None:
            return False, 0.0

        with self._lock:
            if dog_id not in self._handedness_history:
                self._handedness_history[dog_id] = deque(maxlen=15)

            history = self._handedness_history[dog_id]

            # Extract bbox metrics
            x1, y1, x2, y2 = bbox
            cx = (x1 + x2) / 2
            cy = (y1 + y2) / 2
            w = max(x2 - x1, 1)
            h = max(y2 - y1, 1)
            aspect = h / w

            # Store current frame
            import time
            history.append({
                'time': time.time(),
                'cx': cx,
                'cy': cy,
                'aspect': aspect,
                'w': w,
                'h': h
            })

            # Need at least 4 frames (catches 0.3-0.4 sec spins at 10fps)
            if len(history) < 4:
                return False, 0.0

            # Calculate RAPID CHANGES over recent frames
            recent = list(history)[-8:]  # Last 8 frames max

            # 1. Frame-to-frame aspect ratio changes (sum of absolute deltas)
            aspect_deltas = []
            for i in range(1, len(recent)):
                delta = abs(recent[i]['aspect'] - recent[i-1]['aspect'])
                aspect_deltas.append(delta)
            total_aspect_change = sum(aspect_deltas)
            max_aspect_delta = max(aspect_deltas) if aspect_deltas else 0

            # 2. Frame-to-frame center movement
            center_deltas = []
            for i in range(1, len(recent)):
                dx = abs(recent[i]['cx'] - recent[i-1]['cx'])
                dy = abs(recent[i]['cy'] - recent[i-1]['cy'])
                center_deltas.append(dx + dy)
            total_center_movement = sum(center_deltas)
            max_center_delta = max(center_deltas) if center_deltas else 0

            # 3. Aspect ratio range (min to max)
            aspects = [f['aspect'] for f in recent]
            aspect_range = max(aspects) - min(aspects)

            # 4. Width variation (dog appears wider when sideways during spin)
            widths = [f['w'] for f in recent]
            width_range = max(widths) - min(widths)

            # Calculate spin score based on rapid changes
            # LOWERED THRESHOLDS - fast spins at 10fps need sensitivity
            spin_score = 0.0

            # Large aspect ratio swings (side-to-front rotation)
            # RAISED thresholds — previous values triggered on lying dogs shifting
            if total_aspect_change > 0.35:
                spin_score += 0.25
            if total_aspect_change > 0.55:
                spin_score += 0.2
            if max_aspect_delta > 0.18:  # Single big change (was 0.12)
                spin_score += 0.15

            # Center movement (RAISED from 25/50)
            if total_center_movement > 40:
                spin_score += 0.2
            if total_center_movement > 80:
                spin_score += 0.15

            # Aspect range (spinning shows different profiles)
            if aspect_range > 0.25:
                spin_score += 0.2
            if aspect_range > 0.40:
                spin_score += 0.15

            # Width variation (spinning dog width changes)
            if width_range > 35:
                spin_score += 0.15

            # Log for debugging
            if spin_score > 0.25:
                logger.debug(f"Spin check: aspect_change={total_aspect_change:.2f}, "
                            f"center_move={total_center_movement:.0f}, "
                            f"aspect_range={aspect_range:.2f}, score={spin_score:.2f}")

            # Suppress spin if aspect ratio is consistently low (dog is lying down)
            # A spinning dog should have large aspect swings, not stable low aspect
            mean_aspect = np.mean(aspects) if aspects else 1.0
            if mean_aspect < 0.90 and aspect_range < 0.30:
                # Dog is lying flat — bbox changes are from shifting, not spinning
                if spin_score > 0.25:
                    logger.debug(f"Spin suppressed (lying dog): mean_aspect={mean_aspect:.2f}, "
                                f"aspect_range={aspect_range:.2f}, score={spin_score:.2f}")
                return False, 0.0

            # Require higher threshold to reduce false positives from natural movement
            if spin_score >= 0.55:
                confidence = min(0.80, 0.55 + spin_score * 0.3)
                # Clear history after detection
                history.clear()
                logger.debug(f"SPIN detected: aspect_change={total_aspect_change:.2f}, "
                            f"center_move={total_center_movement:.0f}, aspect_range={aspect_range:.2f}, "
                            f"width_range={width_range:.0f}, score={spin_score:.2f}")
                return True, confidence

        return False, 0.0

    def _calculate_orientation(self, norm_kpts: np.ndarray,
                               confident_mask: np.ndarray) -> Optional[float]:
        """Calculate body orientation angle from keypoints"""
        # Use shoulders or hips to calculate orientation
        left_shoulder = norm_kpts[self.LEFT_SHOULDER] if confident_mask[self.LEFT_SHOULDER] else None
        right_shoulder = norm_kpts[self.RIGHT_SHOULDER] if confident_mask[self.RIGHT_SHOULDER] else None

        if left_shoulder is not None and right_shoulder is not None:
            dx = right_shoulder[0] - left_shoulder[0]
            dy = right_shoulder[1] - left_shoulder[1]
            return np.degrees(np.arctan2(dy, dx))

        # Fallback to hips
        left_hip = norm_kpts[self.LEFT_HIP] if confident_mask[self.LEFT_HIP] else None
        right_hip = norm_kpts[self.RIGHT_HIP] if confident_mask[self.RIGHT_HIP] else None

        if left_hip is not None and right_hip is not None:
            dx = right_hip[0] - left_hip[0]
            dy = right_hip[1] - left_hip[1]
            return np.degrees(np.arctan2(dy, dx))

        return None

    def reset_history(self, dog_id: str = None):
        """Clear all spin detection history"""
        with self._lock:
            if dog_id:
                if dog_id in self._orientation_history:
                    self._orientation_history[dog_id].clear()
                if dog_id in self._handedness_history:
                    self._handedness_history[dog_id].clear()
                if dog_id in self._center_history:
                    self._center_history[dog_id].clear()
            else:
                self._orientation_history.clear()
                self._handedness_history.clear()
                self._center_history.clear()


# Singleton instance
_classifier_instance: Optional[GeometricClassifier] = None
_classifier_lock = threading.Lock()


def get_geometric_classifier(config: GeometricConfig = None) -> GeometricClassifier:
    """Get or create singleton GeometricClassifier instance"""
    global _classifier_instance

    if _classifier_instance is None:
        with _classifier_lock:
            if _classifier_instance is None:
                _classifier_instance = GeometricClassifier(config)

    return _classifier_instance
