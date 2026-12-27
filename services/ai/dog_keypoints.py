#!/usr/bin/env python3
"""
services/ai/dog_keypoints.py - the 24 keypoints dogpose_14 outputs, in order.

dogpose_14 was trained on the Stanford-dogs pose layout (the Ultralytics
dog-pose order). Verified on the robot 2026-12-27 by drawing the model's
keypoints on saved Coach frames: 16 sits on the nose, 17 on the chin, 18/19
on the ear tips, 12/13 on the tail, 0 and 6 on the front paws.

Until then the code assumed a human-style order (0 = nose, 5-10 front legs,
11-16 back legs, 17 = tail base, 20-23 = neck / withers / spine / rump), so
the geometric rules read two legs as "the head". This file is the one place
the order is written down; import the names, never write a bare index.
"""

FRONT_LEFT_PAW, FRONT_LEFT_KNEE, FRONT_LEFT_ELBOW = 0, 1, 2
REAR_LEFT_PAW, REAR_LEFT_KNEE, REAR_LEFT_ELBOW = 3, 4, 5
FRONT_RIGHT_PAW, FRONT_RIGHT_KNEE, FRONT_RIGHT_ELBOW = 6, 7, 8
REAR_RIGHT_PAW, REAR_RIGHT_KNEE, REAR_RIGHT_ELBOW = 9, 10, 11
TAIL_START, TAIL_END = 12, 13
LEFT_EAR_BASE, RIGHT_EAR_BASE = 14, 15
NOSE, CHIN = 16, 17
LEFT_EAR_TIP, RIGHT_EAR_TIP = 18, 19
LEFT_EYE, RIGHT_EYE = 20, 21
WITHERS, THROAT = 22, 23

NUM_KEYPOINTS = 24

KEYPOINT_NAMES = {
    0: 'front_left_paw', 1: 'front_left_knee', 2: 'front_left_elbow',
    3: 'rear_left_paw', 4: 'rear_left_knee', 5: 'rear_left_elbow',
    6: 'front_right_paw', 7: 'front_right_knee', 8: 'front_right_elbow',
    9: 'rear_right_paw', 10: 'rear_right_knee', 11: 'rear_right_elbow',
    12: 'tail_start', 13: 'tail_end',
    14: 'left_ear_base', 15: 'right_ear_base',
    16: 'nose', 17: 'chin',
    18: 'left_ear_tip', 19: 'right_ear_tip',
    20: 'left_eye', 21: 'right_eye',
    22: 'withers', 23: 'throat',
}

# Points 20-23 (eyes, withers, throat) exist in the layout but dogpose_14
# never outputs them: on 462 saved frames of 2026-12-27 their confidence was
# at most 0.11 (median 0.02). Do not build a rule on them.
NEVER_SEEN = (LEFT_EYE, RIGHT_EYE, WITHERS, THROAT)

HEAD = (NOSE, CHIN, LEFT_EAR_BASE, RIGHT_EAR_BASE, LEFT_EAR_TIP, RIGHT_EAR_TIP)
FACE = (NOSE, CHIN)
FRONT_PAWS = (FRONT_LEFT_PAW, FRONT_RIGHT_PAW)
REAR_PAWS = (REAR_LEFT_PAW, REAR_RIGHT_PAW)
FRONT_ELBOWS = (FRONT_LEFT_ELBOW, FRONT_RIGHT_ELBOW)      # top of the front legs (shoulder end)
REAR_ELBOWS = (REAR_LEFT_ELBOW, REAR_RIGHT_ELBOW)         # top of the rear legs (hip end)
LEGS = tuple(range(0, 12))
# Any of these visible = the rear of the dog is in view
REAR_POINTS = (REAR_LEFT_PAW, REAR_LEFT_KNEE, REAR_LEFT_ELBOW, REAR_RIGHT_PAW, REAR_RIGHT_KNEE, REAR_RIGHT_ELBOW, TAIL_START)

# Leg segments (paw-knee, knee-elbow), for limb-length checks
LIMB_PAIRS = [
    (FRONT_LEFT_PAW, FRONT_LEFT_KNEE), (FRONT_LEFT_KNEE, FRONT_LEFT_ELBOW),
    (FRONT_RIGHT_PAW, FRONT_RIGHT_KNEE), (FRONT_RIGHT_KNEE, FRONT_RIGHT_ELBOW),
    (REAR_LEFT_PAW, REAR_LEFT_KNEE), (REAR_LEFT_KNEE, REAR_LEFT_ELBOW),
    (REAR_RIGHT_PAW, REAR_RIGHT_KNEE), (REAR_RIGHT_KNEE, REAR_RIGHT_ELBOW),
]

# Lines for the video overlay
SKELETON_CONNECTIONS = LIMB_PAIRS + [
    (NOSE, CHIN), (NOSE, LEFT_EYE), (NOSE, RIGHT_EYE),
    (LEFT_EYE, LEFT_EAR_BASE), (RIGHT_EYE, RIGHT_EAR_BASE),
    (LEFT_EAR_BASE, LEFT_EAR_TIP), (RIGHT_EAR_BASE, RIGHT_EAR_TIP),
    (THROAT, WITHERS), (WITHERS, TAIL_START), (TAIL_START, TAIL_END),
    (WITHERS, FRONT_LEFT_ELBOW), (WITHERS, FRONT_RIGHT_ELBOW),
    (TAIL_START, REAR_LEFT_ELBOW), (TAIL_START, REAR_RIGHT_ELBOW),
]
