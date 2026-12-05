# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Shared G1 IK description aligned with the simulation USD and deployment waist geometry."""

import os
import tempfile
import xml.etree.ElementTree as ET
from functools import cache
from pathlib import Path


@cache
def get_g1_urdf_path() -> str:
    """Return a local waist-aligned IK URDF, retaining the downloaded model's relative mesh paths."""
    from isaaclab.utils.assets import ISAACLAB_NUCLEUS_DIR, retrieve_file_path

    source = Path(
        retrieve_file_path(
            f"{ISAACLAB_NUCLEUS_DIR}/Arena/wbc_policy/robot_model/g1/g1_29dof_with_hand.urdf",
            force_download=False,
        )
    )
    tree = ET.parse(source, parser=ET.XMLParser(target=ET.TreeBuilder(insert_comments=True)))
    # The published IK URDF has older offsets that only cancel when waist roll/pitch are zero.
    # Match the USD and real robot while preserving all other model parameters.
    for joint_name, height in (
        ("waist_roll_joint", "0.044"),
        ("waist_pitch_joint", "0"),
        ("left_shoulder_pitch_joint", "0.24778"),
        ("right_shoulder_pitch_joint", "0.24778"),
    ):
        origin = tree.find(f"./joint[@name='{joint_name}']/origin")
        assert origin is not None, f"Missing G1 joint origin: {joint_name}"
        xyz = origin.attrib["xyz"].split()
        xyz[2] = height
        origin.set("xyz", " ".join(xyz))

    corrected = source.with_name("g1_29dof_with_hand_waist_aligned.urdf")
    # Publish atomically because concurrent simulation workers share the asset cache.
    with tempfile.NamedTemporaryFile(dir=source.parent, suffix=".urdf", delete=False) as temporary:
        tree.write(temporary, encoding="utf-8")
    os.replace(temporary.name, corrected)
    return str(corrected)
