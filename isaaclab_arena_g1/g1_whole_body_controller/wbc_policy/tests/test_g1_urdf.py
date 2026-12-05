# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Check waist FK alignment and preservation of the downloaded description."""

import numpy as np
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from scipy.spatial.transform import Rotation
from types import SimpleNamespace

import pytest

from isaaclab_arena_g1.g1_env.g1_urdf import get_g1_urdf_path


@pytest.fixture
def urdf_paths(tmp_path, monkeypatch):
    source = tmp_path / "g1_29dof_with_hand.urdf"
    source.write_text(
        '<robot name="g1"><!-- Preserve source metadata. -->'
        '<link name="torso"><visual><geometry><mesh filename="meshes/torso.STL"/>'
        "</geometry></visual></link>"
        '<joint name="waist_roll_joint"><origin xyz="-0.0039635 0 0.035" rpy="0 0 0"/>'
        '<axis xyz="1 0 0"/><limit lower="-0.52" upper="0.52"/></joint>'
        '<joint name="waist_pitch_joint"><origin xyz="0 0 0.019" rpy="0 0 0"/>'
        '<axis xyz="0 1 0"/></joint>'
        '<joint name="left_shoulder_pitch_joint"><origin xyz="0.0039563 0.10022 0.23778" '
        'rpy="0.27931 0.000054949 -0.00019159"/></joint>'
        '<joint name="right_shoulder_pitch_joint"><origin xyz="0.0039563 -0.10021 0.23778" '
        'rpy="-0.27931 0.000054949 0.00019159"/></joint></robot>'
    )
    monkeypatch.setitem(
        sys.modules,
        "isaaclab.utils.assets",
        SimpleNamespace(ISAACLAB_NUCLEUS_DIR="unused", retrieve_file_path=lambda *args, **kwargs: str(source)),
    )
    get_g1_urdf_path.cache_clear()
    yield source, Path(get_g1_urdf_path())
    get_g1_urdf_path.cache_clear()


@pytest.mark.parametrize("roll,pitch", [(0, 0), (0.5, 0), (0, 0.5), (-0.4, 0.3)])
def test_waist_fk_matches_deployment(urdf_paths, roll, pitch):
    _, corrected = urdf_paths
    root = ET.parse(corrected).getroot()

    def origin(name):
        return np.fromstring(root.find(f"./joint[@name='{name}']/origin").get("xyz"), sep=" ")

    rotate_roll = Rotation.from_rotvec([roll, 0, 0]).as_matrix()
    rotate_pitch = Rotation.from_rotvec([0, pitch, 0]).as_matrix()
    for side, lateral in (("left", 0.10022), ("right", -0.10021)):
        actual = origin("waist_roll_joint") + rotate_roll @ (
            origin("waist_pitch_joint") + rotate_pitch @ origin(f"{side}_shoulder_pitch_joint")
        )
        # Independently measured deployment/USD shoulder geometry, in the pelvis frame.
        expected = np.array([-0.0039635, 0, 0.044]) + rotate_roll @ rotate_pitch @ np.array(
            [0.0039563, lateral, 0.24778]
        )
        np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0)


def test_only_four_origin_heights_change(urdf_paths):
    source, corrected = urdf_paths
    assert source.parent == corrected.parent  # Relative mesh references retain their anchor.
    assert Path(get_g1_urdf_path()) == corrected
    before = ET.parse(source, parser=ET.XMLParser(target=ET.TreeBuilder(insert_comments=True)))
    after = ET.parse(corrected, parser=ET.XMLParser(target=ET.TreeBuilder(insert_comments=True)))
    changes = 0
    for original, updated in zip(before.iter(), after.iter(), strict=True):
        assert original.tag == updated.tag
        if original.attrib != updated.attrib:
            assert original.tag == "origin"
            old_xyz = original.get("xyz").split()
            new_xyz = updated.get("xyz").split()
            assert old_xyz[:2] == new_xyz[:2] and old_xyz[2] != new_xyz[2]
            updated.set("xyz", original.get("xyz"))
            changes += 1
    assert changes == 4
    assert ET.tostring(before.getroot()) == ET.tostring(after.getroot())
    assert "0 0 0.019" in source.read_text()  # The downloaded source is never patched in place.
