"""Viewer-loop regressions without requiring a desktop or training artifacts."""

import contextlib
import importlib.util
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import mujoco
import mujoco.viewer
import numpy as np


spec = importlib.util.spec_from_file_location(
    "hand_view", Path(__file__).resolve().parents[1] / "view.py"
)
view = importlib.util.module_from_spec(spec)
spec.loader.exec_module(view)


class FakeViewer:
    def __init__(self, callback, events, frames):
        self.callback = callback
        self.events = events
        self.frames = frames
        self.frame = 0
        self.opt = mujoco.MjvOption()
        self.cam = mujoco.MjvCamera()
        self.perturb = mujoco.MjvPerturb()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def lock(self):
        return contextlib.nullcontext()

    def is_running(self):
        return self.frame < self.frames

    def sync(self):
        if self.frame in self.events:
            self.callback(self.events[self.frame])
        self.frame += 1


class ViewControlsTest(unittest.TestCase):
    def setUp(self):
        self.model = mujoco.MjModel.from_xml_string('''
        <mujoco><option gravity="0 0 0" timestep="0.01"/>
        <worldbody><body name="cube"><freejoint/>
        <geom type="box" size=".02 .02 .02"/></body></worldbody></mujoco>
        ''')
        self.data = mujoco.MjData(self.model)
        mujoco.mj_forward(self.model, self.data)

    def run_loop(self, events=None, static=False, perturb=False):
        def launch(*args, key_callback, **kwargs):
            viewer = FakeViewer(key_callback, events or {}, 6)
            if perturb:
                viewer.perturb.select = 1
                viewer.perturb.active = mujoco.mjtPertBit.mjPERT_TRANSLATE
                viewer.perturb.refpos[:] = [.1, .2, .3]
                viewer.perturb.refquat[:] = [1, 0, 0, 0]
            return viewer

        with patch.object(mujoco.viewer, "launch_passive", side_effect=launch), \
                patch.object(view.time, "sleep"):
            view._launch_viewer(self.model, self.data, "visual", "free", False,
                                static=static)

    def test_default_steps(self):
        self.run_loop()
        self.assertAlmostEqual(self.data.time, .06)

    def test_space_pauses_and_resumes(self):
        self.run_loop({1: ord(" "), 4: ord(" ")})
        self.assertAlmostEqual(self.data.time, .03)

    def test_static_can_resume(self):
        self.run_loop({3: ord(" ")}, static=True)
        self.assertAlmostEqual(self.data.time, .03)

    def test_paused_drag_moves_object_without_stepping(self):
        self.run_loop(static=True, perturb=True)
        self.assertEqual(self.data.time, 0)
        np.testing.assert_allclose(self.data.qpos[:3], [.1, .2, .3])

    def test_other_keys_do_not_pause(self):
        self.run_loop({1: ord("2"), 3: ord("3")})
        self.assertAlmostEqual(self.data.time, .06)


class PublishedInputsTest(unittest.TestCase):
    def test_local_inputs_take_priority(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/"input"
            path.write_bytes(b"local")
            self.assertEqual(view._resolve_fine_inputs(path,path,Path(directory)),(path,path))

    def test_release_pair_and_hash_validation(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);release=root/"release";release.mkdir()
            files={}
            for name in ("model.xml","reference.npz"):
                (release/name).write_bytes(name.encode())
                files[name]={"sha256":hashlib.sha256(name.encode()).hexdigest()}
            manifest=dict(inventory=dict(evaluations=[dict(group="cube_S04",inputs=dict(model="m",reference="r"))]),
                          portable_scenes=dict(m=dict(file="model.xml")),blobs=dict(r="reference.npz"),files=files)
            (release/"manifest.json").write_text(json.dumps(manifest))
            result=view._resolve_fine_inputs(root/"missing.xml",root/"missing.npz",root)
            self.assertEqual(result,(release/"model.xml",release/"reference.npz"))
            (release/"reference.npz").write_bytes(b"modified")
            with self.assertRaisesRegex(ValueError,"hash mismatch"):
                view._resolve_fine_inputs(root/"missing.xml",root/"missing.npz",root)


if __name__ == "__main__":
    unittest.main()
