"""Offline checks using synthetic data. No models, matches or downloads required."""

import argparse
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import sportsvision
from training.prepare import normalise, prepare
from vision.ball_tracking import follow
from vision.ball_detection import detect, suppress
from vision.field import filter_ball, on_field
from vision.video import frames, inspect_video


class Tracking(unittest.TestCase):
    def test_short_gap_and_cut(self):
        rows = []
        for x in [100, None, 110]:
            items = [] if x is None else [[x, 130, 8, 8, 0.9]]
            rows.append(dict(both=items, delta=0, height=720, width=1280))
        self.assertEqual(follow(rows, 25)[1][:2], (105, 130))
        rows[2]["delta"] = 0.4
        self.assertIsNone(follow(rows, 25)[1])

    def test_sideline_and_flag(self):
        bounds = [(50, 300)] * 32
        self.assertFalse(on_field([100, 310, 130, 380], bounds, 800))
        self.assertTrue(on_field([100, 210, 130, 280], bounds, 800))
        flag = [120, 354, 10, 10, 0.9]
        self.assertEqual(filter_ball([flag], [], [[100, 310, 130, 380]]), [])

    def test_letterbox(self):
        class Net:
            def get_inputs(self):
                return [argparse.Namespace(shape=[1, 3, 640, 640], name="images")]

            def run(self, outputs, feed):
                assert feed["images"].shape == (1, 3, 640, 640)
                return [np.array([320, 320, 10, 10, 0.8]).reshape(1, 5, 1)]

        found = detect(Net(), np.zeros((360, 640, 3), np.uint8), 15, 10)
        self.assertEqual(suppress(found + found), [[335, 190, 10, 10, 0.8]])

    def test_label_conversion(self):
        box = dict(x=45, y=20, w=10, h=10)
        self.assertEqual(
            normalise(box, 100, 50), "0 0.50000000 0.50000000 0.10000000 0.20000000"
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for i, split in enumerate(["train", "valid"]):
                folder = root / split / f"SNGS-{i}"
                (folder / "img1").mkdir(parents=True)
                (folder / "img1/1.jpg").touch()
                doc = dict(
                    info={},
                    categories=[dict(name="ball", id=4)],
                    images=[
                        dict(
                            image_id="8",
                            file_name="1.jpg",
                            width=100,
                            height=50,
                            is_labeled=True,
                        )
                    ],
                    annotations=[dict(image_id="8", category_id=4, bbox_image=box)],
                )
                (folder / "Labels-GameState.json").write_text(json.dumps(doc))
            self.assertTrue(prepare(root, root / "prepared", 1).exists())

    def test_video_only(self):
        def stub(module, config, work):
            people = dict(
                people=[[1, [36, 22, 56, 80]]], delta=0, height=180, width=320
            )
            if module == "person_tracking":
                (work / "people.json").write_text(json.dumps([people] * 10))
            else:
                (work / "ball.json").write_text(
                    json.dumps([[[125, 95, 7, 7, 0.9]]] * 10)
                )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            video = root / "original clip.mp4"
            writer = cv2.VideoWriter(
                str(video), cv2.VideoWriter_fourcc(*"mp4v"), 25, (320, 180)
            )
            for i in range(10):
                writer.write(np.full((180, 320, 3), (32, 140, 50), np.uint8))
            writer.release()
            before = video.read_bytes()
            output = root / "outputs" / "tracked.mp4"
            args = argparse.Namespace(
                seconds=None, person=None, ball=None, cpu=True, generic=True, ids=True
            )
            with patch.object(sportsvision, "worker", stub):
                sportsvision.analyse(args, video, output)
            self.assertEqual(list(output.parent.iterdir()), [output])
            self.assertEqual(video.read_bytes(), before)
            self.assertEqual(len(list(frames(output))), 10)
            self.assertEqual(inspect_video(output), (320, 180, 25))


if __name__ == "__main__":
    unittest.main()
