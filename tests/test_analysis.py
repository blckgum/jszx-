# -*- coding: utf-8 -*-
"""分析模块 (标定、测速、冲突预测与 TTC 评估) 单元测试。"""

import math
import json
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

from analysis.calibration import RoadCalibrator
from analysis.conflict import ConflictAnalyzer, ConflictAssessment, RiskLevel
from analysis.events import ConflictEventTracker
from analysis.policy import object_policy
from analysis.speed import SpeedEstimator, SpeedReading, TrackMotionTracker
from analysis.visualization import EnhancedConflictVisualizer


class TestRoadCalibrator(unittest.TestCase):
    def setUp(self):
        # 模拟一个 6m 宽、20m 长的校园道路在相机视场中的透视梯形
        self.image_points = [
            (200.0, 100.0),  # 左上
            (600.0, 100.0),  # 右上
            (750.0, 500.0),  # 右下
            (50.0, 500.0),   # 左下
        ]
        self.width_m = 6.0
        self.length_m = 20.0
        self.calibrator = RoadCalibrator(
            image_points=self.image_points,
            width_m=self.width_m,
            length_m=self.length_m,
            name="test_road",
        )

    def test_invalid_parameters_raise(self):
        with self.assertRaises(ValueError):
            RoadCalibrator(self.image_points[:3], 6.0, 20.0)
        with self.assertRaises(ValueError):
            RoadCalibrator(self.image_points, -1.0, 20.0)
        with self.assertRaises(ValueError):
            RoadCalibrator(self.image_points, 6.0, 0.0)
        for bad_dim in (float("nan"), float("inf"), True):
            with self.assertRaises(ValueError):
                RoadCalibrator(self.image_points, bad_dim, 20.0)
            with self.assertRaises(ValueError):
                RoadCalibrator(self.image_points, 6.0, bad_dim)
        with self.assertRaises(ValueError):
            RoadCalibrator([(float("nan"), 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)], 6.0, 20.0)
        with self.assertRaises(ValueError):
            RoadCalibrator([(0.0,), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)], 6.0, 20.0)
        with self.assertRaises(ValueError):
            RoadCalibrator(self.image_points, 6.0, 20.0, synthetic="false")

    def test_malformed_yaml_and_interactive_calibrator_contracts(self):
        import cv2
        from analysis.interactive_calibrator import main as calib_main, run_interactive_calibration

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            for idx, content in enumerate(("not: [valid", "just_a_string\n", "width_m: 6.0\n")):
                bad_yaml = root / f"bad_{idx}.yaml"
                bad_yaml.write_text(content, encoding="utf-8")
                with self.assertRaises(ValueError):
                    RoadCalibrator.from_yaml(bad_yaml)

            # 损坏图片文件在标定入口即被拦截，不会等到交互复制帧时崩溃
            bad_img = root / "broken.jpg"
            bad_img.write_bytes(b"not-an-image")
            with self.assertRaises(RuntimeError):
                run_interactive_calibration(
                    bad_img, 6.0, 15.0, output_path=root / "out.yaml",
                    predefined_points=self.image_points,
                )

            # 中文目录与文件名下的图片可正常解码并生成实测标定 YAML
            cn_dir = root / "校园实测路段"
            cn_dir.mkdir(parents=True, exist_ok=True)
            cn_img = cn_dir / "路面首帧.png"
            ok, encoded = cv2.imencode(".png", np.zeros((600, 800, 3), dtype=np.uint8))
            self.assertTrue(ok)
            encoded.tofile(str(cn_img))
            out_yaml = cn_dir / "calib.yaml"
            pts_arg = ",".join(f"{u},{v}" for u, v in self.image_points)
            self.assertEqual(
                calib_main([
                    "--source", str(cn_img),
                    "--width", "6.0",
                    "--length", "20.0",
                    "--points", pts_arg,
                    "--output", str(out_yaml),
                ]),
                0,
            )
            loaded = RoadCalibrator.from_yaml(out_yaml)
            self.assertFalse(loaded.synthetic)
            self.assertEqual(loaded.width_m, 6.0)

            for bad_args in (
                ["--source", str(cn_img), "--width", "0"],
                ["--source", str(cn_img), "--length", "nan"],
                ["--source", str(cn_img), "--points", "1,2,3"],
                ["--source", str(cn_img), "--points", "1,2,3,4,5,6,7,nan"],
            ):
                with self.assertRaises(SystemExit):
                    calib_main(bad_args)

    def test_corner_projection_accuracy(self):
        # 4 个角点经变换后应严格对应 (0,0), (6,0), (6,20), (0,20)
        expected_ground = [
            (0.0, 0.0),
            (6.0, 0.0),
            (6.0, 20.0),
            (0.0, 20.0),
        ]
        for img_pt, exp_gd in zip(self.image_points, expected_ground):
            gx, gy = self.calibrator.pixel_to_ground(img_pt[0], img_pt[1])
            self.assertAlmostEqual(gx, exp_gd[0], delta=1e-3)
            self.assertAlmostEqual(gy, exp_gd[1], delta=1e-3)

    def test_round_trip_invertibility(self):
        # 任意图像点转地面后再转回图像，误差极小
        test_u, test_v = 400.0, 300.0
        gx, gy = self.calibrator.pixel_to_ground(test_u, test_v)
        u_rec, v_rec = self.calibrator.ground_to_pixel(gx, gy)
        self.assertAlmostEqual(test_u, u_rec, delta=1e-3)
        self.assertAlmostEqual(test_v, v_rec, delta=1e-3)

    def test_yaml_persistence(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            yaml_path = Path(tmpdir).resolve() / "test_calib.yaml"
            self.calibrator.to_yaml(yaml_path)
            self.assertTrue(yaml_path.exists())

            loaded = RoadCalibrator.from_yaml(yaml_path)
            self.assertEqual(loaded.name, "test_road")
            self.assertEqual(loaded.width_m, 6.0)
            self.assertEqual(loaded.length_m, 20.0)
            self.assertEqual(len(loaded.image_points), 4)

            # 验证复原的矩阵映射一致性
            gx1, gy1 = self.calibrator.pixel_to_ground(300, 200)
            gx2, gy2 = loaded.pixel_to_ground(300, 200)
            self.assertAlmostEqual(gx1, gx2, places=4)
            self.assertAlmostEqual(gy1, gy2, places=4)

    def test_synthetic_field_must_be_real_bool(self):
        # 字符串 "false"/数值 0 不得经 bool() 被静默吞并：非真布尔直接拒绝
        for bad_value in ('"false"', "0", '"yes"'):
            with self.subTest(bad_value=bad_value):
                with tempfile.TemporaryDirectory() as tmpdir:
                    yaml_path = Path(tmpdir) / "calib.yaml"
                    yaml_path.write_text(
                        "name: t\n"
                        f"synthetic: {bad_value}\n"
                        "width_m: 6.0\nlength_m: 15.0\n"
                        "image_points: [[0,0],[1,0],[1,1],[0,1]]\n",
                        encoding="utf-8",
                    )
                    with self.assertRaises(ValueError):
                        RoadCalibrator.from_yaml(yaml_path)

    def test_missing_synthetic_field_warns_and_loads_as_real(self):
        # 旧版文件无溯源字段：无法区分实测/占位，按实测加载但警告重新标定
        with tempfile.TemporaryDirectory() as tmpdir:
            yaml_path = Path(tmpdir) / "calib.yaml"
            yaml_path.write_text(
                "name: old\n"
                "width_m: 6.0\nlength_m: 15.0\n"
                "image_points: [[0,0],[200,0],[200,100],[0,100]]\n",
                encoding="utf-8",
            )
            with self.assertWarns(UserWarning):
                loaded = RoadCalibrator.from_yaml(yaml_path)
            self.assertFalse(loaded.synthetic)

    def test_parking_zones_and_independent_check_points(self):
        import cv2
        from analysis.interactive_calibrator import main as calib_main

        # 仿射矩形映射便于解析验证独立检查点
        rect = RoadCalibrator(
            [(0.0, 0.0), (600.0, 0.0), (600.0, 1000.0), (0.0, 1000.0)],
            width_m=6.0,
            length_m=10.0,
            name="parking_check_road",
        )
        added = rect.add_parking_zone_pixels([(0.0, 200.0), (150.0, 200.0), (150.0, 800.0), (0.0, 800.0)])
        self.assertEqual(len(added), 4)
        self.assertTrue(rect.is_in_parking_zone(0.8, 5.0))
        self.assertTrue(rect.is_in_parking_zone(0.0, 2.0))
        self.assertFalse(rect.is_in_parking_zone(3.0, 5.0))

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            yaml_path = root / "calib_parking.yaml"
            rect.to_yaml(yaml_path)
            reloaded = RoadCalibrator.from_yaml(yaml_path)
            self.assertEqual(len(reloaded.parking_zones), 1)
            self.assertTrue(reloaded.is_in_parking_zone(0.8, 5.0))
            self.assertFalse(reloaded.is_in_parking_zone(3.0, 5.0))

            report = reloaded.evaluate_check_points(
                [(300.0, 500.0), (150.0, 250.0)],
                [(3.0, 5.0), (1.5, 2.5)],
            )
            self.assertEqual(report["count"], 2)
            self.assertAlmostEqual(report["rmse_m"], 0.0, delta=1e-4)
            self.assertAlmostEqual(report["max_error_m"], 0.0, delta=1e-4)

            # 禁止拿标定角点本身充当独立检查点或传入重复点
            with self.assertRaises(ValueError):
                reloaded.evaluate_check_points([(0.0, 0.0)], [(0.0, 0.0)])
            with self.assertRaises(ValueError):
                reloaded.evaluate_check_points([(300.0, 500.0), (300.0, 500.0)], [(3.0, 5.0), (3.0, 5.0)])

            img_path = root / "road.png"
            ok, encoded = cv2.imencode(".png", np.zeros((1050, 650, 3), dtype=np.uint8))
            self.assertTrue(ok)
            encoded.tofile(str(img_path))
            val_json = root / "validation.json"
            self.assertEqual(
                calib_main([
                    "--source", str(img_path),
                    "--width", "6.0",
                    "--length", "10.0",
                    "--points", "0,0,600,0,600,1000,0,1000",
                    "--check-image-points", "300,500,450,750",
                    "--check-ground-points", "3.0,5.0,4.5,7.5",
                    "--validation-output", str(val_json),
                    "--output", str(root / "cli_calib.yaml"),
                ]),
                0,
            )
            val_report = json.loads(val_json.read_text(encoding="utf-8"))
            self.assertEqual(val_report["count"], 2)
            self.assertAlmostEqual(val_report["rmse_m"], 0.0, delta=1e-4)


class TestSpeedEstimator(unittest.TestCase):
    def test_object_kind_policy_is_preserved(self):
        estimator = SpeedEstimator()
        bicycle = estimator.update(1, "vehicle", 0.0, 3.0, 0.0, object_kind="bicycle")
        self.assertEqual(bicycle.object_kind, "bicycle")
        self.assertEqual(object_policy("person", "pedestrian").kind, "pedestrian")
        self.assertEqual(object_policy("unknown", "vehicle").kind, "motor_vehicle")
        self.assertEqual(object_policy("bus", "vehicle").safe_radius_veh_m, 2.8)

    def test_warmup_requires_sufficient_points(self):
        tracker = TrackMotionTracker(track_id=1, category="vehicle")
        r1 = tracker.update(timestamp_s=0.0, x_m=3.0, y_m=0.0)
        self.assertFalse(r1.is_reliable)
        self.assertEqual(r1.speed_kmh, 0.0)

        r2 = tracker.update(timestamp_s=0.1, x_m=3.0, y_m=0.5)
        self.assertFalse(r2.is_reliable)

    def test_constant_speed_measurement(self):
        estimator = SpeedEstimator(speed_limit_kmh=30.0, window_size=5)
        # 车辆以 5 m/s (18 km/h) 沿 Y 轴前进，dt = 0.1s, dy = 0.5m
        readings = []
        for i in range(15):
            t = i * 0.1
            y = i * 0.5
            r = estimator.update(track_id=1, category="vehicle", timestamp_s=t, x_m=3.0, y_m=y)
            readings.append(r)

        final = readings[-1]
        self.assertTrue(final.is_reliable)
        # EMA 滤波后车速应稳定收敛在 ~18 km/h (5 m/s)
        self.assertAlmostEqual(final.speed_ms, 5.0, delta=0.5)
        self.assertAlmostEqual(final.speed_kmh, 18.0, delta=1.8)
        self.assertFalse(final.is_speeding)

    def test_speeding_detection_over_30kmh(self):
        estimator = SpeedEstimator(speed_limit_kmh=30.0)
        # 车辆以 10 m/s (36 km/h) 高速行驶，超越 30 km/h 限速
        final = None
        for i in range(12):
            t = i * 0.1
            y = i * 1.0  # 1.0m 每 0.1s = 10 m/s
            final = estimator.update(track_id=2, category="vehicle", timestamp_s=t, x_m=3.0, y_m=y)

        self.assertIsNotNone(final)
        self.assertTrue(final.is_reliable)
        self.assertTrue(final.is_speeding)
        self.assertGreater(final.speed_kmh, 30.0)

    def test_pedestrian_jitter_suppression(self):
        estimator = SpeedEstimator()
        # 行人原地微动 (0.1 m/s = 0.36 km/h < 0.8 km/h 截断)
        final = None
        for i in range(10):
            t = i * 0.1
            y = (i % 2) * 0.01
            final = estimator.update(track_id=3, category="pedestrian", timestamp_s=t, x_m=1.0, y_m=y)

        self.assertIsNotNone(final)
        self.assertEqual(final.speed_kmh, 0.0)

    def test_prune_stale_tracks(self):
        estimator = SpeedEstimator()
        estimator.update(1, "vehicle", 0.0, 0.0, 0.0)
        estimator.update(2, "pedestrian", 0.0, 1.0, 1.0)
        self.assertEqual(len(estimator.tracks), 2)

        estimator.prune_stale_tracks({2})
        self.assertEqual(set(estimator.tracks.keys()), {2})

    def test_nan_coordinate_does_not_poison_filter(self):
        # 地平线退化投影返回 NaN；该观测不得进入历史污染差分与 EMA
        estimator = SpeedEstimator()
        for i in range(4):
            estimator.update(1, "vehicle", i * 0.1, 3.0, i * 0.5)

        r_nan = estimator.update(1, "vehicle", 0.4, float("nan"), float("nan"))
        self.assertFalse(r_nan.is_reliable)
        # 无效观测回填最后有效位置而非暴露 NaN
        self.assertEqual((r_nan.x_m, r_nan.y_m), (3.0, 1.5))

        final = None
        for i in range(5, 14):
            final = estimator.update(1, "vehicle", i * 0.1, 3.0, i * 0.5)

        self.assertTrue(math.isfinite(final.speed_kmh))
        self.assertAlmostEqual(final.speed_ms, 5.0, delta=0.5)

    def test_nan_timestamp_rejected_without_corruption(self):
        estimator = SpeedEstimator()
        estimator.update(1, "vehicle", 0.0, 3.0, 0.0)
        estimator.update(1, "vehicle", 0.1, 3.0, 0.5)
        r = estimator.update(1, "vehicle", float("nan"), 3.0, 1.0)
        self.assertFalse(r.is_reliable)
        self.assertEqual(len(estimator.tracks[1].history), 2)

    def test_stationary_streak_requires_sustained_low_speed(self):
        # 真实滤波器路径：静止目标需连续 parked-frames 帧后才标记 is_stationary
        estimator = SpeedEstimator(stationary_min_frames=5)
        readings = [
            estimator.update(1, "vehicle", i * 0.1, 3.0, 5.0) for i in range(10)
        ]
        self.assertFalse(readings[5].is_stationary)   # 尚未连续 5 帧
        self.assertTrue(readings[-1].is_stationary)

    def test_slow_crawling_vehicle_never_marked_stationary(self):
        # 0.4 m/s 蠕行车辆：速度超过静止阈值，永不被豁免
        estimator = SpeedEstimator(stationary_min_frames=5)
        final = None
        for i in range(12):
            final = estimator.update(1, "vehicle", i * 0.1, 3.0, i * 0.04)
        self.assertTrue(final.is_reliable)
        self.assertFalse(final.is_stationary)
        self.assertGreater(final.speed_ms, 0.1)

    def test_crawl_below_micro_clamp_not_stationary(self):
        # 0.2 m/s (0.72 km/h) 与 0.27 m/s (0.97 km/h)：标量被微动截断为 0，
        # 但未截断平滑幅值仍超静止阈值，绝不能标记为"泊车"
        for ms_per_frame, label in ((0.02, "0.2 m/s"), (0.027, "0.27 m/s")):
            with self.subTest(label=label):
                est = SpeedEstimator(stationary_min_frames=5)
                final = None
                for i in range(15):
                    final = est.update(1, "vehicle", i * 0.1, 3.0, i * ms_per_frame)
                self.assertTrue(final.is_reliable)
                self.assertFalse(final.is_stationary)

    def test_sub_threshold_drift_becomes_stationary(self):
        # 0.05 m/s 平滑幅值低于 0.1 m/s 阈值，连续帧后判定静止
        est = SpeedEstimator(stationary_min_frames=5)
        final = None
        for i in range(12):
            final = est.update(1, "vehicle", i * 0.1, 3.0, i * 0.005)
        self.assertTrue(final.is_stationary)

    def test_nan_estimator_params_rejected(self):
        with self.assertRaises(ValueError):
            SpeedEstimator(speed_limit_kmh=float("nan"))
        with self.assertRaises(ValueError):
            SpeedEstimator(ema_alpha=float("nan"))
        with self.assertRaises(ValueError):
            SpeedEstimator(stationary_speed_ms=float("inf"))
        with self.assertRaises(ValueError):
            TrackMotionTracker(1, "vehicle", speed_limit_kmh=float("nan"))

    def test_category_hysteresis_suppresses_flicker(self):
        est = SpeedEstimator(category_confirm_frames=3)
        est.update(1, "pedestrian", 0.0, 0.0, 0.0)
        est.update(1, "vehicle", 0.1, 0.0, 0.1)
        est.update(1, "pedestrian", 0.2, 0.0, 0.2)   # 抵消 pending
        est.update(1, "vehicle", 0.3, 0.0, 0.3)      # pending 1
        self.assertEqual(est.tracks[1].category, "pedestrian")  # 未满 3 帧不切换

        est.update(1, "vehicle", 0.4, 0.0, 0.4)      # pending 2
        r = est.update(1, "vehicle", 0.5, 0.0, 0.5)  # pending 3 -> 确认
        self.assertEqual(r.category, "vehicle")

    def test_invalid_estimator_params_rejected(self):
        with self.assertRaises(ValueError):
            SpeedEstimator(ema_alpha=0.0)
        with self.assertRaises(ValueError):
            SpeedEstimator(ema_alpha=1.5)
        with self.assertRaises(ValueError):
            SpeedEstimator(window_size=2)
        with self.assertRaises(ValueError):
            SpeedEstimator(speed_limit_kmh=-1.0)
        with self.assertRaises(ValueError):
            SpeedEstimator(category_confirm_frames=0)

    def test_reliable_requires_min_time_span(self):
        # 时间门：40fps 下 4 样本仅覆盖 0.12s，不足 0.2s 跨度仍不可信；
        # 6 样本覆盖 0.2s 才收敛，避免高帧率下过早置位
        est = SpeedEstimator(reliable_min_span_s=0.2)
        readings = [
            est.update(1, "vehicle", i * 0.04, 3.0, i * 0.2) for i in range(6)
        ]
        self.assertFalse(readings[3].is_reliable)   # span=0.12 < 0.2
        self.assertTrue(readings[5].is_reliable)    # span=0.20 >= 0.2

    def test_zero_min_span_disables_time_gate(self):
        est = SpeedEstimator(reliable_min_span_s=0.0)
        final = None
        for i in range(4):
            final = est.update(1, "vehicle", i * 0.04, 3.0, i * 0.2)
        self.assertTrue(final.is_reliable)

    def test_timestamp_regression_rejected(self):
        # 时间戳回退/重复会让窗口差分 dt<=0：写入历史即污染，直接拒绝
        est = SpeedEstimator()
        est.update(1, "vehicle", 1.0, 3.0, 0.0)
        with self.assertRaises(ValueError):
            est.update(1, "vehicle", 0.5, 3.0, 0.5)
        with self.assertRaises(ValueError):
            est.update(1, "vehicle", 1.0, 3.0, 1.0)
        # 被拒绝的观测未写历史，正常递增不受影响
        est.update(1, "vehicle", 1.1, 3.0, 1.5)
        self.assertEqual(len(est.tracks[1].history), 2)

    def test_invalid_observation_skips_category_hysteresis(self):
        # 无效观测（NaN 坐标/时间戳）不写历史，同样不得推进类别确认计数
        est = SpeedEstimator(category_confirm_frames=2)
        est.update(1, "person", 1.0, 3.0, 0.0)
        est.update(1, "vehicle", math.nan, math.nan, math.nan)
        est.update(1, "vehicle", 1.1, 3.0, 0.5)
        self.assertEqual(est.tracks[1].category, "person")  # 仅 1 次有效 vehicle
        est.update(1, "vehicle", 1.2, 3.0, 1.0)
        self.assertEqual(est.tracks[1].category, "vehicle")  # 连续 2 次才确认

    def test_invalid_reliable_span_rejected(self):
        with self.assertRaises(ValueError):
            SpeedEstimator(reliable_min_span_s=-0.1)
        with self.assertRaises(ValueError):
            SpeedEstimator(reliable_min_span_s=float("nan"))
        with self.assertRaises(ValueError):
            TrackMotionTracker(1, "vehicle", reliable_min_span_s=float("inf"))

    def test_vehicle_restarting_after_parking_recovers(self):
        # 泊车确认后重新起步：静止标记必须即时解除，
        # 恢复参与碰撞研判（停车 -> 起步 -> 与行人冲突 的常见序列）
        est = SpeedEstimator(stationary_min_frames=5)
        parked = [
            est.update(1, "vehicle", i * 0.1, 3.0, 5.0) for i in range(10)
        ]
        self.assertTrue(parked[-1].is_stationary)
        self.assertTrue(parked[-1].is_reliable)

        moving = [
            est.update(1, "vehicle", (10 + i) * 0.1, 3.0, 5.0 + (i + 1) * 0.5)
            for i in range(6)
        ]
        # 起步首帧平滑速度即越过静止阈值，标记立刻解除
        self.assertFalse(moving[0].is_stationary)
        self.assertGreater(moving[-1].speed_ms, 1.0)

    def test_reclassified_vehicle_can_be_flagged_speeding(self):
        # ByteTrack ID 首次观测被误检为 person，纠正为 vehicle 后应能判超速
        estimator = SpeedEstimator()
        for i in range(6):
            estimator.update(1, "pedestrian", i * 0.1, 3.0, i * 0.5)

        final = None
        for i in range(6, 16):
            final = estimator.update(1, "vehicle", i * 0.1, 3.0, i * 1.0)

        self.assertTrue(final.is_reliable)
        self.assertTrue(final.is_speeding)

    def test_unreliable_readings_never_trigger_speeding_or_level1(self):
        # 无论 EMA、Kalman 还是 CTRV 模式，速度估计未收敛 (is_reliable=False) 期间
        # 均不得置位 is_speeding，ConflictAnalyzer 亦不得产出 LEVEL_1_SPEEDING。
        for mode in ("ema", "kalman", "ctrv"):
            with self.subTest(mode=mode):
                est = SpeedEstimator(
                    speed_limit_kmh=30.0,
                    reliable_min_span_s=0.2,
                    estimator_mode=mode,
                )
                analyzer = ConflictAnalyzer(speed_limit_kmh=30.0)
                # 25fps 高速 (12 m/s = 43.2 km/h)：前 5 帧跨度 <= 0.16s < 0.2s，全部未收敛
                for idx in range(5):
                    t = idx * 0.04
                    r = est.update(1, "vehicle", t, 3.0, 12.0 * t, object_kind="car")
                    self.assertFalse(r.is_reliable)
                    self.assertFalse(r.is_speeding)
                    res = analyzer.analyze_frame([r])
                    self.assertEqual(res[0].risk_level, RiskLevel.LEVEL_0_SAFE)

                # 第 6 帧跨度 0.20s >= 0.2s 收敛后恢复正常超速研判
                r_rel = est.update(1, "vehicle", 5 * 0.04, 3.0, 12.0 * (5 * 0.04), object_kind="car")
                self.assertTrue(r_rel.is_reliable)
                self.assertTrue(r_rel.is_speeding)
                self.assertEqual(
                    analyzer.analyze_frame([r_rel])[0].risk_level,
                    RiskLevel.LEVEL_1_SPEEDING,
                )


class TestConflictAnalyzer(unittest.TestCase):
    def setUp(self):
        self.analyzer = ConflictAnalyzer(
            speed_limit_kmh=30.0,
            safe_radius_veh_m=2.2,
            safe_radius_ped_m=0.8,  # critical_dist = 3.0m
            ttc_critical_s=1.8,
            ttc_caution_s=3.5,
            horizon_s=3.5,
        )

    def test_converging_trajectory_critical_collision(self):
        # 场景：机动车向北行驶 (vx=0, vy=10 m/s 即 36 km/h) 当前位置 (3, 0)
        # 行人从东向西横穿 (vx=-2 m/s, vy=0) 当前位置 (5, 10)
        # 在 t = 1.0s 时：
        # 机动车到达 (3, 10)
        # 行人到达 (5 - 2*1, 10) = (3, 10)
        # 此时恰好相撞！D_min = 0, TTC = 1.0s <= 1.8s -> LEVEL_3_CRITICAL
        veh = SpeedReading(
            track_id=1,
            category="vehicle",
            x_m=3.0,
            y_m=0.0,
            vx_ms=0.0,
            vy_ms=10.0,
            speed_ms=10.0,
            speed_kmh=36.0,
            is_speeding=True,
            heading_deg=90.0,
            is_reliable=True,
        )
        ped = SpeedReading(
            track_id=2,
            category="pedestrian",
            x_m=5.0,
            y_m=10.0,
            vx_ms=-2.0,
            vy_ms=0.0,
            speed_ms=2.0,
            speed_kmh=7.2,
            is_speeding=False,
            heading_deg=180.0,
            is_reliable=True,
        )

        assessment = self.analyzer.evaluate_pair(veh, ped)
        self.assertIsNotNone(assessment)
        self.assertEqual(assessment.risk_level, RiskLevel.LEVEL_3_CRITICAL)
        # 两包络在中心重合 t=1.0s 前提前 R/v_rel = 3.0/sqrt(104) 秒首次接触，故 TTC≈0.706s
        self.assertAlmostEqual(assessment.ttc_seconds, 1.0 - 3.0 / math.hypot(10.0, 2.0), delta=0.02)
        self.assertAlmostEqual(assessment.min_distance_m, 0.0, delta=0.05)
        self.assertIsNotNone(assessment.conflict_ground_xy)
        self.assertAlmostEqual(assessment.conflict_ground_xy[0], 3.0, delta=0.05)
        self.assertAlmostEqual(assessment.conflict_ground_xy[1], 10.0 * assessment.ttc_seconds, delta=0.05)

    def test_cvm_uses_first_envelope_contact_for_ttc_and_horizon(self):
        # 4 m/s 直行接近静止行人，critical_dist=3.0m：
        # 1) 初始间距 8m -> 首次包络接触 t=1.25s (L3)，CPA t=2.0s
        veh_8 = SpeedReading(
            track_id=1, category="vehicle", x_m=3.0, y_m=0.0,
            vx_ms=0.0, vy_ms=4.0, speed_ms=4.0, speed_kmh=14.4,
            is_speeding=False, heading_deg=90.0, is_reliable=True,
        )
        ped_8 = SpeedReading(
            track_id=2, category="pedestrian", x_m=3.0, y_m=8.0,
            vx_ms=0.0, vy_ms=0.0, speed_ms=0.0, speed_kmh=0.0,
            is_speeding=False, heading_deg=0.0, is_reliable=True,
        )
        res_8 = self.analyzer.evaluate_pair(veh_8, ped_8)
        self.assertIsNotNone(res_8)
        self.assertEqual(res_8.risk_level, RiskLevel.LEVEL_3_CRITICAL)
        self.assertAlmostEqual(res_8.ttc_seconds, 1.25, delta=1e-4)
        self.assertAlmostEqual(res_8.min_distance_m, 0.0, delta=1e-4)

        # 2) 初始间距 16m -> t_cpa=4.0s (>horizon 3.5s) 但首次包络接触 t=3.25s (<=3.5s, L2)
        ped_16 = SpeedReading(
            track_id=2, category="pedestrian", x_m=3.0, y_m=16.0,
            vx_ms=0.0, vy_ms=0.0, speed_ms=0.0, speed_kmh=0.0,
            is_speeding=False, heading_deg=0.0, is_reliable=True,
        )
        res_16 = self.analyzer.evaluate_pair(veh_8, ped_16)
        self.assertIsNotNone(res_16)
        self.assertEqual(res_16.risk_level, RiskLevel.LEVEL_2_CAUTION)
        self.assertAlmostEqual(res_16.ttc_seconds, 3.25, delta=1e-4)
        self.assertAlmostEqual(res_16.min_distance_m, 0.0, delta=1e-4)

    def test_cvm_already_overlapping_envelope_same_speed_diverging_and_lateral(self):
        veh = SpeedReading(
            track_id=1, category="vehicle", x_m=0.0, y_m=0.0,
            vx_ms=4.0, vy_ms=0.0, speed_ms=4.0, speed_kmh=14.4,
            is_speeding=False, heading_deg=0.0, is_reliable=True,
        )
        # 间距 2.0m <= 默认安全半径和 3.0m：同速、轻度远离与横向擦身均应触发 TTC=0.0 L3
        for label, px, py, pvx in (
            ("same_speed", 2.0, 0.0, 4.0),
            ("diverging", 2.0, 0.0, 5.0),
            ("lateral_pass", 0.0, 2.0, 0.0),
        ):
            with self.subTest(case=label):
                ped = SpeedReading(
                    track_id=2, category="pedestrian", x_m=px, y_m=py,
                    vx_ms=pvx, vy_ms=0.0, speed_ms=abs(pvx), speed_kmh=abs(pvx) * 3.6,
                    is_speeding=False, heading_deg=0.0, is_reliable=True,
                )
                res = self.analyzer.evaluate_pair(veh, ped)
                self.assertIsNotNone(res)
                self.assertEqual(res.risk_level, RiskLevel.LEVEL_3_CRITICAL)
                self.assertAlmostEqual(res.ttc_seconds, 0.0, delta=1e-6)
                self.assertAlmostEqual(res.min_distance_m, 2.0, delta=1e-6)

        # 未重叠但同速平行（距离 4.0m > 3.0m）不得误报；可靠静止车辆仍豁免
        ped_outside = SpeedReading(
            track_id=3, category="pedestrian", x_m=4.0, y_m=0.0,
            vx_ms=4.0, vy_ms=0.0, speed_ms=4.0, speed_kmh=14.4,
            is_speeding=False, heading_deg=0.0, is_reliable=True,
        )
        self.assertIsNone(self.analyzer.evaluate_pair(veh, ped_outside))
        parked = SpeedReading(
            track_id=4, category="vehicle", x_m=0.0, y_m=0.0,
            vx_ms=0.0, vy_ms=0.0, speed_ms=0.0, speed_kmh=0.0,
            is_speeding=False, heading_deg=0.0, is_reliable=True, is_stationary=True,
        )
        ped_near = SpeedReading(
            track_id=5, category="pedestrian", x_m=2.0, y_m=0.0,
            vx_ms=0.0, vy_ms=0.0, speed_ms=0.0, speed_kmh=0.0,
            is_speeding=False, heading_deg=0.0, is_reliable=True,
        )
        self.assertIsNone(self.analyzer.evaluate_pair(parked, ped_near))

    def test_cvm_near_miss_caution_leaves_ttc_none(self):
        from analysis.ablation import run_conflict_ablation

        # 汽车 (0,0) vx=4 与静止行人 (8,4)：最小心距 4m > 3m 属于不接触擦肩预警，TTC 必须为 None
        veh = SpeedReading(
            track_id=1, category="vehicle", x_m=0.0, y_m=0.0,
            vx_ms=4.0, vy_ms=0.0, speed_ms=4.0, speed_kmh=14.4,
            is_speeding=False, heading_deg=0.0, is_reliable=True,
        )
        ped = SpeedReading(
            track_id=2, category="pedestrian", x_m=8.0, y_m=4.0,
            vx_ms=0.0, vy_ms=0.0, speed_ms=0.0, speed_kmh=0.0,
            is_speeding=False, heading_deg=0.0, is_reliable=True,
        )
        res = self.analyzer.evaluate_pair(veh, ped)
        self.assertIsNotNone(res)
        self.assertEqual(res.risk_level, RiskLevel.LEVEL_2_CAUTION)
        self.assertAlmostEqual(res.min_distance_m, 4.0, places=5)
        self.assertIsNone(res.ttc_seconds)
        self.assertIsInstance(run_conflict_ablation(), list)

    def test_analyzer_uses_own_speed_limit(self):
        # analyzer 用自身 speed_limit_kmh 重判而非信任 reading.is_speeding：
        # 独立使用且两侧限速不一致时，以 analyzer 契约为准
        analyzer = ConflictAnalyzer(speed_limit_kmh=20.0)
        r = SpeedReading(
            track_id=1,
            category="vehicle",
            x_m=10.0,
            y_m=10.0,
            vx_ms=7.0,
            vy_ms=0.0,
            speed_ms=7.0,
            speed_kmh=25.0,
            is_speeding=False,  # 读数按 30 km/h 限速判定，与本 analyzer 不一致
            heading_deg=0.0,
            is_reliable=True,
        )
        assessments = analyzer.analyze_frame([r])
        self.assertEqual(len(assessments), 1)
        self.assertEqual(assessments[0].risk_level, RiskLevel.LEVEL_1_SPEEDING)

    def test_non_motorized_policy_uses_smaller_vehicle_radius(self):
        analyzer = self.analyzer
        bicycle = SpeedReading(
            track_id=1, category="vehicle", object_kind="bicycle",
            x_m=3.0, y_m=0.0, vx_ms=0.0, vy_ms=6.0,
            speed_ms=6.0, speed_kmh=21.6, is_speeding=False,
            heading_deg=90.0, is_reliable=True,
        )
        pedestrian = SpeedReading(
            track_id=2, category="pedestrian", object_kind="pedestrian",
            x_m=5.5, y_m=6.0, vx_ms=0.0, vy_ms=0.0,
            speed_ms=0.0, speed_kmh=0.0, is_speeding=False,
            heading_deg=0.0, is_reliable=True,
        )
        assessment = analyzer.evaluate_pair(bicycle, pedestrian)
        self.assertIsNotNone(assessment)
        self.assertEqual(assessment.vehicle_kind, "bicycle")
        self.assertEqual(assessment.risk_level, RiskLevel.LEVEL_2_CAUTION)

    def test_caution_warning_when_ttc_moderate(self):
        # 场景：机动车 (3, 0), vy=6 m/s (21.6 km/h)
        # 行人 (5, 15), vx=-1 m/s, vy=0
        # t = 2.0s: 车到达 (3, 12), 人到达 (3, 15), 间距 3m
        # t_cpa ~ 2.4s (介于 1.8s ~ 3.5s) -> LEVEL_2_CAUTION
        veh = SpeedReading(
            track_id=1,
            category="vehicle",
            x_m=3.0,
            y_m=0.0,
            vx_ms=0.0,
            vy_ms=6.0,
            speed_ms=6.0,
            speed_kmh=21.6,
            is_speeding=False,
            heading_deg=90.0,
            is_reliable=True,
        )
        ped = SpeedReading(
            track_id=2,
            category="pedestrian",
            x_m=5.0,
            y_m=14.0,
            vx_ms=-1.0,
            vy_ms=0.0,
            speed_ms=1.0,
            speed_kmh=3.6,
            is_speeding=False,
            heading_deg=180.0,
            is_reliable=True,
        )

        assessment = self.analyzer.evaluate_pair(veh, ped)
        self.assertIsNotNone(assessment)
        self.assertEqual(assessment.risk_level, RiskLevel.LEVEL_2_CAUTION)
        self.assertGreater(assessment.ttc_seconds, 1.8)
        self.assertLessEqual(assessment.ttc_seconds, 3.5)

    def test_diverging_trajectories_return_none(self):
        # 场景：机动车向北开，行人已经在车后方或远离运动
        veh = SpeedReading(
            track_id=1,
            category="vehicle",
            x_m=3.0,
            y_m=10.0,
            vx_ms=0.0,
            vy_ms=8.0,
            speed_ms=8.0,
            speed_kmh=28.8,
            is_speeding=False,
            heading_deg=90.0,
            is_reliable=True,
        )
        ped = SpeedReading(
            track_id=2,
            category="pedestrian",
            x_m=3.0,
            y_m=2.0,
            vx_ms=0.0,
            vy_ms=-1.0,
            speed_ms=1.0,
            speed_kmh=3.6,
            is_speeding=False,
            heading_deg=270.0,
            is_reliable=True,
        )

        assessment = self.analyzer.evaluate_pair(veh, ped)
        self.assertIsNone(assessment)

    def test_analyze_frame_isolated_speeding(self):
        # 仅有车辆超速，无行人
        veh = SpeedReading(
            track_id=1,
            category="vehicle",
            x_m=3.0,
            y_m=10.0,
            vx_ms=0.0,
            vy_ms=10.0,
            speed_ms=10.0,
            speed_kmh=36.0,
            is_speeding=True,
            heading_deg=90.0,
            is_reliable=True,
        )
        assessments = self.analyzer.analyze_frame([veh])
        self.assertEqual(len(assessments), 1)
        self.assertEqual(assessments[0].risk_level, RiskLevel.LEVEL_1_SPEEDING)

    def test_stationary_vehicle_exempt_from_conflict(self):
        # 持续静止的泊车/停靠车辆（is_stationary=True）：行人走近不构成交通冲突
        parked = SpeedReading(
            track_id=1,
            category="vehicle",
            x_m=3.0,
            y_m=5.0,
            vx_ms=0.0,
            vy_ms=0.0,
            speed_ms=0.0,
            speed_kmh=0.0,
            is_speeding=False,
            heading_deg=0.0,
            is_reliable=True,
            is_stationary=True,
        )
        ped = SpeedReading(
            track_id=2,
            category="pedestrian",
            x_m=7.0,
            y_m=5.0,
            vx_ms=-2.0,
            vy_ms=0.0,
            speed_ms=2.0,
            speed_kmh=7.2,
            is_speeding=False,
            heading_deg=180.0,
            is_reliable=True,
        )
        self.assertIsNone(self.analyzer.evaluate_pair(parked, ped))

    def test_slow_crawling_vehicle_not_exempt(self):
        # 0.4 m/s 蠕行车辆（is_stationary=False）必须参与碰撞研判，不得漏报
        crawler = SpeedReading(
            track_id=1,
            category="vehicle",
            x_m=3.0,
            y_m=0.0,
            vx_ms=0.4,
            vy_ms=0.0,
            speed_ms=0.4,
            speed_kmh=1.44,
            is_speeding=False,
            heading_deg=0.0,
            is_reliable=True,
            is_stationary=False,
        )
        ped = SpeedReading(
            track_id=2,
            category="pedestrian",
            x_m=6.0,
            y_m=0.0,
            vx_ms=-2.0,
            vy_ms=0.0,
            speed_ms=2.0,
            speed_kmh=7.2,
            is_speeding=False,
            heading_deg=180.0,
            is_reliable=True,
        )
        assessment = self.analyzer.evaluate_pair(crawler, ped)
        self.assertIsNotNone(assessment)
        self.assertEqual(assessment.risk_level, RiskLevel.LEVEL_3_CRITICAL)

    def test_invalid_analyzer_params_rejected(self):
        with self.assertRaises(ValueError):
            ConflictAnalyzer(ttc_critical_s=3.5, ttc_caution_s=1.8)
        with self.assertRaises(ValueError):
            ConflictAnalyzer(ttc_caution_s=4.0, horizon_s=3.0)
        with self.assertRaises(ValueError):
            ConflictAnalyzer(speed_limit_kmh=0.0)
        with self.assertRaises(ValueError):
            ConflictAnalyzer(horizon_s=float("nan"))
        with self.assertRaises(ValueError):
            ConflictAnalyzer(safe_radius_veh_m=float("nan"))

    def test_ped_conflict_map_picks_highest_risk(self):
        # 同一行人被两车关联：行人侧映射保留最高风险项，同级取最小 TTC
        from analysis.conflict import build_conflict_maps

        def mk(veh_id, ped_id, level, ttc):
            return ConflictAssessment(
                veh_track_id=veh_id,
                ped_track_id=ped_id,
                risk_level=level,
                risk_desc="x",
                veh_speed_kmh=20.0,
                ped_speed_ms=1.0,
                current_distance_m=5.0,
                min_distance_m=1.0,
                ttc_seconds=ttc,
                conflict_ground_xy=(1.0, 2.0),
            )

        c_caution = mk(1, 9, RiskLevel.LEVEL_2_CAUTION, 2.5)
        c_critical = mk(2, 9, RiskLevel.LEVEL_3_CRITICAL, 1.0)
        veh_map, ped_map = build_conflict_maps([c_caution, c_critical])
        self.assertIs(ped_map[9], c_critical)
        self.assertIs(veh_map[1], c_caution)
        self.assertIs(veh_map[2], c_critical)

        # 同级冲突取更小 TTC
        c_far = mk(1, 9, RiskLevel.LEVEL_2_CAUTION, 3.0)
        c_near = mk(2, 9, RiskLevel.LEVEL_2_CAUTION, 2.0)
        _, ped_map2 = build_conflict_maps([c_far, c_near])
        self.assertIs(ped_map2[9], c_near)

    def test_unreliable_stationary_vehicle_still_evaluated(self):
        # 速度未收敛的车辆不做静止豁免，保留保守预警
        warming = SpeedReading(
            track_id=1,
            category="vehicle",
            x_m=3.0,
            y_m=5.0,
            vx_ms=0.0,
            vy_ms=0.0,
            speed_ms=0.0,
            speed_kmh=0.0,
            is_speeding=False,
            heading_deg=0.0,
            is_reliable=False,
        )
        ped = SpeedReading(
            track_id=2,
            category="pedestrian",
            x_m=7.0,
            y_m=5.0,
            vx_ms=-2.0,
            vy_ms=0.0,
            speed_ms=2.0,
            speed_kmh=7.2,
            is_speeding=False,
            heading_deg=180.0,
            is_reliable=True,
        )
        self.assertIsNotNone(self.analyzer.evaluate_pair(warming, ped))

    def test_stationary_but_unreliable_not_exempt(self):
        # --parked-frames 1 或低 FPS 下，静止标记可能在收敛前置位：
        # is_stationary=True 且 is_reliable=False 的车辆不得豁免，
        # 仍按收敛前保守策略参与碰撞研判
        early_parked = SpeedReading(
            track_id=1,
            category="vehicle",
            x_m=3.0,
            y_m=5.0,
            vx_ms=0.0,
            vy_ms=0.0,
            speed_ms=0.0,
            speed_kmh=0.0,
            is_speeding=False,
            heading_deg=0.0,
            is_reliable=False,
            is_stationary=True,
        )
        ped = SpeedReading(
            track_id=2,
            category="pedestrian",
            x_m=7.0,
            y_m=5.0,
            vx_ms=-2.0,
            vy_ms=0.0,
            speed_ms=2.0,
            speed_kmh=7.2,
            is_speeding=False,
            heading_deg=180.0,
            is_reliable=True,
        )
        self.assertIsNotNone(self.analyzer.evaluate_pair(early_parked, ped))

    def test_analyze_frame_isolated_safe(self):
        # 仅有车辆正常行驶，无行人
        veh = SpeedReading(
            track_id=1,
            category="vehicle",
            x_m=3.0,
            y_m=10.0,
            vx_ms=0.0,
            vy_ms=5.0,
            speed_ms=5.0,
            speed_kmh=18.0,
            is_speeding=False,
            heading_deg=90.0,
            is_reliable=True,
        )
        assessments = self.analyzer.analyze_frame([veh])
        self.assertEqual(len(assessments), 1)
        self.assertEqual(assessments[0].risk_level, RiskLevel.LEVEL_0_SAFE)

    def test_parking_zone_exempts_slow_vehicle_only(self):
        # 停靠区内的缓慢挪动车辆豁免碰撞误报，高速驶出仍触发 CRITICAL
        ped = SpeedReading(
            track_id=2, category="pedestrian",
            x_m=1.2, y_m=6.0, vx_ms=0.0, vy_ms=0.0,
            speed_ms=0.0, speed_kmh=0.0, is_speeding=False,
            heading_deg=0.0, is_reliable=True,
        )
        slow_parked = SpeedReading(
            track_id=1, category="vehicle",
            x_m=1.0, y_m=4.0, vx_ms=0.0, vy_ms=0.6,
            speed_ms=0.6, speed_kmh=2.16, is_speeding=False,
            heading_deg=90.0, is_reliable=True, in_parking_zone=True,
        )
        self.assertIsNone(self.analyzer.evaluate_pair(slow_parked, ped))

        fast_exiting = SpeedReading(
            track_id=1, category="vehicle",
            x_m=1.0, y_m=2.0, vx_ms=0.0, vy_ms=7.0,
            speed_ms=7.0, speed_kmh=25.2, is_speeding=False,
            heading_deg=90.0, is_reliable=True, in_parking_zone=True,
        )
        res = self.analyzer.evaluate_pair(fast_exiting, ped)
        self.assertIsNotNone(res)
        self.assertEqual(res.risk_level, RiskLevel.LEVEL_3_CRITICAL)


class TestConflictEventTracker(unittest.TestCase):
    """告警事件状态机：连续确认、等级滞回、冷却合并"""

    def _mk(self, veh, ped, level, ttc=None, speed=20.0):
        return ConflictAssessment(
            veh_track_id=veh,
            ped_track_id=ped,
            risk_level=level,
            risk_desc="x",
            veh_speed_kmh=speed,
            ped_speed_ms=1.0 if ped is not None else 0.0,
            current_distance_m=5.0,
            min_distance_m=1.0,
            ttc_seconds=ttc,
            conflict_ground_xy=(1.0, 2.0) if ped is not None else None,
        )

    def test_single_frame_flicker_produces_no_event(self):
        tr = ConflictEventTracker(confirm_frames=3, cooldown_frames=5)
        ann = tr.update([self._mk(1, 2, RiskLevel.LEVEL_3_CRITICAL, 1.0)], 0, 0.0)
        self.assertEqual(ann, {})
        for i in range(1, 8):
            tr.update([], i, i * 0.1)
        tr.flush()
        self.assertEqual(tr.pop_finalized(), [])

    def test_sustained_alert_becomes_single_event(self):
        tr = ConflictEventTracker(confirm_frames=3, cooldown_frames=5)
        anns = [
            tr.update(
                [self._mk(1, 2, RiskLevel.LEVEL_3_CRITICAL, ttc=1.0, speed=36.0)],
                i, i * 0.04,
            )
            for i in range(10)
        ]
        # 前两帧挂起不注解，第 3 帧确认后全程同一 event_id
        self.assertEqual(anns[0], {})
        self.assertEqual(anns[1], {})
        self.assertTrue(all(a == {(1, 2): 1} for a in anns[2:]))

        tr.flush()
        (ev,) = tr.pop_finalized()
        self.assertEqual(ev.event_id, 1)
        self.assertEqual(ev.start_frame, 0)   # 起始帧回溯包含确认前挂起帧
        self.assertEqual(ev.end_frame, 9)
        self.assertEqual(ev.alarm_frames, 10)
        self.assertEqual(ev.gap_frames, 0)
        self.assertEqual(ev.peak_risk_level, RiskLevel.LEVEL_3_CRITICAL)
        self.assertEqual(ev.min_ttc_seconds, 1.0)
        self.assertEqual(ev.max_veh_speed_kmh, 36.0)
        self.assertEqual(ev.kind, "conflict")
        self.assertEqual(ev.end_reason, "eof")

    def test_gap_within_cooldown_merges_same_event(self):
        tr = ConflictEventTracker(confirm_frames=2, cooldown_frames=4)
        for i in range(5):  # f0-4 告警
            ann = tr.update(
                [self._mk(1, 2, RiskLevel.LEVEL_2_CAUTION, 2.5)], i, i * 0.1
            )
        self.assertEqual(ann, {(1, 2): 1})
        for i in range(5, 8):  # f5-7 静默 3 帧 <= cooldown=4，不归档
            tr.update([], i, i * 0.1)
        self.assertEqual(tr.pop_finalized(), [])

        ann = tr.update([self._mk(1, 2, RiskLevel.LEVEL_3_CRITICAL, 1.0)], 8, 0.8)
        self.assertEqual(ann, {(1, 2): 1})  # 同一事件延续且峰值升级为 L3
        tr.flush()
        (ev,) = tr.pop_finalized()
        self.assertEqual(ev.end_frame, 8)
        self.assertEqual(ev.gap_frames, 3)
        self.assertEqual(ev.alarm_frames, 6)
        self.assertEqual(ev.peak_risk_level, RiskLevel.LEVEL_3_CRITICAL)
        self.assertEqual(ev.min_ttc_seconds, 1.0)

    def test_gap_beyond_cooldown_splits_into_two_events(self):
        tr = ConflictEventTracker(confirm_frames=2, cooldown_frames=2)
        for i in range(3):
            tr.update([self._mk(1, 2, RiskLevel.LEVEL_2_CAUTION, 2.0)], i, i * 0.1)
        for i in range(3, 7):  # 静默 4 帧 > cooldown=2 -> 归档
            tr.update([], i, i * 0.1)
        (first,) = tr.pop_finalized()
        self.assertEqual(first.end_reason, "cooldown")
        self.assertEqual(first.end_frame, 2)

        anns = [
            tr.update([self._mk(1, 2, RiskLevel.LEVEL_2_CAUTION, 2.0)], i, i * 0.1)
            for i in range(7, 11)
        ]
        self.assertEqual(anns[-1], {(1, 2): 2})
        tr.flush()
        (second,) = tr.pop_finalized()
        self.assertEqual(second.event_id, 2)
        self.assertEqual(second.start_frame, 7)

    def test_level_hysteresis_peak_never_downgrades(self):
        tr = ConflictEventTracker(confirm_frames=2, cooldown_frames=3)
        tr.update([self._mk(1, 2, RiskLevel.LEVEL_3_CRITICAL, 1.0)], 0, 0.0)
        tr.update([self._mk(1, 2, RiskLevel.LEVEL_3_CRITICAL, 1.0)], 1, 0.1)
        tr.update([self._mk(1, 2, RiskLevel.LEVEL_2_CAUTION, 2.5)], 2, 0.2)
        tr.flush()
        (ev,) = tr.pop_finalized()
        self.assertEqual(ev.peak_risk_level, RiskLevel.LEVEL_3_CRITICAL)
        self.assertEqual(ev.alarm_frames, 3)

    def test_speeding_and_conflict_are_independent_events(self):
        tr = ConflictEventTracker(confirm_frames=2, cooldown_frames=2)
        for i in range(4):
            ann = tr.update(
                [
                    self._mk(1, None, RiskLevel.LEVEL_1_SPEEDING, speed=40.0),
                    self._mk(1, 5, RiskLevel.LEVEL_2_CAUTION, ttc=2.0, speed=40.0),
                ],
                i, i * 0.1,
            )
        self.assertEqual(ann[(1, None)], 1)
        self.assertEqual(ann[(1, 5)], 2)
        tr.flush()
        evts = sorted(tr.pop_finalized(), key=lambda e: e.event_id)
        self.assertEqual(len(evts), 2)
        self.assertEqual(evts[0].kind, "speeding")
        self.assertIsNone(evts[0].ped_track_id)
        self.assertEqual(evts[1].kind, "conflict")

    def test_pending_streak_interrupted_resets(self):
        tr = ConflictEventTracker(confirm_frames=3, cooldown_frames=2)
        tr.update([self._mk(1, 2, RiskLevel.LEVEL_2_CAUTION, 2.0)], 0, 0.0)
        tr.update([self._mk(1, 2, RiskLevel.LEVEL_2_CAUTION, 2.0)], 1, 0.1)
        tr.update([], 2, 0.2)  # 中断挂起
        tr.update([self._mk(1, 2, RiskLevel.LEVEL_2_CAUTION, 2.0)], 3, 0.3)
        ann = tr.update([self._mk(1, 2, RiskLevel.LEVEL_2_CAUTION, 2.0)], 4, 0.4)
        self.assertEqual(ann, {})  # 重新累计仅 2 帧，未确认
        tr.flush()
        self.assertEqual(tr.pop_finalized(), [])

    def test_safe_assessment_never_alarms(self):
        tr = ConflictEventTracker()
        ann = tr.update([self._mk(1, None, RiskLevel.LEVEL_0_SAFE)], 0, 0.0)
        self.assertEqual(ann, {})
        tr.flush()
        self.assertEqual(tr.pop_finalized(), [])

    def test_min_ttc_tracks_worst_case(self):
        tr = ConflictEventTracker(confirm_frames=2, cooldown_frames=2)
        tr.update([self._mk(1, 2, RiskLevel.LEVEL_2_CAUTION, 2.8)], 0, 0.0)
        tr.update([self._mk(1, 2, RiskLevel.LEVEL_3_CRITICAL, 1.2)], 1, 0.1)
        tr.update([self._mk(1, 2, RiskLevel.LEVEL_3_CRITICAL, 0.9)], 2, 0.2)
        tr.flush()
        (ev,) = tr.pop_finalized()
        self.assertAlmostEqual(ev.min_ttc_seconds, 0.9)

    def test_invalid_params_rejected(self):
        with self.assertRaises(ValueError):
            ConflictEventTracker(confirm_frames=0)
        with self.assertRaises(ValueError):
            ConflictEventTracker(cooldown_frames=-1)

    def test_update_rejects_invalid_frame_args(self):
        tr = ConflictEventTracker()
        with self.assertRaises(ValueError):
            tr.update([], -1, 0.0)
        with self.assertRaises(ValueError):
            tr.update([], 0, float("nan"))

    def test_update_rejects_non_monotonic_frame(self):
        # 同帧重复调用或帧序回退会让 alarm/gap 计数失真，直接拒绝
        tr = ConflictEventTracker()
        tr.update([], 3, 0.3)
        with self.assertRaises(ValueError):
            tr.update([], 3, 0.4)
        with self.assertRaises(ValueError):
            tr.update([], 2, 0.5)

    def test_sparse_frame_gap_resets_debounce_and_advances_cooldown(self):
        # 1) confirm_frames=2 下，第 0 帧与第 10 帧中间缺帧 9 帧，不得连续确认开立事件
        tr = ConflictEventTracker(confirm_frames=2, cooldown_frames=3)
        self.assertEqual(tr.update([self._mk(1, 2, RiskLevel.LEVEL_3_CRITICAL, 1.0)], 0, 0.0), {})
        self.assertEqual(tr.update([self._mk(1, 2, RiskLevel.LEVEL_3_CRITICAL, 1.0)], 10, 1.0), {})
        tr.flush()
        self.assertEqual(tr.pop_finalized(), [])

        # 2) 已开立事件在中间缺帧 2 帧 (<=cooldown=3) 后延续并累计 gap_frames=2；缺帧 4 帧后按冷却归档
        tr2 = ConflictEventTracker(confirm_frames=2, cooldown_frames=3)
        tr2.update([self._mk(1, 2, RiskLevel.LEVEL_2_CAUTION, 2.0)], 0, 0.0)
        ann = tr2.update([self._mk(1, 2, RiskLevel.LEVEL_2_CAUTION, 2.0)], 1, 0.1)
        self.assertEqual(ann, {(1, 2): 1})
        ann2 = tr2.update([self._mk(1, 2, RiskLevel.LEVEL_2_CAUTION, 2.0)], 4, 0.4)
        self.assertEqual(ann2, {(1, 2): 1})
        self.assertEqual(tr2.pop_finalized(), [])
        tr2.update([], 9, 0.9)  # 跳过 5..8 共 4 帧 > cooldown=3，触发归档
        (ev2,) = tr2.pop_finalized()
        self.assertEqual(ev2.end_reason, "cooldown")
        self.assertEqual(ev2.gap_frames, 2)

    def test_update_rejects_non_monotonic_timestamp(self):
        # 时间戳不递增会产生负的事件时长
        tr = ConflictEventTracker()
        tr.update([], 0, 1.0)
        with self.assertRaises(ValueError):
            tr.update([], 1, 0.5)
        with self.assertRaises(ValueError):
            tr.update([], 1, 1.0)
        # 校验先于状态赋值：修正时间戳后可继续
        tr.update([], 1, 1.1)

    def test_event_to_dict_is_json_serializable(self):
        import json

        tr = ConflictEventTracker(confirm_frames=1, cooldown_frames=1)
        tr.update([self._mk(1, 2, RiskLevel.LEVEL_3_CRITICAL, 1.0)], 0, 0.0)
        tr.flush()
        (ev,) = tr.pop_finalized()
        d = ev.to_dict()
        json.dumps(d)
        self.assertEqual(d["peak_risk_name"], "LEVEL_3_CRITICAL")
        self.assertEqual(d["kind"], "conflict")
        self.assertEqual(d["event_id"], 1)

    def test_flush_resets_watermarks_for_segment_reuse(self):
        tr = ConflictEventTracker(confirm_frames=2, cooldown_frames=2)
        # 第一段：前 2 帧确认事件 1，并留下一条仅挂起 1 帧的未确认键 (2, 3)
        tr.update([self._mk(1, 2, RiskLevel.LEVEL_2_CAUTION, 2.0)], 0, 0.0)
        ann1 = tr.update(
            [
                self._mk(1, 2, RiskLevel.LEVEL_2_CAUTION, 2.0),
                self._mk(2, 3, RiskLevel.LEVEL_2_CAUTION, 2.0),
            ],
            1,
            0.1,
        )
        self.assertEqual(ann1, {(1, 2): 1})
        tr.flush(reason="eof")
        seg1_events = tr.pop_finalized()
        self.assertEqual(len(seg1_events), 1)
        self.assertEqual(seg1_events[0].event_id, 1)
        self.assertEqual(seg1_events[0].end_reason, "eof")

        # 第二段复用同一实例且从 frame_idx=0, timestamp_s=0.0 重新开始：
        # 不得因残留水位抛错，也不得继承上一段 (2, 3) 的挂起计数。
        ann2_a = tr.update([self._mk(2, 3, RiskLevel.LEVEL_3_CRITICAL, 1.0)], 0, 0.0)
        self.assertEqual(ann2_a, {})
        ann2_b = tr.update([self._mk(2, 3, RiskLevel.LEVEL_3_CRITICAL, 1.0)], 1, 0.1)
        self.assertEqual(ann2_b, {(2, 3): 2})
        tr.flush(reason="eof")
        seg2_events = tr.pop_finalized()
        self.assertEqual(len(seg2_events), 1)
        self.assertEqual(seg2_events[0].event_id, 2)
        self.assertEqual((seg2_events[0].start_frame, seg2_events[0].end_frame), (0, 1))


class TestVisualization(unittest.TestCase):
    def test_visualizer_render_frame_without_error(self):
        image_points = [(100.0, 50.0), (300.0, 50.0), (350.0, 250.0), (50.0, 250.0)]
        calibrator = RoadCalibrator(image_points, 6.0, 20.0)
        visualizer = EnhancedConflictVisualizer(calibrator)

        frame = np.zeros((300, 400, 3), dtype=np.uint8)
        readings = {
            1: SpeedReading(
                track_id=1,
                category="vehicle",
                x_m=3.0,
                y_m=5.0,
                vx_ms=0.0,
                vy_ms=5.0,
                speed_ms=5.0,
                speed_kmh=18.0,
                is_speeding=False,
                heading_deg=90.0,
                is_reliable=True,
            )
        }
        assessments = [
            ConflictAssessment(
                veh_track_id=1,
                ped_track_id=None,
                risk_level=RiskLevel.LEVEL_0_SAFE,
                risk_desc="正常行驶 (18.0 km/h)",
                veh_speed_kmh=18.0,
                ped_speed_ms=0.0,
                current_distance_m=0.0,
                min_distance_m=0.0,
                ttc_seconds=None,
                conflict_ground_xy=None,
            )
        ]

        # 传入虚拟目标渲染
        annotated = visualizer.draw_frame(
            frame=frame,
            tracks=[],
            speed_readings=readings,
            conflicts=assessments,
        )
        self.assertEqual(annotated.shape, frame.shape)

        # 测试独立渲染方法
        visualizer.draw_calibrated_ground_zone(annotated)
        visualizer.draw_future_trajectory(annotated, readings[1])
        visualizer.draw_speed_badge(annotated, (10, 10, 50, 50), readings[1], assessments[0])
        visualizer.draw_hud_banner(annotated, assessments)
        # 事件注解形态：confirmed 事件 id 标注不破坏渲染
        visualizer.draw_speed_badge(
            annotated, (10, 10, 50, 50), readings[1], assessments[0], event_id=3
        )
        visualizer.draw_hud_banner(annotated, assessments, {(1, None): 3})


class TestPipelineIO(unittest.TestCase):
    def test_video_writer_failure_raises(self):
        import cv2
        import numpy as np
        from unittest import mock

        from analysis.pipeline import ConflictPerceptionPipeline

        with tempfile.TemporaryDirectory() as d:
            vpath = Path(d) / "v.mp4"
            w = cv2.VideoWriter(str(vpath), cv2.VideoWriter_fourcc(*"mp4v"), 25.0, (64, 64))
            self.assertTrue(w.isOpened())
            for _ in range(3):
                w.write(np.zeros((64, 64, 3), np.uint8))
            w.release()

            calib = RoadCalibrator(
                [(10.0, 10.0), (60.0, 10.0), (60.0, 60.0), (10.0, 60.0)], 4.0, 4.0
            )
            # 隔离 TrackingSession 避免冷跑环境下因缺少 yolov8n.pt 触网下载模型
            pipeline = ConflictPerceptionPipeline(calibrator=calib)
            with mock.patch("analysis.pipeline.TrackingSession") as m_session, \
                 mock.patch("analysis.pipeline.cv2.VideoWriter") as m_writer:
                m_writer.return_value.isOpened.return_value = False
                with self.assertRaisesRegex(RuntimeError, "无法创建渲染输出视频"):
                    pipeline.process_video(vpath, Path(d) / "out")
            m_session.assert_called_once()
            m_writer.return_value.release.assert_called_once()
            summary = json.loads((Path(d) / "out" / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["status"], "failed")
            self.assertEqual(summary["stop_reason"], "initialization")

    def test_cli_rejects_invalid_numeric_args(self):
        from analysis.__main__ import main

        for bad_args in (
            ["--ema-alpha", "0"],
            ["--ema-alpha", "1.5"],
            ["--ema-alpha", "nan"],
            ["--window", "1"],
            ["--window-s", "0"],
            ["--window-s", "nan"],
            ["--ttc-critical", "3.5", "--ttc-caution", "1.8"],
            ["--parked-speed", "0"],
            ["--parked-speed", "nan"],
            ["--parked-frames", "0"],
            ["--parked-seconds", "0"],
            ["--alert-confirm", "0"],
            ["--alert-confirm-s", "0"],
            ["--alert-confirm-s", "nan"],
            ["--alert-cooldown", "-1"],
            ["--alert-cooldown-s", "-0.5"],
            ["--alert-cooldown-s", "nan"],
            ["--fps", "0"],
            ["--fps", "-25"],
            ["--fps", "nan"],
            ["--reliable-span-s", "-1"],
            ["--reliable-span-s", "nan"],
            ["--speed-limit", "nan"],
        ):
            with self.assertRaises(SystemExit, msg=bad_args):
                main(["--source", "x.mp4", *bad_args])

    def test_synthetic_calibration_rejected_without_demo(self):
        import yaml

        from analysis.__main__ import main

        with tempfile.TemporaryDirectory() as d:
            calib = Path(d) / "calib.yaml"
            calib.write_text(yaml.safe_dump({
                "name": "fake", "synthetic": True,
                "width_m": 6.0, "length_m": 15.0,
                "image_points": [[0, 0], [1, 0], [1, 1], [0, 1]],
                "ground_points": [[0, 0], [6, 0], [6, 15], [0, 15]],
            }), encoding="utf-8")
            with self.assertRaises(SystemExit):
                main(["--source", "x.mp4", "--calib", str(calib)])

    def test_alert_confirm_seconds_scales_with_fps(self):
        from analysis.pipeline import ConflictPerceptionPipeline

        calib = RoadCalibrator(
            [(10.0, 10.0), (60.0, 10.0), (60.0, 60.0), (10.0, 60.0)], 4.0, 4.0
        )
        pipe = ConflictPerceptionPipeline(
            calibrator=calib, alert_confirm_seconds=0.4
        )
        pipe._configure_event_tracker(25.0)
        self.assertEqual(pipe.event_tracker.confirm_frames, 10)
        pipe._configure_event_tracker(60.0)
        self.assertEqual(pipe.event_tracker.confirm_frames, 24)

    def test_estimator_rebuilt_per_video_and_fps_scaled(self):
        from analysis.pipeline import ConflictPerceptionPipeline

        calib = RoadCalibrator(
            [(10.0, 10.0), (60.0, 10.0), (60.0, 60.0), (10.0, 60.0)], 4.0, 4.0
        )
        pipe = ConflictPerceptionPipeline(
            calibrator=calib, window_seconds=0.4, stationary_seconds=0.5
        )
        pipe.speed_estimator.update(1, "vehicle", 0.0, 0.0, 0.0)
        self.assertEqual(len(pipe.speed_estimator.tracks), 1)

        # 25 fps 下 0.4s 窗口 = 10 帧；0.5s 静止确认 = 12 帧；且旧轨迹状态清空
        pipe._configure_speed_estimator(25.0)
        self.assertEqual(pipe.speed_estimator.window_size, 10)
        self.assertEqual(pipe.speed_estimator.stationary_min_frames, 12)
        self.assertEqual(len(pipe.speed_estimator.tracks), 0)

    def test_event_tracker_rebuilt_per_video_and_fps_scaled(self):
        from analysis.conflict import RiskLevel
        from analysis.pipeline import ConflictPerceptionPipeline

        calib = RoadCalibrator(
            [(10.0, 10.0), (60.0, 10.0), (60.0, 60.0), (10.0, 60.0)], 4.0, 4.0
        )
        pipe = ConflictPerceptionPipeline(
            calibrator=calib, alert_confirm_frames=2, alert_cooldown_seconds=0.4
        )
        # 旧视频中遗留一个存续事件：重建后不得串到下一视频
        pipe.event_tracker.update(
            [
                ConflictAssessment(
                    veh_track_id=1, ped_track_id=None,
                    risk_level=RiskLevel.LEVEL_1_SPEEDING, risk_desc="x",
                    veh_speed_kmh=40.0, ped_speed_ms=0.0, current_distance_m=0.0,
                    min_distance_m=0.0, ttc_seconds=None, conflict_ground_xy=None,
                )
            ],
            0, 0.0,
        )
        pipe._configure_event_tracker(25.0)
        # 0.4s 冷却 @25fps = 10 帧；内部状态清空
        self.assertEqual(pipe.event_tracker.cooldown_frames, 10)
        self.assertEqual(len(pipe.event_tracker._states), 0)

    def test_retained_ids_failure_fails_loud(self):
        import cv2
        import numpy as np
        from unittest import mock

        from analysis.pipeline import ConflictPerceptionPipeline

        with tempfile.TemporaryDirectory() as d:
            vpath = Path(d) / "v.mp4"
            w = cv2.VideoWriter(str(vpath), cv2.VideoWriter_fourcc(*"mp4v"), 25.0, (64, 64))
            for _ in range(3):
                w.write(np.zeros((64, 64, 3), np.uint8))
            w.release()

            calib = RoadCalibrator(
                [(10.0, 10.0), (60.0, 10.0), (60.0, 60.0), (10.0, 60.0)], 4.0, 4.0
            )
            pipe = ConflictPerceptionPipeline(calibrator=calib)
            fake_session = mock.Mock()
            fake_session.retained_ids.side_effect = AttributeError("no trackers")
            frame_rec = mock.Mock()
            frame_rec.tracks = []
            fake_session.process.return_value = frame_rec
            with mock.patch("analysis.pipeline.TrackingSession", return_value=fake_session):
                with self.assertRaises(RuntimeError):
                    pipe.process_video(vpath, Path(d) / "out")

    def test_pipeline_writes_debounced_alert_events(self):
        # 端到端：单目标持续超速 -> 去抖后 events.jsonl 恰有 1 条事件，
        # conflicts.jsonl 已确认帧回填 event_id，summary 按事件计数
        import json as jsonlib

        import cv2
        import numpy as np
        from unittest import mock

        from analysis.pipeline import ConflictPerceptionPipeline

        with tempfile.TemporaryDirectory() as d:
            vpath = Path(d) / "v.mp4"
            w = cv2.VideoWriter(str(vpath), cv2.VideoWriter_fourcc(*"mp4v"), 25.0, (64, 64))
            self.assertTrue(w.isOpened())
            for _ in range(15):
                w.write(np.zeros((64, 64, 3), np.uint8))
            w.release()

            # 40m x 40m 标定区：锚点每帧下移 0.7px ≈ 地面 0.56m/帧 ≈ 50 km/h
            calib = RoadCalibrator(
                [(10.0, 10.0), (60.0, 10.0), (60.0, 60.0), (10.0, 60.0)], 40.0, 40.0
            )
            pipe = ConflictPerceptionPipeline(
                calibrator=calib, alert_confirm_frames=2, alert_cooldown_frames=2
            )

            frame_i = {"n": 0}

            def make_frame_rec(frame, timestamp_s, time_kind):
                t = mock.Mock()
                t.track_id = 1
                t.category = "vehicle"
                t.anchor_xy = (30.0, 10.0 + frame_i["n"] * 0.7)
                t.bbox_xyxy = (20.0, 10.0, 40.0, 30.0)
                frame_i["n"] += 1
                rec = mock.Mock()
                rec.tracks = [t]
                return rec

            fake_session = mock.Mock()
            fake_session.process.side_effect = make_frame_rec
            fake_session.retained_ids.return_value = {1}

            out_dir = Path(d) / "out"
            with mock.patch("analysis.pipeline.TrackingSession", return_value=fake_session):
                summary = pipe.process_video(vpath, out_dir)

            events_path = out_dir / "events.jsonl"
            events = [
                jsonlib.loads(l)
                for l in events_path.read_text(encoding="utf-8").splitlines()
                if l.strip()
            ]
            self.assertEqual(len(events), 1)
            ev = events[0]
            self.assertEqual(ev["event_id"], 1)
            self.assertEqual(ev["veh_track_id"], 1)
            self.assertIsNone(ev["ped_track_id"])
            self.assertEqual(ev["kind"], "speeding")
            self.assertEqual(ev["peak_risk_name"], "LEVEL_1_SPEEDING")
            self.assertEqual(ev["end_reason"], "eof")
            self.assertGreaterEqual(ev["alarm_frames"], 2)

            self.assertEqual(summary["total_alert_events"], 1)
            self.assertEqual(summary["total_speeding_alerts"], 1)
            self.assertEqual(summary["total_critical_conflicts"], 0)

            lines = [
                jsonlib.loads(l)
                for l in (out_dir / "conflicts.jsonl").read_text(encoding="utf-8").splitlines()
                if l.strip()
            ]
            confirmed = [l for l in lines if l.get("event_id") == 1]
            self.assertGreaterEqual(len(confirmed), 1)
            # 每帧一行原始评估仍在，确认前帧 event_id 为空
            self.assertTrue(any(l.get("event_id") is None for l in lines))

            # speeds.csv 携带事件与可靠度列：可按 event_id 关联生命周期事件
            import csv as csvlib

            with open(out_dir / "speeds.csv", newline="", encoding="utf-8") as f:
                rows = list(csvlib.DictReader(f))
            self.assertIn("event_id", rows[0])
            self.assertIn("is_reliable", rows[0])
            self.assertIn("is_stationary", rows[0])
            self.assertTrue(any(r["event_id"] == "1" for r in rows))

            configuration = jsonlib.loads(
                (out_dir / "configuration.json").read_text(encoding="utf-8")
            )
            self.assertEqual(configuration["fps_used"], 25.0)
            self.assertEqual(configuration["speed_limit_kmh"], 30.0)
            self.assertEqual(
                Path(summary["configuration_json"]),
                (out_dir / "configuration.json").resolve(),
            )
            self.assertEqual(summary["configuration"]["schema_version"], 1)

    def test_missing_fps_rejected_without_override(self):
        # 与 tracking 模块同策略：源 FPS 缺失且未显式 --fps 时拒绝运行，
        # 避免把测速/TTC 建立在错误的 25fps 兜底时间基准上
        import cv2
        from unittest import mock

        from analysis.pipeline import ConflictPerceptionPipeline

        with tempfile.TemporaryDirectory() as d:
            calib = RoadCalibrator(
                [(10.0, 10.0), (60.0, 10.0), (60.0, 60.0), (10.0, 60.0)], 4.0, 4.0
            )
            fake_cap = mock.Mock()
            fake_cap.isOpened.return_value = True
            fake_cap.get.side_effect = lambda prop: {
                cv2.CAP_PROP_FPS: 0.0,
                cv2.CAP_PROP_FRAME_WIDTH: 64.0,
                cv2.CAP_PROP_FRAME_HEIGHT: 64.0,
            }.get(prop, 0.0)
            fake_cap.read.return_value = (False, None)

            with mock.patch("analysis.pipeline.cv2.VideoCapture", return_value=fake_cap):
                with mock.patch("analysis.pipeline.TrackingSession"):
                    with self.assertRaises(RuntimeError):
                        ConflictPerceptionPipeline(calibrator=calib).process_video(
                            "v.mp4", Path(d) / "out1"
                        )

                    # 显式指定 fps 后允许运行（0 帧也产出 summary）
                    pipe = ConflictPerceptionPipeline(calibrator=calib, fps=25.0)
                    summary = pipe.process_video("v.mp4", Path(d) / "out2")
                    self.assertEqual(summary["frames_processed"], 0)

    def test_invalid_fps_param_rejected(self):
        from analysis.pipeline import ConflictPerceptionPipeline

        calib = RoadCalibrator(
            [(10.0, 10.0), (60.0, 10.0), (60.0, 60.0), (10.0, 60.0)], 4.0, 4.0
        )
        with self.assertRaises(ValueError):
            ConflictPerceptionPipeline(calibrator=calib, fps=-1.0)
        with self.assertRaises(ValueError):
            ConflictPerceptionPipeline(calibrator=calib, fps=float("nan"))

    def _write_video(self, path, n_frames=15):
        import cv2
        import numpy as np

        w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 25.0, (64, 64))
        self.assertTrue(w.isOpened())
        for _ in range(n_frames):
            w.write(np.zeros((64, 64, 3), np.uint8))
        w.release()

    def _speeding_vehicle_session(self, fail_at=None, exc=RuntimeError("boom")):
        """构造持续超速车辆的 mock 会话；fail_at 帧抛异常模拟推理/写盘失败"""
        from unittest import mock

        frame_i = {"n": 0}

        def make_frame_rec(frame, timestamp_s, time_kind):
            n = frame_i["n"]
            frame_i["n"] += 1
            if fail_at is not None and n >= fail_at:
                raise exc
            t = mock.Mock()
            t.track_id = 1
            t.category = "vehicle"
            t.anchor_xy = (30.0, 10.0 + n * 0.7)
            t.bbox_xyxy = (20.0, 10.0, 40.0, 30.0)
            rec = mock.Mock()
            rec.tracks = [t]
            return rec

        fake_session = mock.Mock()
        fake_session.process.side_effect = make_frame_rec
        fake_session.retained_ids.return_value = {1}
        return fake_session

    def _run_mocked_pipeline(self, out_dir, video_path, fail_at=None, exc=None,
                             max_frames=None, show_window=False):
        import json as jsonlib
        from unittest import mock

        from analysis.pipeline import ConflictPerceptionPipeline

        calib = RoadCalibrator(
            [(10.0, 10.0), (60.0, 10.0), (60.0, 60.0), (10.0, 60.0)], 40.0, 40.0
        )
        pipe = ConflictPerceptionPipeline(
            calibrator=calib, alert_confirm_frames=2, alert_cooldown_frames=2
        )
        session = self._speeding_vehicle_session(
            fail_at=fail_at, exc=exc or RuntimeError("boom")
        )
        with mock.patch("analysis.pipeline.TrackingSession", return_value=session):
            summary = pipe.process_video(
                video_path, out_dir, show_window=show_window, max_frames=max_frames
            )
        events = [
            jsonlib.loads(l)
            for l in (out_dir / "events.jsonl").read_text(encoding="utf-8").splitlines()
            if l.strip()
        ]
        return summary, events

    def test_open_event_survives_inference_exception(self):
        # 推理中途抛异常：存续事件不得丢失，按 exception 语义落盘
        # （25fps 下 0.2s 可靠度门于第 5 帧收敛，confirm_frames=2 在第 6 帧确认事件，故于第 7 帧触发异常）
        import json as jsonlib

        with tempfile.TemporaryDirectory() as d:
            vpath = Path(d) / "v.mp4"
            self._write_video(vpath, 15)
            try:
                self._run_mocked_pipeline(Path(d) / "out", vpath, fail_at=7)
                self.fail("process_video 应传播推理异常")
            except RuntimeError:
                pass
            events = [
                jsonlib.loads(l)
                for l in (Path(d) / "out/events.jsonl")
                .read_text(encoding="utf-8").splitlines() if l.strip()
            ]
            self.assertEqual(len(events), 1)
            self.assertEqual(events[0]["end_reason"], "exception")
            self.assertEqual(events[0]["kind"], "speeding")
            # 异常路径同样落盘 summary：仅凭输出目录即可分辨失败原因与进度
            summary = jsonlib.loads(
                (Path(d) / "out/summary.json").read_text(encoding="utf-8")
            )
            self.assertEqual(summary["status"], "failed")
            self.assertEqual(summary["stop_reason"], "exception")
            self.assertEqual(summary["frames_processed"], 7)
            self.assertIn("RuntimeError", summary["error"])

    def test_open_event_survives_keyboard_interrupt(self):
        import json as jsonlib

        with tempfile.TemporaryDirectory() as d:
            vpath = Path(d) / "v.mp4"
            self._write_video(vpath, 15)
            with self.assertRaises(KeyboardInterrupt):
                self._run_mocked_pipeline(
                    Path(d) / "out", vpath, fail_at=7, exc=KeyboardInterrupt()
                )
            events = [
                jsonlib.loads(l)
                for l in (Path(d) / "out/events.jsonl")
                .read_text(encoding="utf-8").splitlines() if l.strip()
            ]
            self.assertEqual(len(events), 1)
            self.assertEqual(events[0]["end_reason"], "interrupt")
            summary = jsonlib.loads(
                (Path(d) / "out/summary.json").read_text(encoding="utf-8")
            )
            self.assertEqual(summary["status"], "interrupted")
            self.assertEqual(summary["stop_reason"], "interrupt")

    def test_max_frames_cutoff_reason(self):
        # 人为截断不得标成 eof：事件结束原因记 max_frames
        with tempfile.TemporaryDirectory() as d:
            vpath = Path(d) / "v.mp4"
            self._write_video(vpath, 15)
            summary, events = self._run_mocked_pipeline(
                Path(d) / "out", vpath, max_frames=7
            )
            self.assertEqual(summary["frames_processed"], 7)
            self.assertEqual(len(events), 1)
            self.assertEqual(events[0]["end_reason"], "max_frames")

    def test_max_frames_zero_processes_nothing(self):
        # 0 帧语义显式支持：立即截断，不读任何帧
        with tempfile.TemporaryDirectory() as d:
            vpath = Path(d) / "v.mp4"
            self._write_video(vpath, 15)
            summary, events = self._run_mocked_pipeline(
                Path(d) / "out", vpath, max_frames=0
            )
            self.assertEqual(summary["frames_processed"], 0)
            self.assertEqual(events, [])

    def test_max_frames_negative_rejected(self):
        from analysis.pipeline import ConflictPerceptionPipeline

        calib = RoadCalibrator(
            [(10.0, 10.0), (60.0, 10.0), (60.0, 60.0), (10.0, 60.0)], 4.0, 4.0
        )
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(ValueError):
                ConflictPerceptionPipeline(calibrator=calib).process_video(
                    "v.mp4", Path(d) / "out", max_frames=-1
                )

    def test_user_quit_reason(self):
        # q 键退出归档为 user_quit 而非 eof
        from unittest import mock

        with tempfile.TemporaryDirectory() as d:
            vpath = Path(d) / "v.mp4"
            self._write_video(vpath, 15)
            with mock.patch("analysis.pipeline.cv2.imshow"), \
                 mock.patch("analysis.pipeline.cv2.waitKey",
                            side_effect=[0] * 9 + [ord("q")]), \
                 mock.patch("analysis.pipeline.cv2.destroyAllWindows"):
                summary, events = self._run_mocked_pipeline(
                    Path(d) / "out", vpath, show_window=True
                )
            self.assertEqual(summary["frames_processed"], 10)
            self.assertEqual(len(events), 1)
            self.assertEqual(events[0]["end_reason"], "user_quit")

    def test_session_init_failure_releases_capture(self):
        # TrackingSession 初始化失败不得泄漏已打开的输入视频
        import cv2
        from unittest import mock

        from analysis.pipeline import ConflictPerceptionPipeline

        with tempfile.TemporaryDirectory() as d:
            fake_cap = mock.Mock()
            fake_cap.isOpened.return_value = True
            fake_cap.get.side_effect = lambda prop: {
                cv2.CAP_PROP_FPS: 25.0,
                cv2.CAP_PROP_FRAME_WIDTH: 64.0,
                cv2.CAP_PROP_FRAME_HEIGHT: 64.0,
            }.get(prop, 0.0)
            calib = RoadCalibrator(
                [(10.0, 10.0), (60.0, 10.0), (60.0, 60.0), (10.0, 60.0)], 4.0, 4.0
            )
            pipe = ConflictPerceptionPipeline(calibrator=calib)
            with mock.patch("analysis.pipeline.cv2.VideoCapture", return_value=fake_cap), \
                 mock.patch("analysis.pipeline.TrackingSession",
                            side_effect=RuntimeError("模型加载失败")), \
                 self.assertRaises(RuntimeError):
                pipe.process_video("v.mp4", Path(d) / "out")
            fake_cap.release.assert_called_once()
            summary = json.loads((Path(d) / "out/summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["status"], "failed")
            self.assertEqual(summary["stop_reason"], "initialization")
            self.assertEqual(summary["frames_processed"], 0)
            self.assertIn("RuntimeError", summary["error"])
            self.assertIn("elapsed_seconds", summary)

    def test_output_file_failure_releases_resources(self):
        # 第三个输出文件打开失败：cap/writer/已开文件全部释放
        import cv2
        from unittest import mock

        from analysis.pipeline import ConflictPerceptionPipeline

        with tempfile.TemporaryDirectory() as d:
            fake_cap = mock.Mock()
            fake_cap.isOpened.return_value = True
            fake_cap.get.side_effect = lambda prop: {
                cv2.CAP_PROP_FPS: 25.0,
                cv2.CAP_PROP_FRAME_WIDTH: 64.0,
                cv2.CAP_PROP_FRAME_HEIGHT: 64.0,
            }.get(prop, 0.0)
            fake_writer = mock.Mock()
            fake_writer.isOpened.return_value = True
            real_open = open

            def selective_open(path, *a, **k):
                if str(path).endswith("speeds.csv"):
                    raise IOError("磁盘已满")
                return real_open(path, *a, **k)

            calib = RoadCalibrator(
                [(10.0, 10.0), (60.0, 10.0), (60.0, 60.0), (10.0, 60.0)], 4.0, 4.0
            )
            pipe = ConflictPerceptionPipeline(calibrator=calib)
            with mock.patch("analysis.pipeline.cv2.VideoCapture", return_value=fake_cap), \
                 mock.patch("analysis.pipeline.cv2.VideoWriter", return_value=fake_writer), \
                 mock.patch("analysis.pipeline.TrackingSession"), \
                 mock.patch("builtins.open", side_effect=selective_open), \
                 self.assertRaises(IOError):
                pipe.process_video("v.mp4", Path(d) / "out")
            fake_cap.release.assert_called_once()
            fake_writer.release.assert_called_once()
            summary = json.loads((Path(d) / "out/summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["status"], "failed")
            self.assertEqual(summary["stop_reason"], "initialization")
            self.assertIn("OSError", summary["error"])

    def test_csv_header_failure_releases_resources(self):
        # 表头写入（文件打开之后）磁盘失败同样触发完整释放
        import cv2
        from unittest import mock

        from analysis.pipeline import ConflictPerceptionPipeline

        with tempfile.TemporaryDirectory() as d:
            fake_cap = mock.Mock()
            fake_cap.isOpened.return_value = True
            fake_cap.get.side_effect = lambda prop: {
                cv2.CAP_PROP_FPS: 25.0,
                cv2.CAP_PROP_FRAME_WIDTH: 64.0,
                cv2.CAP_PROP_FRAME_HEIGHT: 64.0,
            }.get(prop, 0.0)
            fake_writer = mock.Mock()
            fake_writer.isOpened.return_value = True
            fake_csv = mock.MagicMock()
            fake_csv.__enter__.return_value = fake_csv
            fake_csv.write.side_effect = IOError("磁盘已满")
            real_open = open

            def selective_open(path, *a, **k):
                if str(path).endswith("speeds.csv"):
                    return fake_csv
                return real_open(path, *a, **k)

            calib = RoadCalibrator(
                [(10.0, 10.0), (60.0, 10.0), (60.0, 60.0), (10.0, 60.0)], 4.0, 4.0
            )
            pipe = ConflictPerceptionPipeline(calibrator=calib)
            with mock.patch("analysis.pipeline.cv2.VideoCapture", return_value=fake_cap), \
                 mock.patch("analysis.pipeline.cv2.VideoWriter", return_value=fake_writer), \
                 mock.patch("analysis.pipeline.TrackingSession"), \
                 mock.patch("builtins.open", side_effect=selective_open), \
                 self.assertRaises(IOError):
                pipe.process_video("v.mp4", Path(d) / "out")
            fake_cap.release.assert_called_once()
            fake_writer.release.assert_called_once()
            fake_csv.__exit__.assert_called_once()

    def test_parked_defaults_resolve_to_seconds(self):
        # 默认静止确认 = 3.0s 秒级（8 帧 @25fps 仅 0.32s 会把临时停车误豁免）；
        # 显式 --parked-frames 优先于秒级默认
        from unittest import mock

        from analysis.__main__ import main

        with tempfile.TemporaryDirectory() as d:
            with mock.patch("analysis.__main__.ConflictPerceptionPipeline") as m_pipe:
                main(["--source", "x.mp4", "--demo", "--output", str(Path(d) / "o1")])
            kw = m_pipe.call_args.kwargs
            self.assertEqual(kw["stationary_seconds"], 3.0)

            with mock.patch("analysis.__main__.ConflictPerceptionPipeline") as m_pipe:
                main([
                    "--source", "x.mp4", "--demo", "--parked-frames", "20",
                    "--output", str(Path(d) / "o2"),
                ])
            kw = m_pipe.call_args.kwargs
            self.assertEqual(kw["stationary_min_frames"], 20)
            self.assertIsNone(kw["stationary_seconds"])

            # 同时给定两个参数：与 --window-s 同语义，显式秒级覆盖帧级
            with mock.patch("analysis.__main__.ConflictPerceptionPipeline") as m_pipe:
                main([
                    "--source", "x.mp4", "--demo",
                    "--parked-frames", "10", "--parked-seconds", "1.0",
                    "--output", str(Path(d) / "o3"),
                ])
            kw = m_pipe.call_args.kwargs
            self.assertEqual(kw["stationary_min_frames"], 10)
            self.assertEqual(kw["stationary_seconds"], 1.0)

    def test_max_frames_negative_cli_rejected(self):
        # 负数截断上限在参数校验阶段即拒绝
        from analysis.__main__ import main

        with self.assertRaises(SystemExit):
            main(["--source", "x.mp4", "--demo", "--max-frames", "-1"])

    def test_cli_iou_imgsz_zone_margin_passthrough_and_validation(self):
        from unittest import mock

        from analysis.__main__ import main

        with tempfile.TemporaryDirectory() as d:
            with mock.patch("analysis.__main__.ConflictPerceptionPipeline") as m_pipe:
                main(["--source", "x.mp4", "--demo", "--output", str(Path(d) / "o_default")])
            kw = m_pipe.call_args.kwargs
            self.assertEqual(kw["iou"], 0.7)
            self.assertEqual(kw["imgsz"], 640)
            self.assertEqual(kw["zone_margin_m"], 2.0)

            with mock.patch("analysis.__main__.ConflictPerceptionPipeline") as m_pipe:
                main([
                    "--source", "x.mp4", "--demo",
                    "--iou", "0.65", "--imgsz", "960", "--zone-margin", "1.0",
                    "--output", str(Path(d) / "o_custom"),
                ])
            kw = m_pipe.call_args.kwargs
            self.assertAlmostEqual(kw["iou"], 0.65, places=6)
            self.assertEqual(kw["imgsz"], 960)
            self.assertAlmostEqual(kw["zone_margin_m"], 1.0, places=6)

            with mock.patch("analysis.__main__.ConflictPerceptionPipeline") as m_pipe:
                main([
                    "--source", "x.mp4", "--demo",
                    "--zone-margin", "0",
                    "--output", str(Path(d) / "o_zero_margin"),
                ])
            self.assertEqual(m_pipe.call_args.kwargs["zone_margin_m"], 0.0)

        for bad_args in (
            ["--iou", "0"],
            ["--iou", "1.5"],
            ["--iou", "nan"],
            ["--imgsz", "0"],
            ["--imgsz", "-320"],
            ["--zone-margin", "-0.1"],
            ["--zone-margin", "inf"],
            ["--conf", "0"],
            ["--conf", "1.2"],
            ["--conf", "nan"],
        ):
            with self.subTest(bad_args=bad_args):
                with self.assertRaises(SystemExit):
                    main(["--source", "x.mp4", "--demo", *bad_args])

    def test_legacy_calib_rejected_without_flag(self):
        # 无 synthetic 溯源字段的旧版文件无法区分实测/占位：默认拒绝
        from analysis.__main__ import main

        with tempfile.TemporaryDirectory() as d:
            calib = Path(d) / "calib.yaml"
            calib.write_text(
                "name: old\nwidth_m: 6.0\nlength_m: 15.0\n"
                "image_points: [[0,0],[200,0],[200,100],[0,100]]\n",
                encoding="utf-8",
            )
            with self.assertWarns(UserWarning):
                with self.assertRaises(SystemExit):
                    main(["--source", "x.mp4", "--calib", str(calib)])

    def test_legacy_calib_allowed_with_explicit_flag(self):
        # --allow-legacy-calib 显式豁免：越过溯源门后进入正常流程
        # （此处因视频不存在而 RuntimeError，说明门控已通过而非拒绝）
        from analysis.__main__ import main

        with tempfile.TemporaryDirectory() as d:
            calib = Path(d) / "calib.yaml"
            calib.write_text(
                "name: old\nwidth_m: 6.0\nlength_m: 15.0\n"
                "image_points: [[0,0],[200,0],[200,100],[0,100]]\n",
                encoding="utf-8",
            )
            with self.assertWarns(UserWarning):
                with self.assertRaises(RuntimeError):
                    main([
                        "--source", str(Path(d) / "x.mp4"), "--calib", str(calib),
                        "--allow-legacy-calib", "--output", str(Path(d) / "out"),
                    ])

    def test_live_stream_source_redaction_and_wall_clock(self):
        import cv2
        from unittest import mock

        from analysis.pipeline import (
            ConflictPerceptionPipeline,
            LiveStreamClock,
            parse_video_source,
        )
        from tracking.core import DEFAULT_TRACKER, TrackingSession, normalize_session_source

        raw_rtsp = "rtsp://admin:secret123@192.168.1.20:554/stream?channel=1"
        cap_arg, label, is_live = parse_video_source(raw_rtsp)
        self.assertEqual(cap_arg, raw_rtsp)
        self.assertEqual(label, "rtsp://***@192.168.1.20:554/stream?channel=1")
        self.assertTrue(is_live)

        self.assertEqual(parse_video_source("0"), (0, "camera:0", True))
        self.assertEqual(normalize_session_source(0), "camera:0")
        self.assertEqual(
            normalize_session_source(raw_rtsp),
            "rtsp://***@192.168.1.20:554/stream?channel=1",
        )

        # Windows 环境下含问号推流 URL 不得再触发 Path.resolve 异常
        with mock.patch("tracking.core.load_model") as m_load:
            m_load.return_value.names = {0: "person", 2: "car"}
            sess = TrackingSession(raw_rtsp, "unused.pt", DEFAULT_TRACKER)
            self.assertEqual(sess.source, "rtsp://***@192.168.1.20:554/stream?channel=1")

        clock = LiveStreamClock()
        t0, k0 = clock.timestamp(0, 0.0)
        t1, k1 = clock.timestamp(1, 0.0)
        t2, k2 = clock.timestamp(2, 50.0)
        self.assertEqual((t0, k0), (0.0, "wall_clock"))
        self.assertEqual(k1, "wall_clock")
        self.assertGreater(t1, t0)
        self.assertEqual((t2, k2), (0.05, "video_pts"))

        with tempfile.TemporaryDirectory() as d:
            calib = RoadCalibrator(
                [(10.0, 10.0), (60.0, 10.0), (60.0, 60.0), (10.0, 60.0)], 6.0, 15.0
            )
            pipe = ConflictPerceptionPipeline(calibrator=calib)
            fake_cap = mock.Mock()
            fake_cap.isOpened.return_value = True
            fake_cap.get.side_effect = lambda prop: {
                cv2.CAP_PROP_FPS: 0.0,
                cv2.CAP_PROP_FRAME_WIDTH: 64.0,
                cv2.CAP_PROP_FRAME_HEIGHT: 64.0,
                cv2.CAP_PROP_POS_MSEC: 0.0,
            }.get(prop, 0.0)
            fake_cap.read.return_value = (True, np.zeros((64, 64, 3), dtype=np.uint8))

            fake_session = self._speeding_vehicle_session()
            out_dir = Path(d) / "live_out"
            with mock.patch("analysis.pipeline.cv2.VideoCapture", return_value=fake_cap) as m_cap, \
                 mock.patch("analysis.pipeline.TrackingSession", return_value=fake_session):
                summary = pipe.process_video(raw_rtsp, out_dir, max_frames=3)

            m_cap.assert_called_once_with(raw_rtsp)
            self.assertEqual(summary["status"], "ok")
            self.assertEqual(summary["stop_reason"], "max_frames")
            self.assertEqual(summary["frames_processed"], 3)
            self.assertNotIn("secret123", summary["source_video"])
            self.assertIn("***@", summary["source_video"])

    def test_process_tracks_offline_replay_and_cli(self):
        from unittest import mock

        from analysis.__main__ import main
        from analysis.pipeline import ConflictPerceptionPipeline
        from analysis.schema import validate_run

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            tracks_path = root / "tracks.jsonl"
            frames = []
            for idx in range(10):
                t_s = round(idx * 0.1, 3)
                v_y = 350.0 + idx * 20.0
                p_x = 640.0
                p_y = 560.0
                frames.append(json.dumps({
                    "schema_version": 1,
                    "session_id": "offline-sess-01",
                    "source": "campus_clip.mp4",
                    "frame_index": idx,
                    "timestamp_s": t_s,
                    "timestamp_source": "video_pts",
                    "width": 1280,
                    "height": 720,
                    "tracks": [
                        {
                            "track_id": 1, "class_id": 2, "class_name": "car",
                            "category": "vehicle", "confidence": 0.9,
                            "bbox_xyxy": [620.0, v_y - 30.0, 660.0, v_y],
                            "anchor_xy": [640.0, v_y],
                            "anchor_type": "bbox_bottom_center", "observation": "detected",
                        },
                        {
                            "track_id": 2, "class_id": 0, "class_name": "person",
                            "category": "pedestrian", "confidence": 0.85,
                            "bbox_xyxy": [p_x - 10.0, p_y - 40.0, p_x + 10.0, p_y],
                            "anchor_xy": [p_x, p_y],
                            "anchor_type": "bbox_bottom_center", "observation": "detected",
                        },
                    ],
                }))
            tracks_path.write_text("\n".join(frames) + "\n", encoding="utf-8")

            out_dir = root / "replay_out"
            with mock.patch("analysis.pipeline.TrackingSession") as m_sess:
                self.assertEqual(
                    main(["--tracks", str(tracks_path), "--demo", "--output", str(out_dir)]),
                    0,
                )
            m_sess.assert_not_called()

            summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["status"], "ok")
            self.assertEqual(summary["input_mode"], "tracks_jsonl")
            self.assertIsNone(summary["annotated_output"])
            self.assertEqual(summary["frames_processed"], 10)
            self.assertGreater(summary["max_observed_speed_kmh"], 0.0)
            self.assertTrue(validate_run(out_dir)["valid"])

            # 非单调时间戳轨迹文件在初始化阶段即拒绝并写失败 summary.json
            bad_tracks = root / "bad_tracks.jsonl"
            bad_tracks.write_text("\n".join([frames[1], frames[0]]) + "\n", encoding="utf-8")
            calib = RoadCalibrator(
                [(0.0, 0.0), (100.0, 0.0), (100.0, 100.0), (0.0, 100.0)], 10.0, 10.0
            )
            bad_out = root / "bad_replay_out"
            with self.assertRaises(ValueError):
                ConflictPerceptionPipeline(calibrator=calib).process_tracks(bad_tracks, bad_out)
            bad_summary = json.loads((bad_out / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(bad_summary["status"], "failed")
            self.assertEqual(bad_summary["stop_reason"], "initialization")


class TestRealtimeNoRecordAndLatency(unittest.TestCase):
    """实时模式默认不录渲染视频 + 分阶段延迟埋点的回归测试。"""

    def _make_video(self, path: Path, frames: int = 3, size=(64, 64), fps: float = 25.0) -> None:
        import cv2
        import numpy as np

        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
        self.assertTrue(writer.isOpened())
        for _ in range(frames):
            writer.write(np.zeros((size[1], size[0], 3), np.uint8))
        writer.release()

    def _empty_session(self):
        from unittest import mock

        session = mock.Mock()
        session.retained_ids.return_value = set()
        frame_rec = mock.Mock()
        frame_rec.tracks = []
        session.process.return_value = frame_rec
        return session

    def test_record_video_false_writes_no_mp4_and_nulls_annotated_output(self):
        from unittest import mock

        from analysis.calibration import RoadCalibrator
        from analysis.pipeline import ConflictPerceptionPipeline

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            vpath = root / "v.mp4"
            self._make_video(vpath)
            calib = RoadCalibrator(
                [(10.0, 10.0), (60.0, 10.0), (60.0, 60.0), (10.0, 60.0)], 4.0, 4.0
            )
            pipe = ConflictPerceptionPipeline(calibrator=calib)
            with mock.patch("analysis.pipeline.TrackingSession", return_value=self._empty_session()), \
                 mock.patch("analysis.pipeline.cv2.VideoWriter") as m_writer:
                summary = pipe.process_video(vpath, root / "out", record_video=False)
            m_writer.assert_not_called()
            out_dir = root / "out"
            self.assertFalse((out_dir / "annotated_conflict.mp4").exists())
            self.assertIsNone(summary["annotated_output"])
            self.assertIs(summary["video_recorded"], False)
            self.assertEqual(summary["frames_processed"], 3)
            # 延迟埋点必须覆盖全部五段且样本数与帧数一致。
            self.assertEqual(
                set(summary["latency_ms"]), {"read", "infer", "analyze", "publish", "total"}
            )
            self.assertEqual(summary["latency_ms"]["total"]["samples"], 3)

    def test_record_video_default_keeps_mp4_for_file_sources(self):
        from unittest import mock

        from analysis.calibration import RoadCalibrator
        from analysis.pipeline import ConflictPerceptionPipeline

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            vpath = root / "v.mp4"
            self._make_video(vpath)
            calib = RoadCalibrator(
                [(10.0, 10.0), (60.0, 10.0), (60.0, 60.0), (10.0, 60.0)], 4.0, 4.0
            )
            pipe = ConflictPerceptionPipeline(calibrator=calib)
            with mock.patch("analysis.pipeline.TrackingSession", return_value=self._empty_session()):
                summary = pipe.process_video(vpath, root / "out")
            self.assertIs(summary["video_recorded"], True)
            self.assertEqual(summary["annotated_output"], str((root / "out" / "annotated_conflict.mp4").resolve()))
            self.assertTrue((root / "out" / "annotated_conflict.mp4").is_file())

    def test_latency_summary_percentiles_and_empty_samples(self):
        from analysis.pipeline import latency_summary

        stats = latency_summary({"total": [1.0, 2.0, 3.0, 4.0], "read": []})
        self.assertEqual(stats["total"]["samples"], 4)
        self.assertAlmostEqual(stats["total"]["p50_ms"], 2.5, places=2)
        self.assertGreater(stats["total"]["p95_ms"], stats["total"]["p50_ms"])
        self.assertEqual(stats["read"]["p50_ms"], 0.0)
        self.assertEqual(stats["read"]["samples"], 0)

    def test_capture_buffer_shrunk_for_live_sources(self):
        from unittest import mock

        from analysis import pipeline as pipeline_mod

        cap = mock.Mock()
        pipeline_mod._shrink_capture_buffer(cap)
        args, _ = cap.set.call_args
        self.assertEqual(args, (pipeline_mod.cv2.CAP_PROP_BUFFERSIZE, 1))
        # 后端不支持该属性时抛错不得向上传播
        cap.set.side_effect = RuntimeError("unsupported")
        pipeline_mod._shrink_capture_buffer(cap)
        pipeline_mod._shrink_capture_buffer(None)


if __name__ == "__main__":
    unittest.main()
