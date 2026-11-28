# -*- coding: utf-8 -*-
"""
校园道路车辆—行人冲突感知与测速预警命令行执行入口
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

from detection.core import DEFAULT_WEIGHTS
from tracking.core import DEFAULT_TRACKER
from .batch import analyze_directory
from .calibration import RoadCalibrator
from .pipeline import ConflictPerceptionPipeline, is_live_source
from .policy import DEFAULT_OBJECT_POLICY_CONFIG


def main(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(
        description="校园道路车辆—行人冲突感知与 30 km/h 测速预警系统"
    )
    parser.add_argument(
        "--source",
        type=str,
        default=None,
        help="输入视频路径、视频目录、本地摄像头索引(如 0)或实时流 URL(如 rtsp://...)",
    )
    parser.add_argument(
        "--tracks",
        type=str,
        default=None,
        help="已有 tracks.jsonl 路径（离线复盘测速与 TTC，无需重跑检测跟踪）",
    )
    parser.add_argument(
        "--calib",
        type=str,
        default="configs/calibration.yaml",
        help="道路空间单应性标定配置文件路径 (YAML)",
    )
    parser.add_argument(
        "--weights",
        type=str,
        default=str(DEFAULT_WEIGHTS),
        help="YOLOv8 检测权重路径 (默认 checkpoints/yolo/yolov8n.pt 或 weights/yolov8n.pt)",
    )
    parser.add_argument(
        "--tracker",
        type=str,
        default=str(DEFAULT_TRACKER),
        help="ByteTrack 配置文件路径 (默认 configs/bytetrack.yaml)",
    )
    parser.add_argument(
        "--object-policy",
        type=str,
        default=str(DEFAULT_OBJECT_POLICY_CONFIG),
        help="车辆类别与安全半径策略 YAML",
    )
    parser.add_argument(
        "--speed-limit",
        type=float,
        default=30.0,
        help="校园道路限速阈值 (km/h)，默认 30.0",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="输出结果保存目录 (默认 runs/analysis/run-*)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="计算设备 (cpu 或 GPU 编号如 0)",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=None,
        help="检测置信度阈值",
    )
    parser.add_argument(
        "--iou",
        type=float,
        default=0.7,
        help="NMS IoU 阈值 (0~1]，默认 0.7",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="YOLOv8 推理输入尺寸 (像素)，默认 640",
    )
    parser.add_argument(
        "--zone-margin",
        type=float,
        default=2.0,
        help="标定监测区外推边界裕度 (米)，默认 2.0",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="最大处理帧数限制 (测试用)，0 表示零帧",
    )
    parser.add_argument(
        "--ema-alpha",
        type=float,
        default=0.35,
        help="速度 EMA 平滑系数 (0~1)，越小越平滑、响应越慢，默认 0.35",
    )
    parser.add_argument(
        "--window",
        type=int,
        default=8,
        help="测速滑窗帧数，默认 8",
    )
    parser.add_argument(
        "--window-s",
        type=float,
        default=None,
        help="测速滑窗时长 (秒)，按视频 FPS 自动换算帧数；设置后覆盖 --window",
    )
    parser.add_argument(
        "--ttc-critical",
        type=float,
        default=1.8,
        help="紧急碰撞预警 TTC 阈值 (秒)，默认 1.8",
    )
    parser.add_argument(
        "--ttc-caution",
        type=float,
        default=3.5,
        help="注意预警 TTC 阈值 (秒)，默认 3.5",
    )
    parser.add_argument(
        "--horizon",
        type=float,
        default=3.5,
        help="轨迹外推预测视界 (秒)，默认 3.5",
    )
    parser.add_argument(
        "--parked-speed",
        type=float,
        default=0.1,
        help="判定持续静止/泊车的速度阈值 (m/s)，默认 0.1",
    )
    parser.add_argument(
        "--parked-frames",
        type=int,
        default=None,
        help="连续多少帧低于 --parked-speed 判定为静止车辆；不指定时按 --parked-seconds 生效",
    )
    parser.add_argument(
        "--parked-seconds",
        type=float,
        default=None,
        help="按秒指定静止确认时长，默认 3.0；设置后覆盖 --parked-frames",
    )
    parser.add_argument(
        "--alert-confirm",
        type=int,
        default=3,
        help="告警事件确认帧数：告警条件需连续满足 N 帧才开立事件，默认 3",
    )
    parser.add_argument(
        "--alert-confirm-s",
        type=float,
        default=None,
        help="按秒指定告警确认时长，按视频 FPS 换算帧数；设置后覆盖 --alert-confirm",
    )
    parser.add_argument(
        "--alert-cooldown",
        type=int,
        default=12,
        help="告警事件冷却帧数：告警消失未超过 N 帧复现视为同一事件，默认 12",
    )
    parser.add_argument(
        "--alert-cooldown-s",
        type=float,
        default=None,
        help="按秒指定告警冷却窗，按视频 FPS 换算帧数；设置后覆盖 --alert-cooldown",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=None,
        help="强制指定视频帧率；源视频缺少有效 FPS 时必须显式指定",
    )
    parser.add_argument(
        "--reliable-span-s",
        type=float,
        default=0.2,
        help="速度读数判定为可信所需的最小观测时间跨度 (秒)，默认 0.2",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="标定文件缺失时允许使用合成占位标定（仅演示，测速结果不可信）",
    )
    parser.add_argument(
        "--allow-legacy-calib",
        action="store_true",
        help="允许加载缺少 synthetic 溯源字段的旧版标定文件（默认拒绝，建议重新标定）",
    )
    parser.add_argument(
        "--parking-speed",
        type=float,
        default=5.0,
        help="停车区多边形内豁免冲突的最大车速 (km/h)，默认 5.0",
    )
    parser.add_argument(
        "--speed-model",
        type=str,
        choices=("ema", "kalman", "ctrv"),
        default="ema",
        help="物理测速模型：ema (滑窗差分+EMA，默认)、kalman (二维匀加速卡尔曼+雅可比协方差) 或 ctrv (恒定转弯速率与速度 EKF)",
    )
    parser.add_argument(
        "--conflict-model",
        type=str,
        choices=("cvm_circle", "obb_ssm"),
        default="cvm_circle",
        help="冲突研判模型：cvm_circle (等速圆包络，默认) 或 obb_ssm (OBB+MTTC+DRAC+PET)",
    )
    parser.add_argument(
        "--enable-stitching",
        action="store_true",
        help="开启短时遮挡断轨缝合 (TrackletStitcher)，跨 ID 切换保留轨迹与事件连续性",
    )
    parser.add_argument(
        "--include-cyclist-vru",
        action="store_true",
        help="将自行车与摩托车骑行者纳入弱势交通参与者 (VRU) 冲突研判",
    )
    parser.add_argument(
        "--compensate-anchor-bias",
        action="store_true",
        help="开启车辆 2D 底边锚点到几何中心的一阶视线偏置补偿",
    )
    parser.add_argument(
        "--live-drop-stale-frames",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="实时流模式下使用后台线程持续抓帧并丢弃积压旧帧，保持低延迟（默认开启，--no-live-drop-stale-frames 关闭）",
    )
    parser.add_argument(
        "--record-video",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="是否写出渲染视频：默认本地视频录制、实时流不录制（--record-video / --no-record-video 可强制）",
    )
    parser.add_argument(
        "--live-reconnect-attempts",
        type=int,
        default=-1,
        help="实时流断流后的最大连续重连次数：-1 无限重试（默认）、0 不重连、N 为有界次数",
    )
    parser.add_argument(
        "--live-reconnect-delay",
        type=float,
        default=1.0,
        help="实时流重连等待间隔 (秒)，默认 1.0",
    )
    parser.add_argument(
        "--live-stall-timeout",
        type=float,
        default=2.0,
        help="实时流取帧等待上限 (秒)，超时即视为断流并进入重连，默认 2.0",
    )
    parser.add_argument(
        "--async-publish",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="实时流把渲染/编码/推送放到独立线程（默认实时流开启、录像关闭）",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="是否开启本地桌面实时播放窗口",
    )
    args = parser.parse_args(argv)

    if args.conf is not None and (not math.isfinite(args.conf) or not (0 < args.conf <= 1)):
        parser.error("--conf 必须在 (0, 1] 区间")
    if not math.isfinite(args.iou) or not (0 < args.iou <= 1):
        parser.error("--iou 必须在 (0, 1] 区间")
    if args.imgsz <= 0:
        parser.error("--imgsz 必须是正整数")
    if not math.isfinite(args.zone_margin) or args.zone_margin < 0:
        parser.error("--zone-margin 必须为有限非负数")
    if not math.isfinite(args.ema_alpha) or not (0 < args.ema_alpha <= 1):
        parser.error("--ema-alpha 必须在 (0, 1] 区间")
    if args.window < 3:
        parser.error("--window 必须是 >= 3 的整数")
    if args.window_s is not None and (not math.isfinite(args.window_s) or args.window_s <= 0):
        parser.error("--window-s 必须为正数")
    if not (math.isfinite(args.ttc_critical) and math.isfinite(args.ttc_caution)
            and math.isfinite(args.horizon)
            and 0 < args.ttc_critical <= args.ttc_caution <= args.horizon):
        parser.error("TTC 阈值需满足 0 < --ttc-critical <= --ttc-caution <= --horizon")
    if not math.isfinite(args.parked_speed) or args.parked_speed <= 0:
        parser.error("--parked-speed 必须为正数")
    if args.parked_frames is not None and args.parked_frames < 1:
        parser.error("--parked-frames 必须是 >= 1 的整数")
    if args.parked_seconds is not None and (not math.isfinite(args.parked_seconds) or args.parked_seconds <= 0):
        parser.error("--parked-seconds 必须为正数")
    if args.alert_confirm < 1:
        parser.error("--alert-confirm 必须是 >= 1 的整数")
    if args.alert_confirm_s is not None and (
        not math.isfinite(args.alert_confirm_s) or args.alert_confirm_s <= 0
    ):
        parser.error("--alert-confirm-s 必须为有限正数")
    if args.alert_cooldown < 0:
        parser.error("--alert-cooldown 必须是 >= 0 的整数")
    if args.alert_cooldown_s is not None and (
        not math.isfinite(args.alert_cooldown_s) or args.alert_cooldown_s < 0
    ):
        parser.error("--alert-cooldown-s 必须为非负数")
    if args.fps is not None and (not math.isfinite(args.fps) or args.fps <= 0):
        parser.error("--fps 必须为有限正数")
    if not math.isfinite(args.reliable_span_s) or args.reliable_span_s < 0:
        parser.error("--reliable-span-s 必须为非负数")
    if args.max_frames is not None and args.max_frames < 0:
        parser.error("--max-frames 必须是 >= 0 的整数")
    if not math.isfinite(args.speed_limit) or args.speed_limit <= 0:
        parser.error("--speed-limit 必须为正数")
    if not math.isfinite(args.parking_speed) or args.parking_speed < 0:
        parser.error("--parking-speed 必须为有限非负数")
    if args.live_reconnect_attempts < -1:
        parser.error("--live-reconnect-attempts 必须是 >= -1 的整数（-1 表示无限重试）")
    if not math.isfinite(args.live_reconnect_delay) or args.live_reconnect_delay < 0:
        parser.error("--live-reconnect-delay 必须为有限非负数")
    if not math.isfinite(args.live_stall_timeout) or args.live_stall_timeout <= 0:
        parser.error("--live-stall-timeout 必须为有限正数")
    if args.source is None and args.tracks is None:
        parser.error("必须至少指定 --source 或 --tracks")
    # 提前拒绝空白路径字符串：Python 中 Path("") 等价于当前目录 '.'，
    # 若不拦截会把 --source "" 误判为对当前工作目录执行批量分析。
    if args.source is not None and not args.source.strip():
        parser.error("--source 不能为空")
    if args.tracks is not None and not args.tracks.strip():
        parser.error("--tracks 不能为空")
    if args.output is not None and not args.output.strip():
        parser.error("--output 不能为空")
    if not args.calib.strip():
        parser.error("--calib 不能为空")
    if not args.weights.strip():
        parser.error("--weights 不能为空")
    if not args.tracker.strip():
        parser.error("--tracker 不能为空")
    if not args.object_policy.strip():
        parser.error("--object-policy 不能为空")

    calib_path = Path(args.calib).expanduser().resolve()
    synthetic_calib = None
    if calib_path.exists():
        calibrator = RoadCalibrator.from_yaml(calib_path)
        if calibrator.synthetic_field_missing and not args.allow_legacy_calib:
            # 无溯源字段的旧文件无法区分实测/合成占位：旧版 --demo 产物
            # 可能借此绕过合成标定安全门，默认拒绝并要求显式确认
            parser.error(
                f"标定文件 {calib_path} 缺少 synthetic 溯源字段（旧版格式），"
                "无法确认其为实测标定；请用 python -m analysis.interactive_calibrator 重新标定，"
                "或显式加 --allow-legacy-calib 确认加载"
            )
        if calibrator.synthetic:
            if not args.demo:
                parser.error(
                    f"标定文件 {calib_path} 为合成占位标定 (synthetic: true)，仅供演示；"
                    "请用 python -m analysis.interactive_calibrator 实测标定，或显式加 --demo"
                )
            print("[!] 警告: 当前使用合成占位标定，物理测速与 TTC 结果不可信！")
    else:
        if not args.demo:
            parser.error(
                f"标定文件 {calib_path} 不存在。"
                "请先运行 python -m analysis.interactive_calibrator 实测标定，"
                "或显式加 --demo 使用合成占位标定（仅演示）"
            )
        # 合成标定仅供流程演示；其物理测速与 TTC 结果不可信。
        # 仅在内存中生成，留档写入运行输出目录，绝不写回正式标定路径
        print(f"[!] 警告: 标定文件 {calib_path} 不存在，自动生成的合成标定仅供流程演示，")
        print(f"[!] 其物理测速与 TTC 结果不可信！请先用 python -m analysis.interactive_calibrator 实测标定。")
        synthetic_calib = RoadCalibrator(
            image_points=[(400, 300), (880, 300), (1150, 680), (130, 680)],
            width_m=6.0,
            length_m=15.0,
            name="default_campus_road",
            synthetic=True,
        )
        calibrator = synthetic_calib

    # 仅在未指定 --tracks 且 --source 为本地普通目录时走目录批量运行器；
    # 推流 URL（rtsp/http）与摄像头数字索引一律视为实时流而非目录。
    out_dir = args.output
    source_is_dir = (
        args.tracks is None
        and args.source is not None
        and not is_live_source(args.source)
        and Path(args.source).expanduser().is_dir()
    )
    if not out_dir:
        import datetime
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        prefix = "batch" if source_is_dir else "run"
        out_dir = str((Path("runs") / "analysis" / f"{prefix}-{timestamp}").resolve())
    else:
        # 提前展开 '~' 并解析为绝对路径，避免在当前目录误建名为 '~' 的文件夹。
        out_dir = str(Path(out_dir).expanduser().resolve())

    def _save_synthetic_calib():
        # 仅在主流程成功完成且使用了内存合成标定时才将占位参数留档到输出目录。
        if synthetic_calib is not None:
            Path(out_dir).mkdir(parents=True, exist_ok=True)
            synthetic_calib.to_yaml(Path(out_dir) / "calibration.synthetic.yaml")

    # 静止确认时长解析（与 --window-s 同语义：秒级参数设置后覆盖帧级）：
    # 默认按 3.0s 秒级换算——原 8 帧（25fps 下仅 0.32s）会把礼让/排队
    # 中的临时停车误豁免为"泊车"
    if args.parked_seconds is not None:
        stationary_min_frames = args.parked_frames if args.parked_frames is not None else 8
        stationary_seconds = args.parked_seconds
    elif args.parked_frames is not None:
        stationary_min_frames = args.parked_frames
        stationary_seconds = None
    else:
        stationary_min_frames = 8
        stationary_seconds = 3.0

    pipeline_kwargs = dict(
        weights=args.weights,
        tracker_config=args.tracker,
        speed_limit_kmh=args.speed_limit,
        device=args.device,
        conf=args.conf,
        iou=args.iou,
        imgsz=args.imgsz,
        ema_alpha=args.ema_alpha,
        window_size=args.window,
        window_seconds=args.window_s,
        zone_margin_m=args.zone_margin,
        ttc_critical_s=args.ttc_critical,
        ttc_caution_s=args.ttc_caution,
        horizon_s=args.horizon,
        stationary_speed_ms=args.parked_speed,
        stationary_min_frames=stationary_min_frames,
        stationary_seconds=stationary_seconds,
        alert_confirm_frames=args.alert_confirm,
        alert_confirm_seconds=args.alert_confirm_s,
        alert_cooldown_frames=args.alert_cooldown,
        alert_cooldown_seconds=args.alert_cooldown_s,
        reliable_min_span_s=args.reliable_span_s,
        fps=args.fps,
        object_policy_config=args.object_policy,
        parking_zone_max_speed_kmh=args.parking_speed,
        speed_model=args.speed_model,
        conflict_model=args.conflict_model,
        enable_stitching=args.enable_stitching,
        include_cyclist_vru=args.include_cyclist_vru,
        compensate_anchor_bias=args.compensate_anchor_bias,
        live_drop_stale_frames=args.live_drop_stale_frames,
        live_reconnect_attempts=args.live_reconnect_attempts,
        live_reconnect_delay_s=args.live_reconnect_delay,
        live_stall_timeout_s=args.live_stall_timeout,
        record_video=args.record_video,
    )

    if source_is_dir:
        batch_summary = analyze_directory(
            args.source,
            calibrator=calibrator,
            output_dir=out_dir,
            max_frames=args.max_frames,
            show_window=args.show,
            **pipeline_kwargs,
        )
        _save_synthetic_calib()
        # 只要批量中有单段失败或中断（completed_with_errors / interrupted / stopped），均返回非零退出码。
        return 0 if batch_summary["status"] == "completed" else 1

    # 离线复盘模式 (--tracks) 跳过检测与跟踪，支持可选 --source 本地视频仅作同步画面叠加。
    pipeline = ConflictPerceptionPipeline(calibrator=calibrator, **pipeline_kwargs)
    if args.tracks is not None:
        pipeline.process_tracks(
            args.tracks,
            output_dir=out_dir,
            video_path=args.source,
            show_window=args.show,
            max_frames=args.max_frames,
        )
    else:
        pipeline.process_video(
            video_path=args.source,
            output_dir=out_dir,
            show_window=args.show,
            max_frames=args.max_frames,
            async_publish=args.async_publish,
        )
    _save_synthetic_calib()
    return 0


if __name__ == "__main__":
    sys.exit(main())
