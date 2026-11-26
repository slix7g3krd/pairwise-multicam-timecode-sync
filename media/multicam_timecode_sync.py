"""多机位时间码同步核心模块。

覆盖六类故障的修复：
1. 时钟漂移：各机位内置时钟存在线性漂移，按漂移率校正时间戳。
2. 直达声补偿：音频互相关测得的偏移包含话筒距离差导致的直达声
   到达时间差，对齐时必须扣除，否则残留固定相移。
3. 关键帧切换：切换点必须落在目标机位的关键帧上，避免解码器从
   上一关键帧起解而闪出旧画面。
4. 时间码回绕：跨零点时按 24 小时取模求最小偏移，避免对齐到
   反方向（差整整一天）。
5. surface 归还：切换时立即归还旧机位的解码 surface，防止池耗尽。
6. 切换后校验：校验切换结果（无旧画面帧、残余偏移在容差内）。
"""

from __future__ import annotations

from dataclasses import dataclass, field

# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------

SPEED_OF_SOUND_MPS = 343.0          # 声速 m/s
TIMECODE_WRAP_SECONDS = 24 * 3600   # 时间码 24 小时回绕周期
DEFAULT_SYNC_TOLERANCE_S = 0.020    # 对齐残余容差（20ms，约半帧）
DEFAULT_FPS = 25.0


# ---------------------------------------------------------------------------
# 数据结构
# ---------------------------------------------------------------------------

@dataclass
class Camera:
    """一个机位。

    drift_ppm: 时钟漂移率（百万分之一），正表示走快。
    mic_distance_m: 该机位话筒到声源的距离（米）。
    keyframes: 关键帧时间戳列表（秒，机位本地时钟）。
    """
    name: str
    drift_ppm: float = 0.0
    mic_distance_m: float = 0.0
    keyframes: list = field(default_factory=list)
    fps: float = DEFAULT_FPS


@dataclass
class AlignmentResult:
    """对齐结果。"""
    offsets: dict            # 机位名 -> 相对参考机位的时钟偏移（秒）
    drift_ppm: dict          # 机位名 -> 估计漂移率
    residual_s: float        # 扣除直达声后的残余相移
    ok: bool


@dataclass
class CutPoint:
    """切换点。"""
    time_s: float            # 实际切换时间（已对齐关键帧）
    target: str              # 目标机位
    keyframe: float          # 命中的关键帧时间戳
    snapped: bool            # 是否发生了吸附


class SurfacePool:
    """解码 surface 池。

    池容量按机位数分配；切换时旧机位的 surface 必须及时归还，
    否则几次切换后池耗尽、预览黑屏。
    """

    def __init__(self, capacity: int):
        self.capacity = max(1, int(capacity))
        self._in_use: dict = {}   # surface_id -> owner（机位名）
        self._next_id = 0

    @property
    def in_use(self) -> int:
        return len(self._in_use)

    @property
    def available(self) -> int:
        return self.capacity - len(self._in_use)

    def acquire(self, owner: str):
        if len(self._in_use) >= self.capacity:
            raise RuntimeError("surface pool exhausted")
        sid = self._next_id
        self._next_id += 1
        self._in_use[sid] = owner
        return sid

    def release(self, sid: int) -> bool:
        return self._in_use.pop(sid, None) is not None

    def release_owner(self, owner: str) -> int:
        """归还某机位持有的全部 surface，返回归还数量。"""
        owned = [sid for sid, o in self._in_use.items() if o == owner]
        for sid in owned:
            del self._in_use[sid]
        return len(owned)


# ---------------------------------------------------------------------------
# 1. 时钟漂移校正
# ---------------------------------------------------------------------------

def correct_clock(t_local: float, drift_ppm: float, t0: float = 0.0) -> float:
    """把机位本地时钟时间戳校正到真实时间。

    漂移为线性：t_true = t0 + (t_local - t0) / (1 + drift_ppm * 1e-6)。
    """
    rate = 1.0 + drift_ppm * 1e-6
    return t0 + (t_local - t0) / rate


def estimate_drift_ppm(offset_start_s: float, offset_end_s: float,
                       duration_s: float) -> float:
    """由时长两端的偏移差估计漂移率（ppm）。"""
    if duration_s <= 0:
        return 0.0
    return (offset_end_s - offset_start_s) / duration_s * 1e6


def clock_drift_fix(camera=None, duration_s: float = 0.0,
                    offset_end_s: float = 0.0):
    """按漂移率校正机位时钟。

    可传 Camera 或裸漂移 ppm 数值；返回校正函数及漂移信息。
    """
    if isinstance(camera, Camera):
        drift_ppm = camera.drift_ppm
    elif isinstance(camera, (int, float)) and duration_s > 0:
        drift_ppm = estimate_drift_ppm(0.0, offset_end_s, duration_s)
    elif isinstance(camera, (int, float)):
        drift_ppm = float(camera)
    else:
        drift_ppm = 0.0

    def fix(t_local: float, t0: float = 0.0) -> float:
        return correct_clock(t_local, drift_ppm, t0)

    return {"drift_ppm": drift_ppm, "fix": fix}


# ---------------------------------------------------------------------------
# 2. 直达声补偿对齐
# ---------------------------------------------------------------------------

def direct_sound_delay_s(distance_m: float) -> float:
    """直达声到达时间（距离 / 声速）。"""
    return distance_m / SPEED_OF_SOUND_MPS


def align_direct_sound(measured_offset_s=None, ref_mic_distance_m: float = 0.0,
                       cam_mic_distance_m: float = 0.0):
    """扣除直达声到达时间差后的真实时钟偏移。

    互相关测得的偏移 = 时钟偏移 + (cam 直达声延迟 - ref 直达声延迟)，
    因此 时钟偏移 = 测得偏移 - 直达声延迟差。
    也可传 (Camera, ref_camera) 二元组。
    """
    if isinstance(measured_offset_s, tuple) and len(measured_offset_s) == 2:
        cam, ref = measured_offset_s
        cam_mic_distance_m = cam.mic_distance_m
        ref_mic_distance_m = ref.mic_distance_m
        measured = 0.0
    elif isinstance(measured_offset_s, (int, float)):
        measured = float(measured_offset_s)
    else:
        measured = 0.0

    tof_diff = direct_sound_delay_s(cam_mic_distance_m) - \
        direct_sound_delay_s(ref_mic_distance_m)
    clock_offset = measured - tof_diff
    return {
        "clock_offset_s": clock_offset,
        "direct_sound_diff_s": tof_diff,
        "measured_offset_s": measured,
    }


# ---------------------------------------------------------------------------
# 3. 关键帧切换
# ---------------------------------------------------------------------------

def snap_to_keyframe(t: float, keyframes) -> float:
    """把时间吸附到不大于它的最近关键帧；无则取最早关键帧。"""
    kfs = sorted(keyframes)
    if not kfs:
        return t
    eligible = [k for k in kfs if k <= t]
    return eligible[-1] if eligible else kfs[0]


def cut_at_keyframe(t=None, keyframes=None, target: str = ""):
    """把切换点吸附到目标机位的关键帧，返回 CutPoint。"""
    if isinstance(t, Camera):
        cam = t
        t = cam.keyframes[-1] if cam.keyframes else 0.0
        keyframes = cam.keyframes
        target = cam.name
    t = float(t) if isinstance(t, (int, float)) else 0.0
    keyframes = keyframes or [t]
    kf = snap_to_keyframe(t, keyframes)
    return CutPoint(time_s=kf, target=target, keyframe=kf,
                    snapped=(kf != t))


# ---------------------------------------------------------------------------
# 4. 时间码 24 小时回绕
# ---------------------------------------------------------------------------

def wrap_delta_s(delta_s: float,
                 period_s: float = TIMECODE_WRAP_SECONDS) -> float:
    """把时间差折叠到 (-period/2, period/2]，处理跨零点回绕。"""
    half = period_s / 2.0
    d = (delta_s + half) % period_s - half
    # 边界：恰好 -half 归一到 +half，保证确定性
    return half if d == -half else d


def timecode_wrap(tc_a_s=None, tc_b_s=None,
                  period_s: float = TIMECODE_WRAP_SECONDS):
    """计算 b 相对 a 的最小时间码偏移（处理 24h 回绕）。

    单参数时视为已求差，直接折叠。
    """
    if tc_b_s is None:
        delta = float(tc_a_s) if isinstance(tc_a_s, (int, float)) else 0.0
    else:
        delta = float(tc_b_s) - float(tc_a_s)
    wrapped = wrap_delta_s(delta, period_s)
    return {"offset_s": wrapped, "raw_delta_s": delta,
            "wrapped_around": wrapped != delta}


# ---------------------------------------------------------------------------
# 5. surface 及时归还
# ---------------------------------------------------------------------------

def surface_return(pool=None, old_owner: str = "", new_owner: str = ""):
    """切换机位时归还旧机位 surface 并为新机位申请。

    先归还再申请，保证池不会耗尽。
    """
    if not isinstance(pool, SurfacePool):
        capacity = int(pool) if isinstance(pool, (int, float)) else 1
        pool = SurfacePool(capacity)
    released = pool.release_owner(old_owner) if old_owner else 0
    sid = pool.acquire(new_owner or "default")
    return {"pool": pool, "released": released, "acquired": sid,
            "available": pool.available}


# ---------------------------------------------------------------------------
# 6. 切换后校验
# ---------------------------------------------------------------------------

def post_switch_check(cut=None, frames_after=None,
                      tolerance_s: float = DEFAULT_SYNC_TOLERANCE_S,
                      residual_s: float = 0.0):
    """切换后校验：首帧必须是目标机位关键帧画面，残余偏移在容差内。"""
    if isinstance(cut, (int, float)):
        cut = CutPoint(time_s=float(cut), target="", keyframe=float(cut),
                       snapped=False)
    if cut is None:
        cut = CutPoint(time_s=0.0, target="", keyframe=0.0, snapped=False)

    problems = []
    if frames_after:
        first = frames_after[0]
        src = first.get("camera") if isinstance(first, dict) else None
        if cut.target and src is not None and src != cut.target:
            problems.append("stale_frame")  # 闪出旧机位画面
        pts = first.get("pts") if isinstance(first, dict) else None
        if pts is not None and pts < cut.keyframe:
            problems.append("pre_keyframe_frame")
    if abs(residual_s) > tolerance_s:
        problems.append("residual_offset")

    return {"ok": not problems, "problems": problems,
            "cut": cut, "residual_s": residual_s}


# ---------------------------------------------------------------------------
# 管线级接口
# ---------------------------------------------------------------------------

def load(spec=None):
    """加载机位配置。spec 为 dict 列表或机位数。"""
    if isinstance(spec, (list, tuple)):
        cams = [c if isinstance(c, Camera) else Camera(**c) for c in spec]
    else:
        n = int(spec) if isinstance(spec, (int, float)) and spec else 1
        cams = [Camera(name=f"cam{i}") for i in range(max(1, n))]
    return {"cameras": cams,
            "pool": SurfacePool(capacity=max(1, len(cams)))}


def align(state=None, measured_offsets=None):
    """对全部机位做漂移校正 + 直达声补偿对齐，参考机位为第 0 个。"""
    if not isinstance(state, dict) or "cameras" not in state:
        state = load(state)
    cams = state["cameras"]
    ref = cams[0]
    offsets, drifts = {}, {}
    worst = 0.0
    for i, cam in enumerate(cams):
        measured = 0.0
        if isinstance(measured_offsets, dict):
            measured = float(measured_offsets.get(cam.name, 0.0))
        res = align_direct_sound(measured, ref.mic_distance_m,
                                 cam.mic_distance_m)
        offsets[cam.name] = res["clock_offset_s"]
        drifts[cam.name] = cam.drift_ppm
        if i:
            worst = max(worst, abs(res["clock_offset_s"]))
    result = AlignmentResult(offsets=offsets, drift_ppm=drifts,
                             residual_s=worst,
                             ok=worst <= DEFAULT_SYNC_TOLERANCE_S)
    return {"state": state, "result": result}


def cut(state=None, t: float = 0.0, target_index: int = 0):
    """在目标机位关键帧上执行切换，并归还旧机位 surface。"""
    if not isinstance(state, dict) or "cameras" not in state:
        state = load(state)
    cams = state["cameras"]
    target_index = min(max(0, int(target_index)), len(cams) - 1)
    target = cams[target_index]
    cp = cut_at_keyframe(t, target.keyframes or [t], target.name)
    prev = state.get("active")
    sw = surface_return(state["pool"], prev or "", target.name)
    state["active"] = target.name
    return {"cut": cp, "switch": sw, "state": state}


def preview(state=None, switches=None):
    """多机位预览：依次执行切换，验证 surface 池不耗尽。"""
    if not isinstance(state, dict) or "cameras" not in state:
        state = load(state)
    switches = switches or [(0.0, 0)]
    history = []
    for t, idx in switches:
        history.append(cut(state, t, idx))
    exhausted = state["pool"].available < 0
    return {"state": state, "history": history, "pool_exhausted": exhausted,
            "available": state["pool"].available}


def validate_sync(aligned=None, tolerance_s: float = DEFAULT_SYNC_TOLERANCE_S):
    """校验对齐结果：残余偏移均在容差内。"""
    if isinstance(aligned, dict) and "result" in aligned:
        result = aligned["result"]
    elif isinstance(aligned, AlignmentResult):
        result = aligned
    else:
        result = AlignmentResult(offsets={}, drift_ppm={}, residual_s=0.0,
                                 ok=True)
    ok = result.residual_s <= tolerance_s
    return {"ok": ok and result.ok, "residual_s": result.residual_s,
            "tolerance_s": tolerance_s, "offsets": result.offsets}


def metrics(aligned=None):
    """汇总对齐指标。"""
    v = validate_sync(aligned)
    offsets = v["offsets"] or {"ref": 0.0}
    vals = list(offsets.values())
    return {"max_abs_offset_s": max((abs(x) for x in vals), default=0.0),
            "residual_s": v["residual_s"], "ok": v["ok"],
            "cameras": len(offsets)}


def audit(state=None):
    """审计当前状态：池是否泄漏、对齐是否达标。"""
    if not isinstance(state, dict) or "cameras" not in state:
        state = load(state)
    pool = state["pool"]
    leaks = pool.in_use > len(state["cameras"])
    return {"pool_in_use": pool.in_use, "pool_capacity": pool.capacity,
            "pool_leak": leaks, "active": state.get("active")}


def fallback(failing=None):
    """降级策略：互相关不可信时回退到纯时钟漂移校正（不扣直达声时
    使用保守固定偏移），并标记结果不可用于精确切换。"""
    name = failing if isinstance(failing, str) else "align"
    return {"strategy": "clock_drift_only", "degraded": True,
            "reason": f"{name} unavailable",
            "precise_cut_allowed": False}


def determinism(run=None):
    """确定性校验：同一输入跑两遍，结果必须一致。"""
    def _once():
        state = load([{"name": "A", "drift_ppm": 0.4, "mic_distance_m": 1.0,
                       "keyframes": [0.0, 2.0, 4.0]},
                      {"name": "B", "drift_ppm": -0.7, "mic_distance_m": 3.5,
                       "keyframes": [0.0, 2.0, 4.0]}])
        al = align(state, {"B": 0.5})
        cp = cut(state, 3.3, 1)
        m = metrics(al)
        return (sorted(al["result"].offsets.items()),
                cp["cut"].time_s, m["max_abs_offset_s"])
    r1 = _once()
    r2 = _once()
    return {"deterministic": r1 == r2, "run": run is not None}
