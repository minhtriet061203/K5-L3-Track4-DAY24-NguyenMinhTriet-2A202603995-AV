"""Day 24 · Nhánh AV · Phần bạn tự viết (TODO 1–8 và BONUS).

Mỗi TODO nằm giữa hai dòng ``# BEGIN TODO n`` / ``# END TODO n``. Chỉ sửa phần thân giữa hai dòng
đó; chữ ký hàm, docstring và tên hàm giữ nguyên vì ``scaffold.py``, ``experiments.py`` và bộ test gọi
đúng các tên này.

Quy ước dùng chung:

* trạng thái mục tiêu ``x4 = [x, y, vx, vy]`` trong hệ toạ độ thế giới (mô hình vận tốc không đổi, CV);
* tư thế xe ego ``ego = (ex, ey, eyaw, evx, evy)`` (vị trí, hướng, vận tốc trong hệ thế giới);
* radar đo ``[r, bearing, range_rate]``, camera đo ``[r, bearing]``; bearing đo so với hướng xe ego,
  dương ngược chiều kim đồng hồ, luôn gói về ``[-pi, pi)``;
* dự đoán quỹ đạo cho 12 thời điểm 0.5, 1.0, …, 6.0 s (``HORIZONS``).

Chỉ dùng NumPy (và các hàm tiện ích có sẵn trong ``avsim``).
"""
from __future__ import annotations

import copy
import math

import numpy as np

from avsim.assign import hungarian_numpy
from avsim.metrics import chi2_ppf

__all__ = [
    "HORIZONS", "wrap_angle",
    "cv_transition", "process_noise",
    "h_polar", "H_polar", "joseph_update",
    "nis_statistic", "nis_consistency", "innovation_whiteness",
    "gate_and_associate",
    "estimate_time_offset",
    "predict_cv", "estimate_turn_rate", "predict_ctrv",
    "predict_multimodal", "brier_min_fde",
    "diagnose",
    "ci_fuse", "oosm_reprocess", "cusum",
]

HORIZONS = np.arange(1, 13) * 0.5  # 0.5 … 6.0 s


def wrap_angle(a):
    """Gói góc (rad) về ``[-pi, pi)``; nhận số hoặc mảng."""
    return (np.asarray(a, float) + math.pi) % (2 * math.pi) - math.pi


# =============================================================================== TODO 1
def cv_transition(dt: float) -> np.ndarray:
    """Ma trận chuyển trạng thái F (4×4) của mô hình vận tốc không đổi sau bước ``dt`` giây.

    ``x_{k+1} = F x_k`` với ``x = [x, y, vx, vy]``.
    """
    # BEGIN TODO 1
    dt = float(dt)
    return np.array([[1.0, 0.0, dt, 0.0],
                     [0.0, 1.0, 0.0, dt],
                     [0.0, 0.0, 1.0, 0.0],
                     [0.0, 0.0, 0.0, 1.0]])
    # END TODO 1


def process_noise(dt: float, sigma_a: float) -> np.ndarray:
    """Nhiễu quá trình Q (4×4) của mô hình gia tốc trắng rời rạc.

    Gia tốc là nhiễu trắng độ lệch chuẩn ``sigma_a`` (m/s²) trên mỗi trục, giữ không đổi trong bước
    ``dt``. Với ``q = sigma_a²``: khối vị trí ``q dt⁴/4``, khối chéo vị trí–vận tốc ``q dt³/2``,
    khối vận tốc ``q dt²``; hai trục x, y độc lập. Q phải đối xứng và nửa xác định dương.
    """
    # BEGIN TODO 1
    dt = float(dt)
    q = float(sigma_a) ** 2
    q_pp, q_pv, q_vv = q * dt**4 / 4.0, q * dt**3 / 2.0, q * dt**2
    Q = np.zeros((4, 4))
    for i in (0, 1):  # trục x (0, 2) và trục y (1, 3) độc lập
        Q[i, i] = q_pp
        Q[i, i + 2] = Q[i + 2, i] = q_pv
        Q[i + 2, i + 2] = q_vv
    return Q
    # END TODO 1


# =============================================================================== TODO 2
def h_polar(x4, ego, m: int = 3) -> np.ndarray:
    """Phép đo dự đoán của radar (``m = 3``) hoặc camera (``m = 2``) cho trạng thái ``x4``.

    Returns:
        ``[r, bearing, range_rate][:m]`` với ``r`` khoảng cách ego–mục tiêu, ``bearing`` góc nhìn so với
        hướng xe ego (đã gói về ``[-pi, pi)``), ``range_rate`` vận tốc tương đối chiếu lên đường ngắm.
    """
    # BEGIN TODO 2
    x, y, vx, vy = (float(v) for v in np.asarray(x4, float)[:4])
    ex, ey, eyaw, evx, evy = (float(v) for v in ego[:5])
    dx, dy = x - ex, y - ey
    r = math.hypot(dx, dy)
    bearing = float(wrap_angle(math.atan2(dy, dx) - eyaw))
    rr = ((vx - evx) * dx + (vy - evy) * dy) / max(r, 1e-9)
    return np.array([r, bearing, rr])[:m]
    # END TODO 2


def H_polar(x4, ego, m: int = 3) -> np.ndarray:
    """Jacobian ``∂h/∂x`` (m×4) của :func:`h_polar` tại ``x4`` (đạo hàm giải tích, không sai phân)."""
    # BEGIN TODO 2
    x, y, vx, vy = (float(v) for v in np.asarray(x4, float)[:4])
    ex, ey, eyaw, evx, evy = (float(v) for v in ego[:5])
    dx, dy = x - ex, y - ey
    r2 = max(dx * dx + dy * dy, 1e-18)
    r = math.sqrt(r2)
    r3 = r2 * r
    dvx, dvy = vx - evx, vy - evy
    H = np.zeros((3, 4))
    H[0] = [dx / r, dy / r, 0.0, 0.0]                      # ∂r
    H[1] = [-dy / r2, dx / r2, 0.0, 0.0]                   # ∂bearing
    H[2] = [dy * (dvx * dy - dvy * dx) / r3,               # ∂range_rate
            dx * (dvy * dx - dvx * dy) / r3,
            dx / r, dy / r]
    return H[:m]
    # END TODO 2


def joseph_update(x, P, z, z_hat, H, R, angle_index=1):
    """Một bước cập nhật EKF dạng Joseph.

    Args:
        x: Trạng thái trước cập nhật ``(n,)``.
        P: Hiệp phương sai trước cập nhật ``(n, n)``.
        z: Phép đo ``(m,)``.
        z_hat: Phép đo dự đoán ``h(x)`` ``(m,)``.
        H: Jacobian ``(m, n)``.
        R: Hiệp phương sai nhiễu đo ``(m, m)``.
        angle_index: Chỉ số thành phần góc trong phép đo cần gói về ``[-pi, pi)`` (``None`` nếu không có).

    Returns:
        ``(x_new, P_new, nu, S)``: trạng thái và hiệp phương sai sau cập nhật, innovation ``nu = z − z_hat``
        (đã gói góc) và hiệp phương sai innovation ``S = H P Hᵀ + R``. ``P_new`` phải đối xứng.
    """
    # BEGIN TODO 2
    x = np.asarray(x, float).copy()
    P = np.asarray(P, float).copy()
    H = np.asarray(H, float)
    R = np.asarray(R, float)
    nu = np.asarray(z, float) - np.asarray(z_hat, float)
    if angle_index is not None and angle_index < nu.shape[0]:
        nu[angle_index] = wrap_angle(nu[angle_index])
    S = H @ P @ H.T + R
    S = 0.5 * (S + S.T)
    K = np.linalg.solve(S, H @ P).T          # K = P Hᵀ S⁻¹ (S, P đối xứng)
    x_new = x + K @ nu
    A = np.eye(P.shape[0]) - K @ H
    P_new = A @ P @ A.T + K @ R @ K.T         # dạng Joseph: luôn đối xứng, nửa xác định dương
    P_new = 0.5 * (P_new + P_new.T)
    return x_new, P_new, nu, S
    # END TODO 2


# =============================================================================== TODO 3
def nis_statistic(nu, S) -> float:
    """Normalised innovation squared ``nuᵀ S⁻¹ nu`` (giải hệ, không nghịch đảo ma trận)."""
    # BEGIN TODO 3
    nu = np.asarray(nu, float).ravel()
    S = np.asarray(S, float)
    return float(nu @ np.linalg.solve(S, nu))
    # END TODO 3


def nis_consistency(nis, dof: int, alpha: float = 0.05) -> dict:
    """Kiểm tra một chuỗi NIS có phù hợp phân phối χ²(``dof``) không.

    Returns:
        dict ``mean`` (trung bình NIS), ``mean_per_dof`` (= mean/dof, kỳ vọng ≈ 1), ``lo``/``hi`` (biên
        hai phía mức ``alpha`` cho MỘT giá trị NIS, ví dụ dof = 2: [0.051, 7.378]), ``frac_inside`` (tỉ lệ
        giá trị nằm trong ``[lo, hi]``, kỳ vọng ≈ 1 − alpha) và ``n``. Bỏ qua giá trị NaN.
    """
    # BEGIN TODO 3
    v = np.asarray(nis, float).ravel()
    v = v[np.isfinite(v)]
    lo = float(chi2_ppf(alpha / 2.0, dof))
    hi = float(chi2_ppf(1.0 - alpha / 2.0, dof))
    n = int(v.size)
    if n == 0:
        return {"mean": float("nan"), "mean_per_dof": float("nan"), "lo": lo, "hi": hi,
                "frac_inside": float("nan"), "n": 0}
    mean = float(v.mean())
    return {"mean": mean, "mean_per_dof": mean / dof, "lo": lo, "hi": hi,
            "frac_inside": float(np.mean((v >= lo) & (v <= hi))), "n": n}
    # END TODO 3


def innovation_whiteness(nu, max_lag: int = 20) -> dict:
    """Kiểm tra innovation (chuẩn hoá, một chiều, theo thứ tự thời gian của MỘT track) có trắng không.

    Tự tương quan mẫu chuẩn hoá ``rho[k] = Σ e_t e_{t+k} / Σ e_t²`` (sau khi trừ trung bình) cho
    ``k = 1..max_lag``; với chuỗi trắng dài ``N``, mỗi ``rho[k]`` nằm trong ``±1.96/√N`` với xác suất ≈ 95 %.

    Returns:
        dict ``rho (max_lag,)``, ``bound``, ``n_outside`` (số lag vượt biên), ``white`` (``False`` khi
        ``n_outside >= 4`` trên 20 lag; tổng quát: ``n_outside >= ceil(0.2 · max_lag)``).
    """
    # BEGIN TODO 3
    e = np.asarray(nu, float).ravel()
    e = e[np.isfinite(e)]
    N = e.size
    rho = np.zeros(max_lag)
    bound = 1.96 / math.sqrt(N) if N > 0 else float("inf")
    if N > 1:
        e = e - e.mean()
        denom = float(e @ e)
        if denom > 0:
            for k in range(1, max_lag + 1):
                if k < N:
                    rho[k - 1] = float(e[:-k] @ e[k:]) / denom
    n_outside = int(np.sum(np.abs(rho) > bound))
    return {"rho": rho, "bound": bound, "n_outside": n_outside,
            "white": bool(n_outside < math.ceil(0.2 * max_lag))}
    # END TODO 3


# =============================================================================== TODO 4
def gate_and_associate(cost, gate: float):
    """Gating χ² rồi ghép tối ưu (Hungarian) giữa track và phép đo.

    Args:
        cost: ``(n_tracks, n_meas)`` khoảng cách Mahalanobis bình phương (có thể chứa ``inf``).
        gate: Ngưỡng chấp nhận, ví dụ ``chi2_ppf(0.99, m)`` (9.21 với m = 2, 11.34 với m = 3).

    Returns:
        ``(pairs, unmatched_tracks, unmatched_meas)``: ``pairs`` là list ``(i_track, j_meas)``, chỉ gồm cặp
        có ``cost <= gate``; một cặp bị loại vì gate thì cả hai phía đều thành "chưa ghép". Ma trận có thể
        không vuông hoặc rỗng. Dùng ``avsim.assign.hungarian_numpy`` (không cần SciPy).
    """
    # BEGIN TODO 4
    C = np.asarray(cost, float)
    if C.ndim != 2:
        C = C.reshape(0, 0)
    n, m = C.shape
    if n == 0 or m == 0:
        return [], list(range(n)), list(range(m))
    inside = np.isfinite(C) & (C <= gate)
    # Cặp ngoài gate nhận cùng một chi phí rất lớn: không cặp nào trong gate bị "kéo" theo nó.
    big = 1e6 * (1.0 + float(gate)) * (n + m)
    C2 = np.where(inside, C, big)
    rows, cols = hungarian_numpy(C2)
    pairs = [(int(i), int(j)) for i, j in zip(rows, cols) if inside[i, j]]
    used_t = {i for i, _ in pairs}
    used_m = {j for _, j in pairs}
    return pairs, [i for i in range(n) if i not in used_t], [j for j in range(m) if j not in used_m]
    # END TODO 4


# =============================================================================== TODO 5
def estimate_time_offset(run, taus=None) -> dict:
    """Ước lượng độ trễ thêm ``tau`` (s) của một cảm biến bằng cách quét NIS.

    Args:
        run: Hàm ``run(tau) -> array`` trả về các giá trị NIS/dof của cảm biến cần kiểm tra (được giám sát
            thụ động, không kéo track) sau khi đã trừ ``tau`` khỏi time stamp của nó. ``scaffold.nis_scan_runner``
            tạo sẵn hàm này từ dữ liệu.
        taus: Các giá trị thử (s); mặc định 0, 0.05, …, 0.6.

    Returns:
        dict ``tau`` (ước lượng), ``taus`` và ``score`` (thống kê đã dùng cho từng ``tau``).

    Ý tưởng: dữ liệu cũ nhưng mang time stamp hiện tại làm mục tiêu trông như ở vị trí cũ, nên NIS lớn;
    trừ đúng ``tau`` thì innovation nhỏ nhất. Chọn ``tau`` cực tiểu hoá thống kê, rồi tinh chỉnh bằng
    parabol qua ba điểm quanh cực tiểu.
    """
    # BEGIN TODO 5
    if taus is None:
        taus = np.round(np.arange(0.0, 0.6 + 1e-9, 0.05), 6)
    taus = np.asarray(taus, float)
    score = []
    for tau in taus:
        v = np.asarray(run(float(tau)), float)
        v = v[np.isfinite(v)]
        score.append(float(np.mean(v)) if v.size else float("inf"))
    score = np.asarray(score)
    k = int(np.argmin(score))
    tau_hat = float(taus[k])
    # Tinh chỉnh parabol qua ba điểm quanh cực tiểu (chỉ khi cực tiểu nằm bên trong lưới).
    if 0 < k < len(taus) - 1 and np.all(np.isfinite(score[k - 1:k + 2])):
        x0, x1, x2 = taus[k - 1:k + 2]
        y0, y1, y2 = score[k - 1:k + 2]
        denom = (x0 - x1) * (x0 - x2) * (x1 - x2)
        a = (x2 * (y1 - y0) + x1 * (y0 - y2) + x0 * (y2 - y1)) / denom
        b = (x2 * x2 * (y0 - y1) + x1 * x1 * (y2 - y0) + x0 * x0 * (y1 - y2)) / denom
        if a > 0:
            tau_hat = float(np.clip(-b / (2 * a), x0, x2))
    return {"tau": tau_hat, "taus": taus.tolist(), "score": score.tolist()}
    # END TODO 5


# =============================================================================== TODO 6
def predict_cv(x4, times=HORIZONS) -> np.ndarray:
    """Dự đoán vận tốc không đổi: vị trí ``(H, 2)`` tại các thời điểm ``times``."""
    # BEGIN TODO 6
    x4 = np.asarray(x4, float)
    t = np.asarray(times, float).reshape(-1, 1)
    return x4[None, :2] + t * x4[None, 2:4]
    # END TODO 6


def estimate_turn_rate(vel_hist, dt: float, window: float = 1.0) -> float:
    """Tốc độ quay ω (rad/s) từ lịch sử vận tốc ``(n, 2)`` cách nhau ``dt`` giây.

    Lấy thay đổi hướng (đã gói góc) giữa mẫu cuối và mẫu cách đó ``window`` giây, chia cho thời gian.
    Trả 0 khi lịch sử quá ngắn hoặc một trong hai tốc độ < 1 m/s (hướng không xác định).
    """
    # BEGIN TODO 6
    v = np.asarray(vel_hist, float).reshape(-1, 2)
    k = int(round(window / dt))
    if k < 1 or len(v) <= k:
        return 0.0
    a, b = v[-1 - k], v[-1]
    if math.hypot(*a) < 1.0 or math.hypot(*b) < 1.0:
        return 0.0
    dyaw = float(wrap_angle(math.atan2(b[1], b[0]) - math.atan2(a[1], a[0])))
    return dyaw / (k * dt)
    # END TODO 6


def predict_ctrv(x4, omega: float, tau: float = 3.0, times=HORIZONS) -> np.ndarray:
    """Dự đoán tốc độ quay và vận tốc không đổi (CTRV), ω giảm dần với hằng số thời gian ``tau``.

    Hướng ``yaw(t) = yaw0 + ω·tau·(1 − e^{−t/tau})`` (``tau = inf`` là CTRV sách giáo khoa), tốc độ giữ
    nguyên; tích phân số bước 0.05 s (điểm giữa). Với ω = 0 kết quả trùng :func:`predict_cv`.

    Returns:
        ``(H, 2)`` vị trí.
    """
    # BEGIN TODO 6
    x4 = np.asarray(x4, float)
    times = np.asarray(times, float)
    speed = math.hypot(x4[2], x4[3])
    if speed < 1e-9 or omega == 0.0:
        return predict_cv(x4, times)
    yaw0 = math.atan2(x4[3], x4[2])

    def yaw_at(t):
        if math.isinf(tau):
            return yaw0 + omega * t
        return yaw0 + omega * tau * (1.0 - math.exp(-t / tau))

    out = np.zeros((len(times), 2))
    px, py, t_cur = float(x4[0]), float(x4[1]), 0.0
    for i, T in enumerate(times):
        n_sub = max(int(math.ceil((T - t_cur) / 0.05 - 1e-9)), 0)
        if n_sub:
            h = (T - t_cur) / n_sub
            for _ in range(n_sub):
                yaw = yaw_at(t_cur + 0.5 * h)      # điểm giữa
                px += speed * h * math.cos(yaw)
                py += speed * h * math.sin(yaw)
                t_cur += h
        out[i] = (px, py)
    return out
    # END TODO 6


# =============================================================================== TODO 7
def predict_multimodal(x4, road, times=HORIZONS, t_change: float = 3.5, prior=(0.8, 0.1, 0.1),
                       v_lat: float = 0.6, sigma_vd: float = 0.4):
    """Ba mode bám làn: giữ làn, đổi sang làn trái, đổi sang làn phải.

    Chiếu ``x4`` lên đường (``road.project`` → ``s, d, ryaw``), tách vận tốc dọc ``vs`` và ngang ``vd``.
    Mỗi mode đi dọc đường với ``s + vs·t`` và dịch ngang theo đa thức bậc 5 (smoothstep
    ``u³(10 − 15u + 6u²)``, ``u = min(t/T, 1)``) từ ``d`` hiện tại tới tâm làn đích:

    * mode 0 giữ làn: tâm làn hiện tại, ``T = 2`` s;
    * mode 1 đổi trái (làn chỉ số lớn hơn, ``d`` dương hơn), ``T = t_change``;
    * mode 2 đổi phải, ``T = t_change``.

    Xác suất: ``prior`` nhân với hợp lý Gauss của ``vd`` (trung bình 0, ``+v_lat``, ``−v_lat``; độ lệch
    ``sigma_vd``), rồi chuẩn hoá. Làn không tồn tại có xác suất 0 (mode đó trùng mode giữ làn).

    Returns:
        ``(modes (3, H, 2), prob (3,))`` với ``prob.sum() == 1``.
    """
    # BEGIN TODO 7
    x4 = np.asarray(x4, float)
    times = np.asarray(times, float)
    s0, d0, ryaw = road.project(float(x4[0]), float(x4[1]))
    c, s = math.cos(ryaw), math.sin(ryaw)
    vs = float(x4[2] * c + x4[3] * s)
    vd = float(-x4[2] * s + x4[3] * c)
    lane = int(road.lane_index(d0))
    targets = (lane, lane + 1, lane - 1)
    durations = (2.0, t_change, t_change)
    means = (0.0, v_lat, -v_lat)
    ss = s0 + vs * times
    modes = np.zeros((3, len(times), 2))
    like = np.zeros(3)
    for k in range(3):
        if 0 <= targets[k] < road.lanes:
            d_goal = float(road.lane_d(targets[k]))
            u = np.minimum(times / durations[k], 1.0)
            d = d0 + (d_goal - d0) * u**3 * (10 - 15 * u + 6 * u**2)
            xx, yy, _ = road.to_xy(ss, d)
            modes[k] = np.stack([xx, yy], axis=1)
            like[k] = prior[k] * math.exp(-0.5 * ((vd - means[k]) / sigma_vd) ** 2)
        else:
            modes[k] = modes[0]          # làn không tồn tại: trùng giữ làn, xác suất 0
    total = like.sum()
    prob = like / total if total > 0 else np.array([1.0, 0.0, 0.0])
    return modes, prob
    # END TODO 7


def brier_min_fde(modes, prob, gt) -> dict:
    """minFDE và brier-minFDE của một dự đoán đa mode.

    Args:
        modes: ``(M, H, 2)``.
        prob: ``(M,)`` xác suất các mode.
        gt: ``(H, 2)`` quỹ đạo thật.

    Returns:
        dict ``min_fde`` (sai số điểm cuối nhỏ nhất qua các mode), ``best`` (chỉ số mode đó) và
        ``brier_min_fde = min_fde + (1 − p_best)²``. Đổi xác suất thì brier đổi, minFDE không đổi.
    """
    # BEGIN TODO 7
    modes = np.asarray(modes, float)
    prob = np.asarray(prob, float)
    gt = np.asarray(gt, float)
    fde = np.linalg.norm(modes[:, -1, :] - gt[-1][None, :], axis=1)
    best = int(np.argmin(fde))
    min_fde = float(fde[best])
    return {"min_fde": min_fde, "best": best, "brier_min_fde": min_fde + (1.0 - float(prob[best])) ** 2}
    # END TODO 7


# =============================================================================== TODO 8
def diagnose(meas: dict, rows: dict) -> dict:
    """Tìm cảm biến lỗi, loại lỗi và thời điểm bắt đầu.

    Args:
        meas: Luồng đo (``t``, ``sensor`` …) từ ``Scenario.measurements()``.
        rows: Innovation "bỏ-một-cảm-biến" (leave-one-out) theo mã cảm biến 0/1/2, do
            ``scaffold.loo_innovations`` tạo: mỗi phần tử là dict ``t (n,)`` (đã sắp xếp), ``nu (n, m)``
            innovation thô, ``sd (n, m)`` độ lệch chuẩn dự đoán, ``g (n, m)`` đạo hàm theo thời gian của
            phép đo dự đoán (dữ liệu cũ ``tau`` giây ≈ ``z_hat + tau·g``), ``z_hat (n, m)``.

    Returns:
        dict ``sensor`` (``'lidar' | 'radar' | 'camera'``), ``type`` (``'bias' | 'latency' | 'dropout'``),
        ``onset`` (s), ``score`` (> 1 là có lỗi), ``code`` (0/1/2), ``estimate`` (bias: dict ``bias (3,)``
        + ``scale``; latency: ``tau`` giây; dropout: ``None``) và ``candidates`` (mọi giả thuyết vượt ngưỡng,
        điểm giảm dần).

    Gợi ý thuật toán:

    1. dropout: khoảng trống > 1 s giữa hai time stamp liên tiếp của một cảm biến;
    2. với từng cảm biến, chuẩn hoá ``nn = nu/sd`` và ``gn = g/sd``; với mỗi onset ứng viên ``i`` (dùng
       tổng tích luỹ ngược) tính thống kê GLR "bias" ``|Σ nn|²/n`` và "latency" ``(Σ gn·nn)²/Σ|gn|²``
       (chỉ khi ``tau = Σ gn·nn / Σ|gn|²`` nằm trong (0.1, 1) s); chia cho ngưỡng báo động giả để được
       ``score``; lấy giả thuyết điểm cao nhất.
    """
    # BEGIN TODO 8
    names = ("lidar", "radar", "camera")
    # Ngưỡng báo động giả (hiệu chỉnh trên dữ liệu sạch, xem báo cáo): score = thống kê / ngưỡng.
    GAP_S = 1.0          # dropout: khoảng trống > 1 s
    TH_BIAS = 250.0      # GLR bias điểm đổi: sạch ≤ ~190, lỗi thật ≥ ~500
    TH_LAT = 250.0        # GLR latency: sạch ≤ ~90, lỗi thật ≥ ~550 (cùng ngưỡng để so được với bias)
    MIN_N = 30           # số mẫu tối thiểu sau onset
    cands = []

    # 1) dropout: khoảng trống giữa hai time stamp liên tiếp của từng cảm biến
    t_all = np.asarray(meas.get("t", []), float)
    s_all = np.asarray(meas.get("sensor", []))
    for code in range(3):
        ts = np.unique(t_all[s_all == code])
        if ts.size < 2:
            continue
        gaps = np.diff(ts)
        big = np.nonzero(gaps > GAP_S)[0]
        if big.size:
            cands.append({"sensor": names[code], "type": "dropout", "onset": float(ts[big[0]]),
                          "score": float(gaps.max() / GAP_S), "code": code, "estimate": None})

    # 2) GLR bias / latency trên innovation leave-one-out đã chuẩn hoá
    for code, rec in (rows or {}).items():
        code = int(code)
        t = np.asarray(rec["t"], float)
        nu = np.asarray(rec["nu"], float)
        sd = np.asarray(rec["sd"], float)
        g = np.asarray(rec["g"], float)
        if t.size < MIN_N:
            continue
        ok = np.isfinite(nu).all(1) & np.isfinite(sd).all(1) & np.isfinite(g).all(1) & (sd > 0).all(1)
        t, nu, sd, g = t[ok], nu[ok], sd[ok], g[ok]
        zh = np.asarray(rec["z_hat"], float)[ok]
        n = t.size
        if n < MIN_N:
            continue
        nn, gn = nu / sd, g / sd
        # tổng tích luỹ ngược: phần tử i = tổng từ i tới hết
        S_nn = np.cumsum(nn[::-1], axis=0)[::-1]
        S_gn = np.cumsum(np.sum(gn * nn, axis=1)[::-1])[::-1]
        S_gg = np.cumsum(np.sum(gn * gn, axis=1)[::-1])[::-1]
        cnt = np.arange(n, 0, -1, dtype=float)
        idx = np.arange(MIN_N, n - MIN_N + 1)          # cần đủ mẫu cả trước lẫn sau onset
        if idx.size == 0:
            continue
        # GLR bias dạng điểm đổi: |mean_sau − mean_trước|² · n₁n₂/n  (khử độ lệch sẵn có của cảm biến)
        tot = S_nn[0]
        after, before = S_nn[idx], tot[None, :] - S_nn[idx]
        n2, n1 = cnt[idx], n - cnt[idx]
        diff = after / n2[:, None] - before / n1[:, None]
        glr_b = np.sum(diff ** 2, axis=1) * n1 * n2 / n
        tau_i = S_gn[idx] / np.maximum(S_gg[idx], 1e-12)
        glr_l = np.where((tau_i > 0.1) & (tau_i < 1.0), S_gn[idx] ** 2 / np.maximum(S_gg[idx], 1e-12), 0.0)

        ib = int(idx[np.argmax(glr_b)])
        post, pre = slice(ib, None), slice(0, ib)
        bias = np.zeros(3)
        scale = 1.0
        if code == 2:  # camera: lệch bearing + hệ số tầm (range_scale), so với đoạn trước onset
            bias[1] = float(np.mean(nu[post, 1]) - np.mean(nu[pre, 1]))

            def ratio(sl):
                z_r = zh[sl, 0] + nu[sl, 0]
                return float(np.sum(z_r * zh[sl, 0]) / max(np.sum(zh[sl, 0] ** 2), 1e-12))
            scale = ratio(post) / max(ratio(pre), 1e-9)
        else:
            k = min(nu.shape[1], 2)
            bias[:k] = np.mean(nu[post, :k], axis=0) - np.mean(nu[pre, :k], axis=0)
        cands.append({"sensor": names[code], "type": "bias", "onset": float(t[ib]),
                      "score": float(glr_b.max() / TH_BIAS), "code": code,
                      "estimate": {"bias": bias, "scale": scale}})
        jl = int(np.argmax(glr_l))
        if glr_l[jl] > 0:
            il = int(idx[jl])
            cands.append({"sensor": names[code], "type": "latency", "onset": float(t[il]),
                          "score": float(glr_l[jl] / TH_LAT), "code": code, "estimate": float(tau_i[jl])})

    cands = sorted([c for c in cands if c["score"] > 1.0], key=lambda c: -c["score"])
    if not cands:
        return {"sensor": None, "type": None, "onset": None, "score": 0, "code": None,
                "estimate": None, "candidates": []}
    best = dict(cands[0])
    best["candidates"] = cands
    return best
    # END TODO 8


# =============================================================================== BONUS
def ci_fuse(xa, Pa, xb, Pb, n_grid: int = 101):
    """Covariance intersection (B1): hợp nhất hai ước lượng có tương quan chưa biết.

    ``P⁻¹ = ω Pa⁻¹ + (1 − ω) Pb⁻¹``, ``x = P (ω Pa⁻¹ xa + (1 − ω) Pb⁻¹ xb)``, chọn ``ω ∈ [0, 1]`` cực tiểu
    ``trace(P)`` (lưới ``n_grid`` điểm).

    Returns:
        ``(x, P, omega)``.
    """
    # BEGIN BONUS
    raise NotImplementedError("BONUS chưa làm")
    # END BONUS


def oosm_reprocess(history: list, scan: tuple):
    """Xử lý phép đo đến muộn (B2) bằng cách sắp xếp lại và chạy lại.

    Args:
        history: List các mục ``(t, sensor, z, ego, snapshot)`` đã xử lý, tăng dần theo ``t``;
            ``snapshot`` là bản sao tracker NGAY TRƯỚC khi xử lý mục đó.
        scan: ``(t, sensor, z, ego)`` của phép đo đến muộn (``t`` nhỏ hơn thời điểm hiện tại của tracker).

    Returns:
        ``(tracker, new_history)``: tracker sau khi đã chạy lại từ snapshot trước ``t`` với ``scan`` chèn
        đúng thứ tự, và lịch sử mới (snapshot được tạo lại cho các mục đã chạy lại). Dùng
        ``copy.deepcopy`` để sao tracker; mỗi mục chạy bằng ``tracker.predict(t)`` rồi
        ``tracker.update(sensor, t, z, ego)``.
    """
    # BEGIN BONUS
    raise NotImplementedError("BONUS chưa làm")
    # END BONUS


def cusum(s, nu: float = 1.5, h: float = 4.5):
    """CUSUM một phía (B3): ``g_k = max(0, g_{k-1} + s_k − nu)``, báo động khi ``g_k > h``.

    Args:
        s: Chuỗi thống kê (ví dụ NIS/dof theo thời gian).
        nu: Độ trôi cho phép (lớn hơn trung bình lúc bình thường, ≈ 1).
        h: Ngưỡng báo động (≈ 4–5).

    Returns:
        ``(g (n,), alarm_index)``; ``alarm_index`` là ``None`` nếu không báo động.
    """
    # BEGIN BONUS
    raise NotImplementedError("BONUS chưa làm")
        # END BONUS