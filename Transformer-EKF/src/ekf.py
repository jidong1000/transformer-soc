import numpy as np


SOC_TOLERANCE = 0.1


def _check_soc_bounds(soc, soc_min, soc_max, sample, stage):
    if not np.isfinite(soc) or not soc_min - SOC_TOLERANCE <= soc <= soc_max + SOC_TOLERANCE:
        raise ValueError(
            f'{stage} SOC at sample {sample} is {soc:.12g}. '
            f'Expected [{soc_min:g}, {soc_max:g}] with tolerance {SOC_TOLERANCE:g}.'
        )
    return np.clip(soc, soc_min, soc_max)


def ekf(delta_t, current, voltage, params, soc_list, ocv_list, soc_0):
    """按 MATLAB EKF.m 的一阶 RC 模型估计 SOC。

    current 以 A 为单位，放电为正。voltage 以 V 为单位。
    delta_t 包含 N-1 个采样间隔（秒），params 为 (R0, R1, C1, 容量 Ah)。
    SOC 和 OCV 表按 SOC 严格递增排列，SOC 用 0 到 1 的小数表示。
    返回一维数组 (校正后的 SOC, 校正前的预测端电压)。
    """
    delta_t = np.asarray(delta_t, dtype=float).ravel()
    current = np.asarray(current, dtype=float).ravel()
    voltage = np.asarray(voltage, dtype=float).ravel()
    soc_list = np.asarray(soc_list, dtype=float).ravel()
    ocv_list = np.asarray(ocv_list, dtype=float).ravel()
    r0, r1, c1, capacity_ah = np.asarray(params, dtype=float).ravel()

    if current.size == 0 or voltage.size != current.size or delta_t.size != current.size - 1:
        raise ValueError('current and voltage must have N samples, and delta_t must have N-1 samples.')
    soc_intervals = np.diff(soc_list)
    if soc_list.size < 2 or ocv_list.size != soc_list.size or not np.all(soc_intervals > 0):
        raise ValueError('SOC and OCV tables must have the same length and SOC must be strictly increasing.')

    soc_min, soc_max = soc_list[0], soc_list[-1]
    ocv_slopes = np.diff(ocv_list) / soc_intervals
    soc_est = np.empty_like(current)
    voltage_est = np.empty_like(voltage)
    soc_est[0] = _check_soc_bounds(soc_0, soc_min, soc_max, 1, 'Initial')
    polarization_voltage = 0.0
    voltage_est[0] = np.interp(soc_est[0], soc_list, ocv_list) - r0 * current[0]

    covariance = np.diag([0.02**2, 0.02**2])
    process_noise = np.diag([1e-16, 1e-6])
    measurement_variance = 0.01**2
    identity = np.eye(2)
    capacity_as = 3600 * capacity_ah
    time_constant = r1 * c1

    for k in range(1, current.size):
        dt = delta_t[k - 1]
        previous_current = current[k - 1]
        alpha = np.exp(-dt / time_constant)

        soc_prior = soc_est[k - 1] - previous_current * dt / capacity_as
        soc_prior = _check_soc_bounds(soc_prior, soc_min, soc_max, k + 1, 'Predicted')
        polarization_prior = alpha * polarization_voltage + (1 - alpha) * r1 * previous_current
        transition = np.diag([1.0, alpha])
        covariance = transition @ covariance @ transition.T + process_noise

        ocv = np.interp(soc_prior, soc_list, ocv_list)
        voltage_est[k] = ocv - r0 * current[k] - polarization_prior
        innovation = voltage[k] - voltage_est[k]

        interval = np.searchsorted(soc_list, soc_prior, side='right') - 1
        interval = min(interval, ocv_slopes.size - 1)
        observation = np.array([ocv_slopes[interval], -1.0])
        covariance_observation = covariance @ observation
        gain = covariance_observation / (observation @ covariance_observation + measurement_variance)

        soc_corrected = soc_prior + gain[0] * innovation
        soc_est[k] = _check_soc_bounds(soc_corrected, soc_min, soc_max, k + 1, 'Corrected')
        polarization_voltage = polarization_prior + gain[1] * innovation
        covariance = (identity - np.outer(gain, observation)) @ covariance

    return soc_est, voltage_est
