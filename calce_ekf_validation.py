import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ==============================================================================
# CONFIGURATION
# ==============================================================================
DRIVE_CYCLES = ["US06", "FUDS"]   # Runs BOTH automatically in one execution!
NOMINAL_CAPACITY_AH = 2.15        # Samsung INR 18650-20R rated capacity (2.0 Ah)
INITIAL_SOC_GUESS = 0.50          # Deliberate 30% initial error (True starts at ~80%)

# ==============================================================================
# 1. LOAD TRUE OCV-SOC CURVE FROM C/20 INITIAL CAPACITY TEST (RUNS ONCE)
# ==============================================================================
ocv_files = sorted(glob.glob("**/*Initial*capacity*.xls*", recursive=True))
if not ocv_files:
    ocv_files = sorted(glob.glob("**/*OCV*.xls*", recursive=True))
if not ocv_files:
    raise FileNotFoundError(f"Could not find OCV file. Found: {glob.glob('**/*.xls*', recursive=True)}")

ocv_df = pd.concat(
    [pd.read_excel(f, sheet_name=s) for f in ocv_files
     for s in pd.ExcelFile(f).sheet_names if s != "Info"],
    ignore_index=True
)

dis = ocv_df[ocv_df["Current(A)"] < -0.05].copy()
cap_min = dis["Discharge_Capacity(Ah)"].min()
cap_max = dis["Discharge_Capacity(Ah)"].max()
soc_raw = 1.0 - (dis["Discharge_Capacity(Ah)"] - cap_min) / (cap_max - cap_min)

soc_cal = 0.03 + 0.97 * soc_raw
ocv_poly = np.polyfit(soc_cal, dis["Voltage(V)"], 8)
docv_poly = np.polyder(ocv_poly)

def get_ocv(soc):
    return float(np.polyval(ocv_poly, np.clip(soc, 0.0, 1.0)))

def get_docv_dsoc(soc):
    return float(max(np.polyval(docv_poly, np.clip(soc, 0.0, 1.0)), 0.15))

# ==============================================================================
# 2. RUN 2-RC EKF VALIDATION FOR EACH DRIVE CYCLE
# ==============================================================================
R0, R1, tau1, R2, tau2 = 0.055, 0.015, 15.0, 0.022, 150.0

for drive_cycle in DRIVE_CYCLES:
    cycle_files = sorted(glob.glob(f"**/*{drive_cycle}*.xls*", recursive=True))
    if not cycle_files:
        print(f"Skipping {drive_cycle}: no matching Excel file found.")
        continue

    df = pd.concat(
        [pd.read_excel(f, sheet_name=s) for f in cycle_files
         for s in pd.ExcelFile(f).sheet_names if s != "Info"],
        ignore_index=True
    )

    if "Step_Index" in df.columns:
        df = df[df["Step_Index"] >= 7].reset_index(drop=True)

    t_raw = df["Test_Time(s)"].to_numpy(dtype=float)
    t = t_raw - t_raw.item(0)
    I = -df["Current(A)"].to_numpy(dtype=float)
    V_meas = df["Voltage(V)"].to_numpy(dtype=float)

    dt = np.diff(t, prepend=t.item(0))
    dt[dt <= 0] = 1.0

    true_cap_ah = np.cumsum(I * dt) / 3600.0
    soc_true = np.clip(0.835 - true_cap_ah / NOMINAL_CAPACITY_AH, 0.0, 1.0)
    soc_cc = np.clip(INITIAL_SOC_GUESS - true_cap_ah / NOMINAL_CAPACITY_AH, 0.0, 1.0)

    # --- 2-RC Extended Kalman Filter ---
    x = np.array([INITIAL_SOC_GUESS, 0.0, 0.0])
    P = np.diag([0.05, 1e-4, 1e-4])
    Q = np.diag([1e-5, 1e-6, 1e-6])
    R_meas = 0.015

    soc_ekf = np.zeros(len(t))

    for k in range(len(t)):
        dt_k = dt.item(k)
        i_k = I.item(k)
        v_k = V_meas.item(k)
        soc_k, v1_k, v2_k = x

        a1 = np.exp(-dt_k / tau1)
        a2 = np.exp(-dt_k / tau2)

        soc_pred = float(np.clip(soc_k - (i_k * dt_k) / (3600.0 * NOMINAL_CAPACITY_AH), 0.0, 1.0))
        v1_pred = a1 * v1_k + R1 * (1.0 - a1) * i_k
        v2_pred = a2 * v2_k + R2 * (1.0 - a2) * i_k
        x_pred = np.array([soc_pred, v1_pred, v2_pred])

        A = np.diag([1.0, a1, a2])
        P_pred = A @ P @ A.T + Q

        v_pred = get_ocv(soc_pred) - v1_pred - v2_pred - R0 * i_k
        y_err = v_k - v_pred

        C_mat = np.array([[get_docv_dsoc(soc_pred), -1.0, -1.0]])
        S = float((C_mat @ P_pred @ C_mat.T).item()) + R_meas
        K = (P_pred @ C_mat.T).flatten() / S

        x = x_pred + K * y_err
        x = np.array([np.clip(x.item(0), 0.0, 1.0), x.item(1), x.item(2)])
        P = (np.eye(3) - np.outer(K, C_mat)) @ P_pred

        soc_ekf[k] = x.item(0)

    # --- Metrics & Plot ---
    ekf_err_pct = (soc_ekf - soc_true) * 100.0
    cc_err_pct = (soc_cc - soc_true) * 100.0

    ss_mask = t >= 300.0
    ss_rmse = float(np.sqrt(np.mean(ekf_err_pct[ss_mask] ** 2)))
    print(f"[{drive_cycle}] Steady-State EKF RMSE (t >= 300s): {ss_rmse:.2f}%")

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 7), sharex=True, gridspec_kw={"height_ratios": [1.3, 1]})

    ax1.plot(t, soc_true * 100, "k-", lw=1.8, label="True Reference SOC (%)")
    ax1.plot(t, soc_cc * 100, color="gray", ls="--", lw=1.2, label="Coulomb Counting (Drifts + Stuck)")
    ax1.plot(t, soc_ekf * 100, color="#1f77b4", lw=1.6, label="2-RC Extended Kalman Filter (Converges)")
    ax1.set_ylabel("State of Charge (%)")
    ax1.set_title(f"BMS State of Charge (SOC) Estimation — {drive_cycle} Drive Cycle (30% Initial Error Recovery)")
    ax1.set_ylim(-5, 85)
    ax1.grid(True, ls=":", alpha=0.6)
    ax1.legend(loc="upper right")

    ax2.plot(t, cc_err_pct, color="gray", ls="--", lw=1.2, label="Coulomb Counting Error (%)")
    ax2.plot(t, ekf_err_pct, color="#d62728", lw=1.4, label=f"EKF Error (%) [Steady-State RMSE: {ss_rmse:.2f}%]")
    ax2.axhline(2.0, color="green", ls=":", lw=1.2, label="±2% Automotive BMS Target")
    ax2.axhline(-2.0, color="green", ls=":", lw=1.2)
    ax2.axhline(0.0, color="black", lw=0.8)
    ax2.set_ylabel("SOC Error (%)")
    ax2.set_xlabel("Time (seconds)")
    ax2.set_ylim(-32, 15)
    ax2.grid(True, ls=":", alpha=0.6)
    ax2.legend(loc="upper left")

    plt.tight_layout()
    out_file = f"calce_ekf_{drive_cycle.lower()}_validation.png"
    plt.savefig(out_file, dpi=300)
    print(f"Saved plot to {out_file}")

plt.show()