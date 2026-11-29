import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import least_squares

# 1. Update these two filenames to match your unzipped CALCE INR 18650-20R files
OCV_FILE = "11_16_2015_low current OCV test_SP20-3.xls"
DST_FILE = "11_05_2015_SP20-2_DST_80SOC.xls"
NOMINAL_CAPACITY_AH = 2.15  # INR 18650-20R measured capacity

def load_arbin_excel(filepath):
    # Skip the 'Info' tab and automatically find the 'Channel_' data sheet
    xl = pd.ExcelFile(filepath)
    data_sheets = [s for s in xl.sheet_names if "Channel" in s]
    sheet = data_sheets[0] if data_sheets else 1
    df = pd.read_excel(filepath, sheet_name=sheet)
    df.columns = [str(c).strip() for c in df.columns]
    return df

# 2. Extract True OCV-SOC Curve from Low-Current OCV Test
ocv_df = load_arbin_excel(OCV_FILE)

# Filter for the slow C/20 discharge step (current around -0.1 A)
discharge_ocv = ocv_df[
    (ocv_df["Current(A)"] < -0.05) & (ocv_df["Current(A)"] > -0.25)
].reset_index(drop=True)

cap_ah = discharge_ocv["Discharge_Capacity(Ah)"].values
cap_ah = cap_ah - cap_ah[0]
soc_ocv = 0.03 + 0.97 * (1.0 - (cap_ah / cap_ah[-1]))
v_ocv = discharge_ocv["Voltage(V)"].values

# Fit an 8th-degree polynomial to represent OCV(SOC)
ocv_coeffs = np.polyfit(soc_ocv, v_ocv, deg=8)
ocv_func = np.poly1d(ocv_coeffs)

# 3. Load DST Drive Cycle for 2-RC Circuit Identification
dst_df = load_arbin_excel(DST_FILE)

# Automatically isolate the dynamic drive cycle (starts after initial CC-CV charge/rest)
# Dynamic cycling has rapid current direction changes, typically Step_Index >= 5
dyn_df = dst_df[dst_df["Step_Index"] >= 7].reset_index(drop=True)

time_s = dyn_df["Test_Time(s)"].values
dt_arr = np.diff(time_s, prepend=time_s[0])
dt_arr[0] = 1.0
dt_arr = np.clip(dt_arr, 0.01, 10.0)  # Guard against logging gaps

I_meas = dyn_df["Current(A)"].values
V_meas = dyn_df["Voltage(V)"].values

# Compute reference SOC via Coulomb Counting from the test's starting SOC
initial_soc = 0.835 if "80SOC" in DST_FILE else 1.00
SOC_true = initial_soc + np.cumsum(I_meas * dt_arr) / (3600.0 * NOMINAL_CAPACITY_AH)
SOC_true = np.clip(SOC_true, 0.0, 1.0)

# 4. Fit 2-RC Equivalent Circuit Parameters (R0, R1, C1, R2, C2)
def simulate_2rc(params, current, soc, dt_array):
    R0, R1, tau1, R2, tau2 = params
    n = len(current)
    v_pred = np.zeros(n)
    v1, v2 = 0.0, 0.0

    for k in range(n):
        dt = dt_array[k]
        a1 = np.exp(-dt / tau1)
        a2 = np.exp(-dt / tau2)

        # CALCE Arbin convention: discharge current is negative (< 0)
        v_pred[k] = ocv_func(soc[k]) + current[k] * R0 - v1 - v2

        v1 = a1 * v1 - R1 * (1 - a1) * current[k]
        v2 = a2 * v2 - R2 * (1 - a2) * current[k]

    return v_pred

x0 = [0.04, 0.015, 12.0, 0.025, 120.0]
bounds = ([0.005, 0.001, 1.0, 0.001, 10.0], [0.3, 0.3, 100.0, 0.3, 1500.0])

res = least_squares(
    lambda p: simulate_2rc(p, I_meas, SOC_true, dt_arr) - V_meas,
    x0,
    bounds=bounds
)

R0, R1, tau1, R2, tau2 = res.x
print("=== CALCE INR 18650-20R (25°C) IDENTIFIED PARAMETERS ===")
print(f"Ohmic Resistance (R0) : {R0*1000:.2f} mOhm")
print(f"Fast Branch (R1, C1)  : {R1*1000:.2f} mOhm | {tau1/R1:.1f} F (tau1 = {tau1:.1f} s)")
print(f"Slow Branch (R2, C2)  : {R2*1000:.2f} mOhm | {tau2/R2:.1f} F (tau2 = {tau2:.1f} s)")

V_sim = simulate_2rc(res.x, I_meas, SOC_true, dt_arr)
rmse_mv = np.sqrt(np.mean((V_meas - V_sim) ** 2)) * 1000
print(f"DST Voltage Fit RMSE  : {rmse_mv:.2f} mV")

# 5. Save Validation Plot
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 4.5))
ax1.plot(soc_ocv * 100, v_ocv, label="Measured C/20 Discharge", color="gray", alpha=0.6)
ax1.plot(soc_ocv * 100, ocv_func(soc_ocv), label="8th-Order Polynomial OCV", color="blue")
ax1.set_title("INR 18650-20R OCV-SOC Curve (25°C)")
ax1.set_xlabel("State of Charge (%)")
ax1.set_ylabel("Open-Circuit Voltage (V)")
ax1.legend()
ax1.grid(True, linestyle="--", alpha=0.5)

t_rel = time_s - time_s[0]
ax2.plot(t_rel, V_meas, label="Measured DST Voltage", color="black", linewidth=1)
ax2.plot(t_rel, V_sim, label="2-RC Model Voltage", color="crimson", alpha=0.85)
ax2.set_title(f"DST Voltage Validation (RMSE: {rmse_mv:.2f} mV)")
ax2.set_xlabel("Time (s)")
ax2.set_ylabel("Terminal Voltage (V)")
ax2.legend()
ax2.grid(True, linestyle="--", alpha=0.5)

fig.tight_layout()
fig.savefig("calce_2rc_validation.png", dpi=300)
print("Saved calce_2rc_validation.png successfully!")
