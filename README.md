
# EV BMS State of Charge (SOC) Estimation — 2-RC ECM & Extended Kalman Filter

A physics-informed Electric Vehicle (EV) Battery Management System (BMS) State of Charge (SOC) estimation pipeline built in Python and validated against experimental **Samsung INR 18650-20R (25°C)** drive-cycle datasets from the **CALCE Battery Research Group**.

---

## Key Validation Results

| Metric / Parameter | Validated Value | Engineering Benchmark |
| :--- | :--- | :--- |
| **US06 Highway Drive Cycle RMSE** | **2.00%** | Meets `≤ 2.0%` Automotive BMS Target |
| **FUDS Urban Drive Cycle RMSE** | **2.13%** | Near `2.0%` Target under dynamic stop-and-go |
| **Initial SOC Error Recovery** | **30% → < 2%** | Recovers from `50%` guess vs. `83.5%` true SOC |
| **DST Voltage Fit RMSE** | **41.50 mV** | Across full 3-hour dynamic pulse discharge |
| **Ohmic Resistance (R₀)** | **75.93 mΩ** | Identified via non-linear least squares (`scipy`) |
| **Fast Polarization (R₁, C₁, τ₁)** | **15.76 mΩ, 642.9 F** | τ₁ = 10.1 s (charge-transfer dynamics) |
| **Slow Polarization (R₂, C₂, τ₂)** | **123.01 mΩ, 3869.6 F** | τ₂ = 476.0 s (slow diffusion dynamics) |

---

## System Architecture & Methodology

### 1. OCV-SOC Characterization & 2-RC Parameter Identification
**File:** `calce_ocv_ecm.py`

- **Open-Circuit Voltage (OCV) Mapping:** Extracts the non-linear OCV-SOC relationship from low-rate (`C/20`) discharge data and fits an 8th-order polynomial \(V_{OCV}(SOC)\), along with its analytical derivative \(dV_{OCV}/dSOC\).

- **2-RC Equivalent Circuit Model (ECM):** Models terminal voltage dynamics using series ohmic resistance (R₀) and two RC parallel branches (\(R_1 \parallel C_1\) and \(R_2 \parallel C_2\)).

  \[
  V_t = V_{OCV}(SOC) - V_{RC1} - V_{RC2} - I \cdot R_0
  \]

- **Non-Linear Optimization:** Uses `scipy.optimize.least_squares` against the Dynamic Stress Test (DST) profile to identify physical time constants (τ₁ = 10.1 s, τ₂ = 476.0 s).

### 2. 2-RC Extended Kalman Filter (EKF)
**File:** `calce_ekf_validation.py`

- **State-Space Formulation:** Tracks the three-element state vector at each time step:

  \[
  x_k =
  \begin{bmatrix}
  SOC_k \\
  V_{RC1,k} \\
  V_{RC2,k}
  \end{bmatrix}
  \]

- **Predict-Update Fusion:** Combines discrete-time Coulomb counting with terminal voltage feedback by linearizing the measurement Jacobian at every step:

  \[
  C_k =
  \begin{bmatrix}
  \frac{dV_{OCV}}{dSOC} & -1 & -1
  \end{bmatrix}
  \]

- **Robustness vs. Open-Loop Coulomb Counting:** Corrects cumulative estimation errors using voltage feedback and demonstrates recovery from a deliberate **30% initialization error**.

---

## Experimental Validation Plots

### 1. OCV-SOC Curve & 2-RC Equivalent Circuit Identification (DST)

![OCV and 2-RC Model Validation](calce_2rc_validation.png)

### 2. US06 Highway Drive Cycle — EKF Convergence & Error

![US06 EKF Validation](calce_ekf_us06_validation.png)

### 3. FUDS Urban Drive Cycle — EKF Convergence & Error

![FUDS EKF Validation](calce_ekf_fuds_validation.png)

---

## Repository Structure

```text
EV-BMS-2RC-Extended-Kalman-Filter/
│
├── calce_ocv_ecm.py
│   └── OCV polynomial fitting & 2-RC parameter optimization (DST)
│
├── calce_ekf_validation.py
│   └── 2-RC Extended Kalman Filter SOC estimator (US06 & FUDS)
│
├── calce_2rc_validation.png
│   └── OCV-SOC curve and DST terminal voltage validation plot
│
├── calce_ekf_us06_validation.png
│   └── US06 highway cycle SOC tracking & error plot
│
├── calce_ekf_fuds_validation.png
│   └── FUDS urban cycle SOC tracking & error plot
│
└── README.md
    └── Project documentation and validation metrics
```

---

## How to Run Locally

### 1. Download the Dataset

Obtain the **Samsung INR 18650-20R (25°C)** test files:

- Initial Capacity
- Dynamic Stress Test (DST)
- US06 Drive Cycle
- FUDS Drive Cycle

Download the experimental datasets from the [CALCE Battery Data Archive](https://calce.umd.edu/battery-data).

Place the downloaded files in the project directory.

### 2. Install Dependencies

Run the following command in the VS Code terminal:

```bash
pip install numpy pandas scipy matplotlib openpyxl xlrd
```

### 3. Run Identification & EKF Validation

First, identify the OCV-SOC relationship and 2-RC ECM parameters:

```bash
python calce_ocv_ecm.py
```

Next, execute the Extended Kalman Filter validation:

```bash
python calce_ekf_validation.py
```

---

## Technologies Used

- **Python** – Main programming language
- **NumPy** – Numerical computations
- **Pandas** – Experimental dataset processing
- **SciPy** – Non-linear least-squares optimization
- **Matplotlib** – Data visualization and validation plots
- **2-RC Equivalent Circuit Model (ECM)** – Battery electrical modeling
- **Extended Kalman Filter (EKF)** – Real-time SOC estimation

---

## Project Objective

The primary objective of this project is to develop and validate a physics-informed SOC estimation algorithm for Electric Vehicle Battery Management Systems.

By combining a 2-RC Equivalent Circuit Model with an Extended Kalman Filter, the system aims to provide accurate and reliable battery SOC estimation under dynamic driving conditions.

**Application:** Electric Vehicle Battery Management Systems (EV BMS), battery monitoring, SOC estimation, and intelligent energy management.
