import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

# ---------------- Plot style: large text so figures stay readable at half page width ----------------
plt.rcParams.update({
    "font.size": 16,
    "axes.labelsize": 16,
    "legend.fontsize": 13,
    "xtick.labelsize": 14,
    "ytick.labelsize": 14,
})

# Same residual range on figures B and C so the improvement is shown honestly
RES_YLIM = (-0.4, 0.4)

# ---------------- Load data ----------------
df = pd.read_csv("gadolinium_run_161126.csv")
df["mass/g"] = pd.to_numeric(df["mass/g"], errors="coerce")  # blank cells -> NaN
df = df.dropna(subset=["mass/g"])                              # skip rows with no mass reading

T = df["real temp/K"].to_numpy()      # corrected temperature (K)
dm = df["mass/g"].to_numpy()          # apparent mass change (g)

# Split into warming and cooling runs at the reheating gap (biggest jump in T)
dT = np.diff(T)
split = np.argmax(np.abs(dT)) + 1

T_warm, dm_warm = T[:split], dm[:split]
T_cool, dm_cool = T[split:], dm[split:]

# ---------------- Uncertainties ----------------
unc_T = 0.05       # K, per-point: half the 0.1 C thermocouple resolution
unc_calib = 0.15   # K, systematic: thermocouple calibration offset (applied to T_C at the end)
# Uncertainty on 1/|dm| is negligible (0.001 g balance resolution on ~10-40 g), so no x error bars.


def line(x, m, c):
    return m * x + c


def fit(xs, ys, label):
    """Weighted straight-line fit T = m*(1/|dm|) + T_C. Returns fit results and residuals."""
    sig = np.full_like(ys, unc_T)
    popt, pcov = curve_fit(line, xs, ys, sigma=sig, absolute_sigma=True)
    perr = np.sqrt(np.diag(pcov))
    res = ys - line(xs, *popt)
    chi2_red = np.sum((res / sig) ** 2) / (len(ys) - 2)
    print(f"{label}: N={len(ys)}, m={popt[0]:.2f}±{perr[0]:.2f} K g, "
          f"T_C={popt[1]:.3f}±{perr[1]:.3f} K, chi2_red={chi2_red:.2f}")
    return popt, perr, res, sig, chi2_red


x_warm = 1 / np.abs(dm_warm)
x = 1 / np.abs(dm_cool)          # 1/|dm| for the cooling run (g^-1)
y = T_cool                       # temperature (K)

XLABEL = r"$1/|\Delta m|$ (g$^{-1}$)"

# =====================================================================
# Figure A: both runs, no fit
# =====================================================================
fig, ax = plt.subplots(figsize=(7, 5))
ax.errorbar(x_warm, T_warm, yerr=unc_T, fmt="o", ms=3, capsize=2, label="warming run")
ax.errorbar(x, T_cool, yerr=unc_T, fmt="s", ms=3, capsize=2, label="cooling run")
ax.set_xlabel(XLABEL)
ax.set_ylabel("Temperature, $T$ (K)")
# ax.set_title("Gd: temperature against inverse apparent mass change")   # title removed for report: the LaTeX caption replaces it
ax.legend()
plt.tight_layout()
plt.savefig("gd_both_runs.png", dpi=300)
plt.show()

# =====================================================================
# Figure B: single fit to the whole cooling run, with residuals
# =====================================================================
popt_all, perr_all, res_all, sig_all, chi2_all = fit(x, y, "full cooling run")

fig, (ax1, ax2) = plt.subplots(2, 1, sharex=True, figsize=(7, 6),
                               gridspec_kw={"height_ratios": [3, 1]})
xx = np.linspace(x.min(), x.max(), 200)
ax1.errorbar(x, y, yerr=unc_T, fmt="s", ms=3, capsize=2, color="C1", label="cooling run")
ax1.plot(xx, line(xx, *popt_all), "k-", lw=1,
         label=rf"linear fit, $\chi^2_\nu$ = {chi2_all:.1f}")
ax1.set_ylabel("Temperature, $T$ (K)")
# ax1.set_title("Gd cooling run: single Curie-Weiss fit")   # title removed for report: the LaTeX caption replaces it
ax1.legend()

ax2.errorbar(x, res_all, yerr=sig_all, fmt="s", ms=3, capsize=2, color="C1")
ax2.axhline(0, color="k", lw=0.8)
ax2.set_xlabel(XLABEL)
ax2.set_ylabel("Residual (K)")
ax2.set_ylim(*RES_YLIM)
plt.tight_layout()
plt.savefig("gd_full_fit_residuals.png", dpi=300)
plt.show()

# =====================================================================
# Figure C: separate fits to the middle and high segments, with residuals
# =====================================================================
# Segment boundaries in x = 1/|dm|, read off the full-fit residuals (steps from sample re-centring).
# The 0.0778 cut keeps the lone point just below it out of the middle segment.
mid = (x > 0.0778) & (x < 0.112)
high = x > 0.112

p_mid, e_mid, r_mid, s_mid, chi2_mid = fit(x[mid], y[mid], "middle segment")
p_high, e_high, r_high, s_high, chi2_high = fit(x[high], y[high], "high segment")

fig, (ax1, ax2) = plt.subplots(2, 1, sharex=True, figsize=(7, 6),
                               gridspec_kw={"height_ratios": [3, 1]})
for mask, p, chi2, col, mk, name in [(mid, p_mid, chi2_mid, "C0", "o", "middle segment"),
                                     (high, p_high, chi2_high, "C3", "s", "high segment")]:
    xs = x[mask]
    xx = np.linspace(xs.min(), xs.max(), 100)
    ax1.errorbar(xs, y[mask], yerr=unc_T, fmt=mk, ms=3, capsize=2, color=col,
                 label=rf"{name}, $\chi^2_\nu$ = {chi2:.2f}")
    ax1.plot(xx, line(xx, *p), "-", color=col, lw=1)
# Excluded points (lowest-T section) shown faintly for context
excl = ~(mid | high)
ax1.plot(x[excl], y[excl], "x", color="grey", ms=4, label="excluded")
ax1.set_ylabel("Temperature, $T$ (K)")
# ax1.set_title("Gd cooling run: segment fits")   # title removed for report: the LaTeX caption replaces it
ax1.legend()

ax2.errorbar(x[mid], r_mid, yerr=s_mid, fmt="o", ms=3, capsize=2, color="C0")
ax2.errorbar(x[high], r_high, yerr=s_high, fmt="s", ms=3, capsize=2, color="C3")
ax2.axhline(0, color="k", lw=0.8)
ax2.set_xlabel(XLABEL)
ax2.set_ylabel("Residual (K)")
ax2.set_ylim(*RES_YLIM)
plt.tight_layout()
plt.savefig("gd_segment_fits_residuals.png", dpi=300)
plt.show()

# =====================================================================
# Final T_C with full error budget (middle segment as main result)
# =====================================================================
dT_sys = abs(p_mid[1] - p_high[1])   # systematic from re-centring
T_C = p_mid[1]
sigma_TC = np.sqrt(e_mid[1] ** 2 + unc_calib ** 2 + dT_sys ** 2)

print(f"\nSegment T_C difference (re-centring systematic): {dT_sys:.2f} K")
print(f"Error budget: fit {e_mid[1]:.2f} K, calibration {unc_calib:.2f} K, segments {dT_sys:.2f} K")
print(f"T_C = {T_C:.1f} ± {sigma_TC:.1f} K")