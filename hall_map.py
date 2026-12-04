import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

dfx = pd.read_csv("hall_sensor_xaxis_magsuc.csv")
dfy = pd.read_csv("hall_sensor_yaxis_magsuc.csv")
dfz = pd.read_csv("hall_sensor_zaxis_magsuc.csv")

x_raw = dfx["x_mm"].to_numpy()
B_x = dfx["B_T"].to_numpy()
y_raw = dfy["y_mm"].to_numpy()
B_y = dfy["B_T"].to_numpy()
z_raw = dfz["z_mm"].to_numpy()
B_z = dfz["B_T"].to_numpy()

x_mm = x_raw - 88.1
y_mm = y_raw - 94.3
z_mm = z_raw - z_raw[0]

x_order = np.argsort(x_mm)
y_order = np.argsort(y_mm)
z_order = np.argsort(z_mm)

x_sorted= x_mm[x_order]
B_x_sorted = B_x[x_order]
y_sorted= y_mm[y_order]
B_y_sorted = B_y[y_order]
z_sorted= z_mm[z_order]
B_z_sorted = B_z[z_order]

pos_err = 1

def plot_map(mm_sorted, B_sorted, ax):
    plt.errorbar(mm_sorted, B_sorted, yerr=0.02*np.abs(B_sorted), xerr=pos_err, fmt="o", markersize=4, capsize=3, elinewidth=1)
    plt.xlabel(f"{ax}, mm", fontsize=14)
    plt.ylabel(f"B({ax}), T", fontsize=14)
    #plt.title(f"Map of the magnetic field in the {ax}-axis", fontsize=16)
    plt.savefig("field_z.png", dpi=300)
    plt.show()


plot_map(x_sorted, B_x_sorted, "x")
plot_map(y_sorted, B_y_sorted, "y")
plot_map(z_sorted, B_z_sorted, "z")