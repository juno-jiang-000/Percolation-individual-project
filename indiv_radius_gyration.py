import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import label, center_of_mass, sum

def r_gyration(m,lw,L):
    labelLst = np.arange(lw.max() + 1)
    area = sum(m, lw, labelLst)
    cm = center_of_mass(m, lw, labelLst)
    rad2 = np.zeros(int(lw.max() + 1))
    for ix in range(L):
        for iy in range(L):
            ilw = lw[ix, iy];
            if (ilw>0):
                dr = np.array([ix, iy]) - cm[ilw]
                dr2 = np.dot(dr,dr)
                rad2[ilw] = rad2[ilw] + dr2
    rad = np.sqrt(rad2/area)
    return area, cm, rad2

M = 20
L = 400
p = 0.5927
allr2 = np.array([])
allarea = np.array([])
for i in range(M):
    z = np.random.rand(L,L)
    m = z<p
    lw, num = label(m)
    area, rcm, rad2 = r_gyration(m,lw,L)
    allr2 = np.append(allr2,rad2)
    allarea = np.append(allarea, area)
mask = (allarea>100)
x = allarea[mask]
y = allr2[mask]
coeffs = np.polyfit(np.log(x), np.log(y), 1)
slope = coeffs[0]
intercept = coeffs[1]
d_f_calc = 2 / slope
x_fit = np.linspace(x.min(),x.max(), 100)
y_fit = np.exp(intercept) *(x_fit**slope)

unique_areas = np.unique(allarea[allarea>25])
binned_r2 = []
for s_val in unique_areas:
    mask_s = (allarea == s_val)
    mean_r2 = np.mean(allr2[mask_s])
    binned_r2.append(mean_r2)
binned_r2 = np.array(binned_r2)

coeffs_binned = np.polyfit(np.log(unique_areas), np.log(binned_r2), 1)
slope_binned = coeffs_binned[0]
intercept_binned = coeffs_binned[1]
D_binned = 2 / slope_binned
slope_theory = 2 / 1.89
anchor_x = unique_areas[len(unique_areas)//2]
anchor_y = binned_r2[len(binned_r2)//2]
intercept_theory = np.log(anchor_y) - slope_theory * np.log(anchor_x)

plt.figure(figsize=(10, 6))
plt.loglog(allarea, allr2, 'k.', markersize=2, alpha=0.75, label='Raw Data')
plt.loglog(unique_areas, binned_r2, 'go', markersize=3, label='Binned Means $\langle R_i^2 \\rangle_s$')
plt.loglog(unique_areas, np.exp(intercept_binned) * unique_areas**slope_binned, 'r-', label=f'Binned Fit (Numerical $d_f$={D_binned:.2f})')
plt.loglog(unique_areas, np.exp(intercept_theory) * unique_areas**slope_theory, 'b--', label='Theory ($d_f=1.89$)')
plt.xlabel("Cluster size ($s$)", fontsize = 17)
plt.ylabel("Squared Radius of Gyration ($R_s^2$)", fontsize = 17)
plt.legend(fontsize = 13)

plt.tick_params(axis='both', which='major', labelsize=14)
plt.tick_params(axis='both', which='minor', labelsize=12)
plt.show()

