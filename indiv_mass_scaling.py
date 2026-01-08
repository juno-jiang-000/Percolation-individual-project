import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import label

def perc_mass(L,p):
    z = np.random.rand(L,L)
    m = z<p
    lw,num = label(m)
    first_row = lw[0, :]
    last_row = lw[-1, :]
    common_labels = np.intersect1d(first_row[first_row > 0], last_row[last_row > 0])
    if len(common_labels) > 0:
        label_counts = np.bincount(lw.ravel())
        percolating_label = common_labels[np.argmax(label_counts[common_labels])]
        return label_counts[percolating_label]
    else:
        return None

k_vals = np.arange(4,12)
L_vals = 2**(k_vals)
p_c = 0.5927
L_res = []
M_res = []
for L in L_vals:
    mass = None
    while mass is None:
        mass = perc_mass(L, p_c)
    L_res.append(L)
    M_res.append(mass)

L_array = np.array(L_res)
M_array = np.array(M_res)
coeffs = np.polyfit(np.log(L_array), np.log(M_array),1)
D_calc = coeffs[0]
M_fit = np.exp(coeffs[1]) * L_array**D_calc
plt.loglog(L_array, M_array,'ko', markersize = 4, label = 'Data')
plt.loglog(L_array, M_fit, 'r-', linewidth = 2,label=f'Fit: $d_f \\approx {D_calc:.3f}$')
plt.xlabel("System size ($L$)",fontsize = 17)
plt.ylabel("Spanning cluster Mass ($M(p_c,L)$)", fontsize = 17)
plt.legend(fontsize = 13, loc = 'best')
plt.show()
