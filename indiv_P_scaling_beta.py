import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import label, sum
LL = [25,50,100,200]
p = np.linspace(0.4,0.75,50)
nL = len(LL)
nx = len(p)
Ni = np.zeros(nx)
P = np.zeros((nx,nL), float)
for iL in range(nL):
    L = LL[iL]
    N = 1000
    for i in range(N):
        z = np.random.rand(L,L)
        for ip in range(nx):
            m = z<p[ip]
            lw, num = label(m)
            perc_x = np.intersect1d(lw[0,:], lw[-1,:])
            perc = perc_x[np.where(perc_x>0)]
            if (len(perc)>0):
                Ni[ip] = Ni[ip] + 1
                area = sum(m, lw, perc[0])
                P[ip,iL] = P[ip,iL] + area
    P[:,iL] = P[:,iL]/((L*L)*N)
p_c_theoretical = 0.5927 #from graph
index_pc = (np.abs(p-p_c_theoretical)).argmin()
P_pc = P[index_pc,:]
p_c_array = [p_c_theoretical] * len(P_pc)
coeffs = np.polyfit(np.log(LL), np.log(P_pc), 1)
slope = coeffs[0]
intercept = coeffs[1]
nu_theoretical = 4/3
beta_theoretical = 5/36
beta_measured = -slope * nu_theoretical
print(beta_measured)
nu_measured = -beta_theoretical / slope
print(nu_measured)
# plotting begins 1
plt.figure(figsize=(10, 6))
plt.subplot(1,2,1)
for iL in range(nL):
    L = LL[iL]
    plt.plot(p,P[:,iL],label = "L = "+str(L))
plt.plot(p_c_array, P_pc, 'ko',markersize = 4, label = 'Simulation data for $P(p_c,L)$')
plt.xlabel("$p$",fontsize = 17)
plt.ylabel("$P(p,L)$", fontsize = 17)
plt.legend(fontsize = 13,loc = 'best')
# make a loglog plot of P(p_c,L) against L and the slope is -beta/nu
plt.subplot(1,2,2)
plt.loglog(LL,P_pc, 'ko',markersize = 6, label = 'Simulation data for $P(p_c,L)$')
plt.loglog(LL, np.exp(intercept)*(LL**slope), color = 'royalblue', linestyle = '--', label = f'Line of best fit (slope = {slope:.3f})')
plt.xlabel("System size $L$", fontsize = 17)
plt.ylabel("$P(p_c,L)$", fontsize = 17)
plt.legend(fontsize = 13, loc = 'best')
plt.tight_layout()
plt.show()

