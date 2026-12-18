"""
Standalone figure fitting cubic Bennett-Shumlak-Hartman vortex to zonal flow shoulder. 
Tested with NumPy 2.3.5 and Matplotlib 3.10.8.
Run python JET46664_shoulder.py. No data files or network access needed.
"""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Green HB curve, https://fusion.gat.com/pubs-ext/IAEA02/A24112_pos.pdf
# Slide 16(b), digitized pixel centers from the original 327 x 314 crop.
x = (np.arange(184, 227) - 43) / 259
pixels = np.array([252.0, 251.0, 250.0, 249.5, 248.5, 247.5, 247.0, 246.5, 246.5, 245.5, 245.5, 246.0, 246.0, 245.5, 246.0, 246.5, 247.0, 248.0, 249.0, 249.5, 250.0, 251.0, 252.5, 253.5, 255.5, 256.0, 258.0, 259.5, 261.5, 264.0, 266.5, 268.5, 271.5, 273.5, 275.5, 277.0, 278.5, 280.5, 281.5, 282.5, 283.0, 283.0, 283.5])
y = (298 - pixels) * 5e5 / 278

# Inward cubic fit to the shear trace. The edge parameters below are
# contextual and do not constrain these two fitted coefficients.
s = x[-1] - x
C_rho = 0.3039460968818823
U_per_scale = 94371.91724961027
f = 2 * U_per_scale * C_rho * s / (s + C_rho)**3
error = 100 * np.linalg.norm(y - f) / np.linalg.norm(y)
assert round(error, 2) == 8.96
# Ti from Gohil slide 12(a), ne from Mantica et al. (2008), Fig. 44(e).
# Evaluate at the inward edge. Approximate r = 0.94 m * rho.
rp = 0.94 * s[0]
Ti_keV = 3.139385933103807
ne_19 = 2.255647843611675
plt.rcdefaults()
plt.rcParams.update({'font.size':15,'text.color':'#182b3e','axes.labelcolor':'#182b3e','xtick.color':'#344760','ytick.color':'#344760'})
fig=plt.figure(figsize=(12,8.5))
ax=fig.add_axes([.11,.17,.85,.55])
fig.text(.055,.93,'JET   /   PULSE 46664     •     6.0 s',weight='bold',color='#007360',size=15)
fig.text(.055,.86,'Outer shoulder of the E × B shearing rate',weight='bold',size=26)
fig.text(.055,.802,f'Inward cubic Bennett vortex   •   Relative RMS error {error:.2f}%',size=16)
fig.text(.055,.749,rf'Reference values   •   $T_{{i,p}} ≈ {Ti_keV:.2f}$ keV    •    $r_p ≈ {rp:.3f}$ m    •    $n_{{e,p}} ≈ {ne_19:.2f} × 10^{{19}}$ m$^{{-3}}$',size=15)
ax.plot(x,y/1e5,lw=3.6,color='#007a68',label='Hahm–Burrell shear (digitized)')
ax.plot(x,f/1e5,lw=3.2,ls=(0,(5,2)),color='#bf481d',label='Fitted vorticity magnitude')
ax.set(xlim=(.54,.71),ylim=(0,1.05),xticks=np.arange(.54,.71,.02),xlabel=r'Normalized radius  $\rho$',ylabel=r'Shearing Rate  ($10^{5}\ \mathrm{s}^{-1}$)')
ax.grid(axis='y',color='#dae2e9')
ax.spines[['top','right']].set_visible(False)
ax.spines[['bottom','left']].set_color('#91a3b5')
ax.legend(loc='lower left',frameon=False,fontsize=14,borderaxespad=1)
fig.text(.055,.037,'Source   P. Gohil et al. (2002), GA–A24112, slide 16(b)   •   HB curve digitized from the published plot.',size=12,color='#465b70')
fig.savefig(Path(__file__).with_suffix('.png'), dpi=200)
plt.close(fig)

