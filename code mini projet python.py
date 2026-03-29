# ============================================================
# Commande PID numérique d'un moteur à courant continu
# Modules : numpy, matplotlib, control
# ============================================================
import numpy as np
import matplotlib.pyplot as plt
import control

# ---- Paramètres physiques du moteur ----
J  = 0.01    # Inertie du rotor       [kg.m²]
b  = 0.1     # Frottement visqueux    [N.m.s/rad]
Km = 0.01    # Constante de couple    [Nm/A]
R  = 1.0     # Résistance d'armature  [Ω]
L  = 0.5     # Inductance d'armature  [H]
Kb = 0.01    # Constante FEM          [V.s/rad]

# ---- Paramètres de simulation ----
Te        = 0.001       # Période d'échantillonnage [s]
Tf        = 4.0         # Durée de simulation       [s]
N         = int(Tf/Te)  # Nombre de pas
t         = np.linspace(0, Tf, N)
omega_ref = 100.0       # Consigne de vitesse       [rad/s]

# ---- Gains PID nominaux ----
Kp, Ki, Kd = 50, 100, 2.0

# ============================================================
# FONCTION DE SIMULATION PID
# ============================================================
def pid_dc_motor(Kp, Ki, Kd, w_ref, t_pert=None, amp_pert=0.0):
    """
    Simule la commande PID numérique d'un moteur DC.
    
    Paramètres :
        Kp, Ki, Kd  : gains du correcteur PID
        w_ref       : consigne de vitesse [rad/s]
        t_pert      : instant d'application d'une perturbation [s]
        amp_pert    : amplitude du couple de charge perturbateur [Nm]
    Retour :
        omega  : vitesse angulaire [rad/s]
        ia     : courant d'armature [A]
        u_hist : tension de commande [V]
        err    : erreur de poursuite [rad/s]
    """
    omega  = np.zeros(N)   # Vitesse angulaire
    ia     = np.zeros(N)   # Courant d'armature
    u_hist = np.zeros(N)   # Commande appliquée
    err    = np.zeros(N)   # Erreur à chaque pas
    
    e_int  = 0.0   # Terme intégral cumulé
    e_prev = 0.0   # Erreur au pas précédent k-1
    
    for k in range(1, N):
        # -- Perturbation de charge --
        Tpert = amp_pert if (t_pert and t[k] >= t_pert) else 0.0
        
        # -- Calcul de l'erreur : ε[k] = ωréf - ω[k-1] --
        e = w_ref - omega[k-1]
        err[k] = e
        
        # -- Terme intégral (avec anti-windup) --
        e_int += e * Te
        e_int  = np.clip(e_int, -200, 200)
        
        # -- Terme dérivé --
        de = (e - e_prev) / Te
        
        # -- Loi de commande PID numérique --
        # u[k] = Kp*e[k] + Ki*Σe*Te + Kd*(e[k]-e[k-1])/Te
        u = Kp * e + Ki * e_int + Kd * de
        u = np.clip(u, 0, 48)   # Saturation [0-48V]
        u_hist[k] = u
        
        # -- Mise à jour par méthode d'Euler (espace d'état) --
        # Équation mécanique
        d_omega = (Km * ia[k-1] - b * omega[k-1] - Tpert) / J
        # Équation électrique
        d_ia    = (u  - R * ia[k-1] - Kb * omega[k-1]) / L
        
        omega[k] = omega[k-1] + Te * d_omega
        ia[k]    = ia[k-1]    + Te * d_ia
        omega[k] = max(omega[k], 0.0)   # Vitesse non négative
        
        e_prev = e   # Mémorisation de l'erreur
    
    return omega, ia, u_hist, err

# ============================================================
# SIMULATION — Réponse nominale + perturbation
# ============================================================
w_nom,  ia_nom,  u_nom,  e_nom  = pid_dc_motor(Kp, Ki, Kd, omega_ref)
w_pert, ia_pert, u_pert, e_pert = pid_dc_motor(Kp, Ki, Kd, omega_ref,
                                                t_pert=2.0, amp_pert=0.05)

# ============================================================
# TRACÉ — Figure 1 : Réponse PID
# ============================================================
fig, axes = plt.subplots(2, 2, figsize=(13, 8))
fig.suptitle(f'Commande PID — Moteur DC | Kp={Kp}, Ki={Ki}, Kd={Kd}')

axes[0,0].plot(t, w_nom,  'b',   lw=2, label='Sans perturbation')
axes[0,0].plot(t, w_pert, 'r--', lw=2, label='Avec perturbation (t=2s)')
axes[0,0].axhline(omega_ref, color='k', ls=':', label='Consigne')
axes[0,0].set_title('Vitesse ω(t)'); axes[0,0].set_xlabel('Temps [s]')
axes[0,0].set_ylabel('ω [rad/s]'); axes[0,0].legend(); axes[0,0].grid(True)

axes[0,1].plot(t, u_nom,  'b',   lw=2, label='Sans perturbation')
axes[0,1].plot(t, u_pert, 'r--', lw=2, label='Avec perturbation')
axes[0,1].set_title('Commande u(t)'); axes[0,1].set_xlabel('Temps [s]')
axes[0,1].set_ylabel('u [V]'); axes[0,1].legend(); axes[0,1].grid(True)

axes[1,0].plot(t, ia_nom,  'b',   lw=2)
axes[1,0].set_title('Courant ia(t)'); axes[1,0].set_xlabel('Temps [s]')
axes[1,0].set_ylabel('ia [A]'); axes[1,0].grid(True)

axes[1,1].plot(t, e_nom, 'purple', lw=2)
axes[1,1].axhline(0, color='k', ls='--')
axes[1,1].set_title("Erreur ε(t)"); axes[1,1].set_xlabel('Temps [s]')
axes[1,1].set_ylabel('ε [rad/s]'); axes[1,1].grid(True)

plt.tight_layout(); plt.savefig('fig1_pid_response.png', dpi=150); plt.show()

# ============================================================
# TRACÉ — Figure 2 : Influence des gains Kp, Ki, Kd
# ============================================================
fig2, axes2 = plt.subplots(1, 3, figsize=(15, 5))

for kp, c in zip([10,30,50,100,200], ['navy','royalblue','cyan','lime','red']):
    w, *_ = pid_dc_motor(kp, Ki, Kd, omega_ref)
    axes2[0].plot(t, w, color=c, lw=2, label=f'Kp={kp}')
axes2[0].axhline(omega_ref, 'k', ls=':'); axes2[0].set_xlim(0,2.5)
axes2[0].set_title('Effet de Kp'); axes2[0].legend(); axes2[0].grid(True)

for ki, c in zip([10,50,100,300], ['darkred','orange','green','blue']):
    w, *_ = pid_dc_motor(Kp, ki, Kd, omega_ref)
    axes2[1].plot(t, w, color=c, lw=2, label=f'Ki={ki}')
axes2[1].axhline(omega_ref, 'k', ls=':'); axes2[1].set_xlim(0,2.5)
axes2[1].set_title('Effet de Ki'); axes2[1].legend(); axes2[1].grid(True)

for kd, c in zip([0,0.5,2,8], ['red','orange','blue','purple']):
    w, *_ = pid_dc_motor(Kp, Ki, kd, omega_ref)
    axes2[2].plot(t, w, color=c, lw=2, label=f'Kd={kd}')
axes2[2].axhline(omega_ref, 'k', ls=':'); axes2[2].set_xlim(0,2.5)
axes2[2].set_title('Effet de Kd'); axes2[2].legend(); axes2[2].grid(True)

plt.tight_layout(); plt.savefig('fig2_gains_effect.png', dpi=150); plt.show()

# ============================================================
# DIAGRAMMES DE BODE (module python-control)
# ============================================================
# Fonction de transfert du moteur
G = control.tf([Km], [J*L, J*R + b*L, b*R + Km*Kb])

# Correcteur PID continu : C(s) = (Kd*s² + Kp*s + Ki) / s
C = control.tf([Kd, Kp, Ki], [1, 0])

L_bo = C * G                        # Boucle ouverte
G_bf = control.feedback(L_bo, 1)    # Boucle fermée

w_range = np.logspace(-2, 5, 3000)
fig3, axes3 = plt.subplots(2, 2, figsize=(13, 8))

mag_bo, ph_bo, w_bo = control.bode(L_bo, w_range, plot=False)
mag_bf, ph_bf, w_bf = control.bode(G_bf, w_range, plot=False)

for ax, mag, lab in [(axes3[0,0], mag_bo, 'BO'), (axes3[0,1], mag_bf, 'BF')]:
    ax.semilogx(w_bo, 20*np.log10(np.abs(mag)+1e-20), 'b', lw=2)
    ax.axhline(0, color='k', ls='--'); ax.grid(True, which='both', alpha=0.3)
    ax.set_title(f'Bode {lab} — Gain [dB]'); ax.set_ylabel('Gain [dB]')

for ax, ph, lab in [(axes3[1,0], ph_bo, 'BO'), (axes3[1,1], ph_bf, 'BF')]:
    ax.semilogx(w_bo, np.degrees(ph), 'r', lw=2)
    ax.axhline(-180, color='k', ls='--'); ax.grid(True, which='both', alpha=0.3)
    ax.set_title(f'Bode {lab} — Phase [°]'); ax.set_ylabel('Phase [°]')
    ax.set_xlabel('ω [rad/s]')

plt.tight_layout(); plt.savefig('fig3_bode.png', dpi=150); plt.show()

# Marges de stabilité
gm, pm, wpc, wgc = control.margin(L_bo)
print(f"Marge de gain  : {'infinie' if np.isinf(gm) else f'{20*np.log10(gm):.2f} dB'}")
print(f"Marge de phase : {pm:.2f}° à ω_gc = {wgc:.2f} rad/s")

