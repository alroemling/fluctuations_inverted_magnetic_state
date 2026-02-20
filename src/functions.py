# Setup the matplotlib graphics library and configure it to show figures inline in the notebook
import numpy as np
from qutip import *
from tqdm import tqdm
import math
import matplotlib.pyplot as plt
import time
from qutip import parallel_map
from scipy.optimize import curve_fit

#Defining operators

#bosonic mode
def a(N_Fock): #annihilation operator
    return tensor(destroy(N_Fock), qeye(2)) 
def adag(N_Fock):
    return a(N_Fock).dag()
def na(N_Fock):
    return adag(N_Fock) * a(N_Fock)

#qubit
def sm(N_Fock): #Sigma minus ladder operator
    return tensor(qeye(N_Fock), destroy(2)) 
def sp(N_Fock): 
    return sm(N_Fock).dag()
def sz(N_Fock): #Sigma z operator
    return 2*sp(N_Fock)*sm(N_Fock) - tensor(qeye(N_Fock), qeye(2))
##########################################################
def Hd_coeff(t, args):
    return args['Omega_d'] * np.cos(t*args['omega_d'])
##########################################################
def H_am(omega_m, omega_q, dis_coup, N_Fock):

    Hm = - omega_m * na(N_Fock) #Antimagnon term
    Hq = omega_q/2 * sz(N_Fock) #Qubit term
    Hi = - dis_coup * na(N_Fock) * sz(N_Fock) #Dispersive interaction term
    Hd = sm(N_Fock) + sp(N_Fock) #driving term
    
    return [Hm + Hq + Hi, [Hd, Hd_coeff]]
#####################################################
def amplitude_arb_initial_averaging(w, Hamiltonian, psi_initial, timelist, gamma_qubit, Rabi_freq):
    scale = timelist[len(timelist)-1]*gamma_qubit
    index = int((scale-1)/scale*len(timelist))
    
    index_average = np.arange(index, len(timelist), 1)
    
    N_basis = dims(Hamiltonian[0])[0][0]
    evol = mesolve(Hamiltonian, psi_initial, timelist, [np.sqrt(gamma_qubit) * sm(N_basis)],
                                     [sp(N_basis)*sm(N_basis)], args={'Omega_d': Rabi_freq, 'omega_d': w}).expect[0]
    a = 0
    for i in index_average:
        a = a + evol[i]
    return a/len(index_average)
#####################################################
def antimag_state(alpha_inp, alpha_p_inp, mu_inp, T_th_inp, T_p_inp, N_inp):
    array = []
    for n in np.arange(0,N_inp,1):
        n_th = (np.exp(1/T_th_inp)-1)**(-1)
        n_p = (np.exp(-(1+mu_inp)/T_p_inp)-1)**(-1)
        p_n = (alpha_inp + alpha_p_inp*(1+mu_inp))/(alpha_p_inp*(1+mu_inp)*(n_p+1)-alpha_inp*n_th)*((alpha_inp*(n_th+1)-alpha_p_inp*(1+mu_inp)*n_p)/(alpha_inp*n_th-alpha_p_inp*(1+mu_inp)*(n_p+1)))**n
        array.append(p_n)
    return array
####################################################
def T_effective(alpha_inp, alpha_p_inp, mu_inp, T_th_inp, T_p_inp):
    n_th = (np.exp(1/T_th_inp)-1)**(-1)
    n_p = (np.exp(-(1+mu_inp)/T_p_inp)-1)**(-1)
    T_e = 1/(np.log((alpha_inp*n_th-alpha_p_inp*(1+mu_inp)*(n_p+1))/(alpha_inp*(n_th+1)-alpha_p_inp*(1+mu_inp)*n_p))) 
    return T_e