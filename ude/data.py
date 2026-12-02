"""
Here all functions and parameters to prepare data is collected
1. Parameters and starting conditions

"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import jax.random as jr
import diffrax
import pandas as pd
from ude.models import Coculture_Final_Model
from ude.solver import OdeProblem

#------------------------------------------------------------------------------------
#                           Parameters and Trajectories
#------------------------------------------------------------------------------------

PARAMETERSET_Coculture_Se = [
    # S. elongatus
    0.15,    # u_max_Ses
    1,       # k_L_Se
    1,       # e_Se
    0.3,     # k_N_Se
    10.0,    # Y_Se_N
    0.005,   # k_death_Se
    0.1,     # alpha_Suc_Se
    0.01,    # k_Met1_Se
    7,       # Y_Se_Met1
    0.003,   # beta_Met2_Se
    0.004,   # beta_Met4_Se
]


PARAMETERSET_Coculture_Um = [
    # U.maydis
    0.1,    # u_max_Um
    0.15,   # k_Suc_Um
    0.2,    # Y_Um_Suc
    0.1,    # k_N_Um
    5.0,    # Y_N_Um
    0.002,  # k_death_Um
    0.3,    # e_Um
    0.9,    # alpha_Met1_Um
    0.5,    # K_I_Met1_Um
    0.08,   # K_I_Met2_Um
    0.01,   # beta_Met3_Um
]


PARAMETERSET_Coculture_abiotic = [
    1,     # L0
    0.1,   # e_medium
]

labels = ["Se", "Um", "Suc", "N", "Met1", "Met2", "Met3", "Met4", "P1"]

starting_conditions = {
    "Axenic_Se":       [0.1, 0.0, 0.0, 5.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    "Axenic_Se_N":     [0.1, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    "Axenic_Um":       [0.0, 0.01, 3.0, 5.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    "Axenic_Um_N":     [0.0, 0.01, 3.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    "Axenic_Se_P1":    [0.1, 0.01, 0.0, 5.0, 0.0, 0.0, 0.0, 0.0, 1.0],
    "Coculture":       [0.1, 0.01, 0.0, 5.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    "Coculture_N":     [0.1, 0.01, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    "Coculture_P1":    [0.1, 0.01, 0.0, 5.0, 0.0, 0.0, 0.0, 0.0, 1.0],
    "Exom_Se_End":     [0.0, 0.01, 3.3, 4.6, 0.0, 0.0, 0.0, 0.882295, 1.0],
    "Exom_Um_End":     [0.1, 0.0, 0.0, 4.9, 0.39, 0.0, 0.6, 0.0, 0.0], 
}

titles_train ={
    "Axenic_Se":       "Acenic S.elongatus - standard conditions",
    "Axenic_Se_N":     "Axenic S.elognatus - low nitrogen",
    "Axenic_Um":       "Axenic U.maydis- standard conditions",
    "Axenic_Um_N":     "Axenic U.maydis low nitrogen",
    "Axenic_Se_P1":    "Axenic S.elongatus parameter 1 active",
    "Coculture":       "Coculture - standard conditions",
    "Coculture_N":     "Coculture - low nitrogen",
    "Coculture_P1":    "Coculture - parameter 1 active",
    "Exom_Se_End":     "Axenic U.maydis on supernatant of S.elongatus",
    "Exom_Um_End":     "Axenic S.elongatus on supernatant of U.maydis", 
}
    
test_conditions = {
    "Coculture_N_Um":       [0.1, 0.04, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    "Coculture_Se_P1_N ":   [0.2, 0.01, 0.0, 3, 0.0, 0.0, 0.0, 0.0, 1.0],
    "Axenic_Um_Met2":       [0.0, 0.01, 3.0, 0.0, 0.0, 0.01, 0.0, 0.0, 0.0],
    "Axenic_Se_N_Met3":     [0.2, 0.0, 0.0, 1.0, 0.0, 0.0, 0.02, 0.0, 0.0],
    "Axenic_Se_N_Met1":     [0.2, 0.0, 0.0, 1.0, 0.01, 0.0, 0.0, 0.0, 0.0]    
}

titles_test ={
    "Coculture_N_Um":       "Coculture - low nitrogen, 4x U.maydis",
    "Coculture_Se_P1_N ":   "Coculture - parameter 1 active, 2x S.elongatus, mean nitrogen",
    "Axenic_Um_Met2":        "Axenic U.maydis - metabolite 1 ",
    "Axenic_Se_N_Met3":     "Axenic S.elongatus - metabolite 1, low nitrogen, 2x S. elongatus" ,
    "Axenic_Se_N_Met1":     "Axenic S.elongatus - metabolite 1, low nitrogen",
}

start_conditions_df = pd.DataFrame(starting_conditions, index = labels).T
test_conditions_df = pd.DataFrame(test_conditions, index = labels).T
start_conditions_df.to_csv("start_conditions.csv")
test_conditions_df.to_csv("test_conditions.csv")

#-----------------------------------------------------------------------------
#                           Creation of Training Data
#-----------------------------------------------------------------------------

def get_timepoint_indices(time_in_hours: list, num_steps : int):
    indices=[]
    for x, timepoint in enumerate(time_in_hours):
        indices.append(int(num_steps/144*timepoint)) # if the measurement time was 144 h
    return jnp.array(indices)

def add_noise(data:Array, std_dev, key):
    return jnp.maximum(data * (1 + std_dev * jr.normal(key,data.shape)), 0)

all=["Se","Um","Suc","N","P1","Met1","Met2","Met3","Met4"]
key = jr.PRNGKey(30)

key_nde, key_noise, key_1 = jr.split(key, 3)

coculture_ODE = Coculture_Final_Model(PARAMETERSET_Coculture_Se, PARAMETERSET_Coculture_Um, PARAMETERSET_Coculture_abiotic)

ODE_Problem_Coculture = OdeProblem(
    coculture_ODE,
    full_state=True,
    rtol= 1e-6,
    atol=1e-6,
    max_steps=6000,
)

t_steps = jnp.linspace(0,144,200)

# Ground Truth Simulation for Training Trajectories

l_y0 =[]
l_ys_ground_truth= []

for name, start_condition in start_conditions_df.iterrows():
    ys, ok = ODE_Problem_Coculture(t_steps,jnp.array(start_condition))
    l_y0.append(ys[0])
    l_ys_ground_truth.append(ys)

y0_full_train = jnp.array(l_y0)
y_ground_truth_train = jnp.array(l_ys_ground_truth)


# Ground Truth Simulation for Test Trajectories
l_y0 =[]
l_ys_ground_truth= []

for name, start_condition in test_conditions_df.iterrows():
    ys, ok = ODE_Problem_Coculture(t_steps,jnp.array(start_condition))
    l_y0.append(ys[0])
    l_ys_ground_truth.append(ys)
    
y0_full_test = jnp.array(l_y0)
y_ground_truth_test = jnp.array(l_ys_ground_truth)


#------------------------------------------------------------------------------
#                           Adding Noise and Sparcity
#------------------------------------------------------------------------------

# Timepoints of Measurement
six=get_timepoint_indices([0,24,48,72,96,144], len(t_steps)) # once a day (as in given experimental data)
twelve=get_timepoint_indices([0,8,24,32,48,56,72,80,96,104,112,144], len(t_steps)) # Start of working day, end of working day
fifty=get_timepoint_indices(jnp.linspace(0,144,50), len(t_steps))
timepoints= [(six,"six"),(twelve, "twelve"), (fifty,"fifty")]

#noise-levels
noises = [0.05, 0.15]

scenarios = {}

for num,name in timepoints:
    for noise in noises:
        ys_train = add_noise(y_ground_truth_train[:,num,:], noise, key)
        ys_test = add_noise(y_ground_truth_test[:,num,:], noise, key)
        ts_train= t_steps[num]
        ts_test= t_steps[num]
        scenarios[name+" "+str(noise)]= [ys_train, ts_train, y0_full_train, ys_test, ts_test, y0_full_test]

