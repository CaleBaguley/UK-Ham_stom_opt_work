import matplotlib.pyplot as plt
import copy as cp
import numpy as np

from profit_optimisation_model.src.HydraulicConductanceModels.DynamicModels.\
    Analytic_D_S_Mackay_damage_model import (
    analytic_D_S_Mackay_damage_model_from_conductance_loss)

conductance_curve = analytic_D_S_Mackay_damage_model_from_conductance_loss(1,
                                                                           -2.83,
                                                                           -3.41,
                                                                           0.5,
                                                                           0.88)

conductance_curve_impaired = analytic_D_S_Mackay_damage_model_from_conductance_loss(1,
                                                                                    -2.83,
                                                                                    -3.41,
                                                                                    0.5,
                                                                                    0.88)

psi_extream = -2.5
min_psi = -4.5
conductance_curve_impaired.update_xylem_damage(psi_extream, None, None, None)

new_kmax = conductance_curve_impaired.conductance(0)

water_potentials = np.linspace(min_psi, 0, 100)

unimpaired_conductance = conductance_curve.conductance(water_potentials)
impaired_conductance = conductance_curve_impaired.conductance(water_potentials)

fig = plt.figure(figsize=(10, 6))

plt.plot(water_potentials, unimpaired_conductance, label='Unimpaired conductance curve', c='grey', linewidth=7)
plt.plot([psi_extream, 0], [new_kmax, new_kmax], label='New Kmax', c='grey', linestyle='--', linewidth=7)
plt.plot(water_potentials, impaired_conductance, label='Impaired conductance curve', c='orange', linewidth=6)

plt.xlabel('Water potential (MPa)', size = 14)
plt.ylabel('Conductance (mmol m-2 s-1 MPa-1)', size = 14)

plt.xlim(min_psi, 0)
plt.ylim(-0.05, 1.05)

plt.legend()

plt.savefig('plots/schematics/kmax_impairment_model.png', dpi=300, bbox_inches='tight')

plt.close()