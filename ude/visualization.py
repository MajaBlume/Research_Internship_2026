""" Collection of all visualization methods
"""

def display_ODE_coculture(t_steps, ode_solution, display_variabs, ax, line="-", std=0, plot_line = True):
    
    variables_dict = {
    "Se":   ["S. elongatus", 0, "#009E73"],
    "Um":   ["U. maydis",    1, "#D55E00"],
    "Suc":  ["Sucrose",      2, "#E69F00"],
    "N":    ["Nitrogen",     3, "gray"],
    "Met1": ["Metabolite 1", 4, "#0072B2"],
    "Met2": ["Metabolite 2", 5, "#CC79A7"],
    "Met3": ["Metabolite 3", 6, "#56B4E9"],
    "Met4": ["Metabolite 4", 7, "#000000"],
    "P1":   ["Parameter 1",  8, "brown"],
}
    
    for var in display_variabs:
        if plot_line:
            ax.plot(
                t_steps,
                ode_solution[:,variables_dict[var][1]],
                color= variables_dict[var][2],
                label= variables_dict[var][0],
                linestyle=line
            )
        ax.fill_between (
            t_steps,
            ode_solution[:,variables_dict[var][1]]*(1+std),
            ode_solution[:,variables_dict[var][1]]*(1-std),
            alpha=0.3,
            linewidth=0,
            color= variables_dict[var][2],
            label= "_nolegend_",        # this makes no label appear in the legend for the fill between
            linestyle=line
        )