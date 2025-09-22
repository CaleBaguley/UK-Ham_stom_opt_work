from copy import deepcopy

"""
This script is used to handle the input arguments for the plotting scripts.
"""

def run_input_handeling(argv,
                        default_files = ["../outputs/Base_JULES/latest_run/local_UK-Ham_fluxnet2015_UK-Ham.UK-Ham.nc",
                                         "../outputs/stom_opt_profit_max/latest_run/local_UK-Ham_fluxnet2015_UK-Ham.UK-Ham.nc"
                                         ],
                        default_labels = ["JULES",
                                          "profit_max"
                                          ],
                        default_colours = ["blue",
                                           "red"
                                           ],
                        SOX_files = ["../outputs/stom_opt_sox/latest_run/local_UK-Ham_fluxnet2015_UK-Ham.UK-Ham.nc"],
                        SOX_labels = ["SOX kmax"],
                        SOX_colours = ["green"],
                        impairment_files = ["../outputs/impairment_kmax/latest_run/local_UK-Ham_fluxnet2015_UK-Ham.UK-Ham.nc",
                                            "../outputs/impairment_whole_trunk/latest_run/local_UK-Ham_fluxnet2015_UK-Ham.UK-Ham.nc"
                                            ],
                        impairment_labels = ["Impairment kmax",
                                             "Impairment whole trunk"
                                             ],
                        impairment_colours = ["purple",
                                              "orange"
                                              ],
                        experimental_file = ["../outputs/experimental_run/latest_run/local_UK-Ham_fluxnet2015_UK-Ham.UK-Ham.nc"
                                             ],
                        experimental_label = ["Experimental run"
                                              ],
                        experimental_colour = ["black"
                                              ],
                        plot_SOX_run = True,
                        plot_experimental_run=True,
                        plot_impairment = True
                        ):

    """
    Handle the input arguments for the plotting scripts.
    :param argv: sys inputs to script
    :param default_files: list of JULES output files
    :param default_labels: list of labels for the JULES output files
    :param default_colours: list of colours for the JULES output files
    :param SOX_files: list of JULES output files for the SOX runs
    :param SOX_labels: list of labels for the JULES output files for the SOX runs
    :param SOX_colours: list of colours for the JULES output files for the SOX runs
    :param impairment_files: list of JULES output files for the impairment runs
    :param impairment_labels: list of labels for the JULES output files for the impairment runs
    :param impairment_colours: list of colours for the JULES output files for the impairment runs
    :param experimental_file: JULES output file for the experimental run
    :param experimental_label: label for the JULES output file for the experimental run
    :param experimental_colour: colour for the JULES output file for the experimental run
    :param plot_SOX_run: boolean sets default as to ploting the SOX run
    :param plot_experimental_run: boolean sets default as to ploting the experimental run
    :param plot_impairment: boolean sets default as to ploting the impairment runs
    :return: list of JULES output files,
             list of labels for the JULES output files,
             list of colours for the JULES output files
    """



    # allow input argument to turn off the experimental run
    if(len(argv) > 1):
        for arg in argv[1:]:
            if(arg == "SOX=False"):
                plot_SOX_run = False
            elif(arg == "SOX=True"):
                plot_SOX_run = True
            elif(arg == "experimental=False"):
                plot_experimental_run = False
            elif(arg == "experimental=True"):
                plot_experimental_run = True
            elif(arg == "impairment=False"):
                plot_impairment = False
            elif(arg == "impairment=True"):
                plot_impairment = True
            else:
                print(f"Invalid argument {arg}.")
                print("Options are:")
                print("SOX=False")
                print("SOX=True")
                print("experimental=False")
                print("experimental=True")
                print("impairment=False")
                print("impairment=True")
                exit()

    # JULES output files
    JULES_output_files = deepcopy(default_files)

    # Labels for the JULES output files
    labels = deepcopy(default_labels)

    # Colours for the JULES output files
    data_colours = deepcopy(default_colours)

    # Add the SOX runs
    if(plot_SOX_run):
        for i in range(len(SOX_files)):
            JULES_output_files.append(SOX_files[i])
            labels.append(SOX_labels[i])
            data_colours.append(SOX_colours[i])

    # Add the impairment runs
    if(plot_impairment):
        for i in range(len(impairment_files)):
            JULES_output_files.append(impairment_files[i])
            labels.append(impairment_labels[i])
            data_colours.append(impairment_colours[i])

    # Add the experimental run
    if(plot_experimental_run):
        for i in range(len(experimental_file)):
            JULES_output_files.append(experimental_file[i])
            labels.append(experimental_label[i])
            data_colours.append(experimental_colour[i])

    return JULES_output_files, labels, data_colours