#!/usr/bin/env python

"""
Plot GPP and LE, showing standard CABLE, CABLE + hydraulics model and Ozflux
OBS.

That's all folks.
"""
__author__ = "Martin De Kauwe"
__version__ = "1.0 (23.03.2022)"
__email__ = "mdekauwe@gmail.com"

import netCDF4 as nc
import matplotlib.pyplot as plt
import sys
import datetime as dt
import pandas as pd
import numpy as np
from matplotlib.ticker import FixedLocator
import datetime
import os
import glob
from optparse import OptionParser
import string
from summary_stats import rmse, bias, nash_sutcliffe, willmott_agreement_indx
from scipy.stats import linregress
import xarray as xr
import argparse
from scipy.stats import gaussian_kde

def main(site, fname_flux, fname_ctl, fname_sperry, zse, plot_fname=None):

    df1, freq = read_jules_file(fname_ctl, zse)
    df2, freq = read_jules_file(fname_sperry, zse, type="hydraulics")
    df_flx = read_flux_file(fname_flux)

    start_date = "2000-01-01 00:00:00"
    end_date = "2008-12-31 23:30:00"
    df_flx = df_flx.loc[start_date:end_date]
    df1 = df1.loc[start_date:end_date]
    df2 = df2.loc[start_date:end_date]
    #print(len(df_flx), len(df1), len(df2))
    #print("Start date:", df_flx.index.min())
    #print("End date:", df_flx.index.max())
    #print("Start date:", df1.index.min())
    #print("End date:", df1.index.max())
    #print("Start date:", df2.index.min())
    #print("End date:", df2.index.max())

    #sys.exit()

    df1 = resample_timestep(df1, type="JULES", time_step=freq)
    df2 = resample_timestep(df2, type="JULES", time_step=freq)


    #df2[['GPP']].to_csv('/Users/xj21307/Desktop/JULES_GPP_output.csv')
    #sys.exit()
    df_flx = resample_timestep(df_flx, type="FLUX", time_step=freq)

    vpd_min = np.floor(df_flx["VPD"].min())
    vpd_max = np.ceil(df_flx["VPD"].max())
    bins = np.arange(vpd_min, vpd_max + 0.5, 0.5)

    df_flx["VPD_bin"] = pd.cut(df_flx["VPD"], bins=bins)

    # Bin mean VPD and GPP for observations
    binned_flx = df_flx.groupby("VPD_bin", observed=True).agg(
        mean_VPD=("VPD", "mean"),
        mean_GPP=("GPP", "mean")
    ).dropna()

    # Apply same binning to df1 and df2
    df1 = df1.copy()
    df1["VPD_bin"] = df_flx["VPD_bin"]

    binned_df1 = df1.groupby("VPD_bin", observed=True).agg(
        mean_GPP=("GPP", "mean")
    ).dropna()

    df2 = df2.copy()
    df2["VPD_bin"] = df_flx["VPD_bin"]

    binned_df2 = df2.groupby("VPD_bin", observed=True).agg(
        mean_GPP=("GPP", "mean")
    ).dropna()

    if isinstance(binned_flx.index, pd.CategoricalIndex) and isinstance(binned_flx.index.categories, pd.IntervalIndex):
        interval_index = binned_flx.index.categories
        bin_centers = binned_flx.index.map(lambda interval: interval.mid)
        binned_flx["bin_center"] = bin_centers
    else:
        df_flx["VPD_bin"] = pd.cut(df_flx["VPD"], bins=bins)
        binned_flx = df_flx.groupby("VPD_bin", observed=True).agg(
            mean_VPD=("VPD", "mean"),
            mean_GPP=("GPP", "mean")
        ).dropna()
        bin_centers = binned_flx.index.map(lambda interval: interval.mid)
        binned_flx["bin_center"] = bin_centers

    colours = plt.cm.Set2(np.linspace(0, 1, 7))

    fig = plt.figure(figsize=(9,6))
    fig.subplots_adjust(hspace=0.1)
    fig.subplots_adjust(wspace=0.2)
    plt.rcParams['text.usetex'] = False
    plt.rcParams['font.family'] = "sans-serif"
    plt.rcParams['font.sans-serif'] = "Helvetica"
    plt.rcParams['axes.labelsize'] = 12
    plt.rcParams['font.size'] = 12
    plt.rcParams['legend.fontsize'] = 8
    plt.rcParams['xtick.labelsize'] = 12
    plt.rcParams['ytick.labelsize'] = 12

    ax1 = fig.add_subplot(1,1,1)


    x = df_flx["VPD"].values
    y = df_flx["GPP"].values

    # Compute the point density with KDE
    xy = np.vstack([x, y])
    kde = gaussian_kde(xy)
    densities = kde(xy)
    alpha_min, alpha_max = 0.1, 1.0
    densities_norm = (densities - densities.min()) / (densities.max() - densities.min())
    size_min, size_max = 10, 60
    sizes = size_min + densities_norm * (size_max - size_min)
    alphas = alpha_min + densities_norm * (alpha_max - alpha_min)
    for xi, yi, ai, si in zip(x, y, alphas, sizes):
        ax1.scatter(xi, yi, color=colours[1], alpha=ai, s=si, edgecolors='none')


    x = df_flx["VPD"].values
    y = df1["GPP"].values

    # Compute the point density with KDE
    xy = np.vstack([x, y])
    kde = gaussian_kde(xy)
    densities = kde(xy)
    alpha_min, alpha_max = 0.1, 1.0
    densities_norm = (densities - densities.min()) / (densities.max() - densities.min())
    size_min, size_max = 10, 60
    sizes = size_min + densities_norm * (size_max - size_min)
    alphas = alpha_min + densities_norm * (alpha_max - alpha_min)
    for xi, yi, ai, si in zip(x, y, alphas, sizes):
        ax1.scatter(xi, yi, color=colours[0], alpha=ai, s=si, edgecolors='none')

    x = df_flx["VPD"].values
    y = df2["GPP"].values

    # Compute the point density with KDE
    xy = np.vstack([x, y])
    kde = gaussian_kde(xy)
    densities = kde(xy)
    alpha_min, alpha_max = 0.1, 1.0
    densities_norm = (densities - densities.min()) / (densities.max() - densities.min())
    size_min, size_max = 10, 60
    sizes = size_min + densities_norm * (size_max - size_min)
    alphas = alpha_min + densities_norm * (alpha_max - alpha_min)
    for xi, yi, ai, si in zip(x, y, alphas, sizes):
        ax1.scatter(xi, yi, color=colours[2], alpha=ai, s=si, edgecolors='none')

    #ax1.scatter(df_flx["VPD"], df_flx["GPP"],
    #            c=colours[1], alpha=0.1, s=30, label="_nolegend_", marker="o",
    #            edgecolors='none', zorder=3)


    #ax1.scatter(df_flx["VPD"], df1["GPP"],
    #            c=colours[0], alpha=0.1, s=30, label="_nolegend_", marker="o",
    #            edgecolors='none', zorder=3)
    #ax1.scatter(df_flx["VPD"], df2["GPP"],
    #            c=colours[2], alpha=0.1, s=30, label="_nolegend_", marker="o",
    #            edgecolors='none', zorder=3)
    print(binned_flx["bin_center"])
    ax1.scatter(binned_flx["bin_center"], binned_flx["mean_GPP"],
                c=colours[1], label="Observations", s=80, marker="o",
                zorder=1, edgecolor="black", linewidth=1)
    ax1.scatter(binned_flx["bin_center"], binned_df1["mean_GPP"],
                c=colours[0], label="JULES", s=80, marker="o",
                zorder=1, edgecolor="black", linewidth=1)
    ax1.scatter(binned_flx["bin_center"], binned_df2["mean_GPP"],
                c=colours[2], label="JULES: Profit-Max", s=80, marker="o",
                zorder=1, edgecolor="black", linewidth=1)



    ax1.set_xlabel("Daily maximum VPD (kPa)", fontsize=12)
    ax1.set_ylabel("GPP (g C m$^{-2}$ d$^{-1}$)", fontsize=12)

    #ax1.set_xlim(0, 4)
    ax1.set_ylim(-0.5, 10)
    #from matplotlib.ticker import MaxNLocator
    ##ax1.yaxis.set_major_locator(MaxNLocator(5))
    #ax2.yaxis.set_major_locator(MaxNLocator(5))
    #axx4.yaxis.set_major_locator(MaxNLocator(5))
    #ax4.yaxis.set_major_locator(MaxNLocator(4))

    #axx1.yaxis.set_major_locator(MaxNLocator(3))
    #axx2.yaxis.set_major_locator(MaxNLocator(3))

    leg1 = ax1.legend(numpoints=1, loc="upper right", frameon=False, ncol=1,
                      fontsize=12)
    if plot_fname is None:
        plt.show()
    else:
        #fig.autofmt_xdate()
        #fig.savefig(plot_fname, bbox_inches='tight', pad_inches=0.1)
        fig.savefig(plot_fname, dpi=300, bbox_inches='tight', pad_inches=0.1)

def read_cable_file(fname, type=None):
    import xarray as xr

    if type == "CABLE":
        #vars_to_keep = ['weighted_psi_soil','psi_leaf','psi_soil','SoilMoist',\
        #                'LAI','GPP','Qle','TVeg','NEE']
        vars_to_keep = ['LAI','GPP','Qle','TVeg','NEE','SoilMoist', 'Fwsoil', 'ESoil', 'ECanop',
                        'psi_can', 'psi_rootzone']
    elif type == "FLUX":
        vars_to_keep = ['Qle', 'SWC_10_1', 'SWC_10_2', 'SWC_20_1', 'SWC_20_2', 'SWC_50_1', 'SWC_50_2']
        #vars_to_keep = ['GPP','Qle']

    elif type == "MET":
        #vars_to_keep = ['Rainf']
        vars_to_keep = ['Precip', 'Tair', 'Qair', 'Psurf']

    ds = xr.open_dataset(fname, decode_times=False)
    #print(list(ds.keys()))
    time_jump = int(ds.time[1].values) - int(ds.time[0].values)

    if time_jump == 3600:
        freq = "H"
    elif time_jump == 1800:
        freq = "30min"
    elif time_jump == 10800:
        freq = "3H"
    else:
        raise("Time problem")

    units, reference_date = ds.time.attrs['units'].split('since')
    #df = ds[vars_to_keep].squeeze(dim=["x","y","soil"], drop=True).to_dataframe()

    if type == "CABLE":

        ds = ds[vars_to_keep].squeeze(dim=["x","y"], drop=True)
        df = pd.DataFrame(ds['GPP'].values[:], columns=['GPP'])
        df['LAI'] = ds['LAI'].values[:]
        df['NEE'] = ds['NEE'].values[:]
        df['Qle'] = ds['Qle'].values[:]
        df['TVeg'] = ds['TVeg'].values[:]
        df['beta'] = ds['Fwsoil'].values[:]
        df['ESoil'] = ds['ESoil'].values[:]
        df['ECanop'] = ds['ECanop'].values[:]
        df['psi_can'] = ds['psi_can'].values[:]
        df['psi_rootzone'] = ds['psi_rootzone'].values[:]
        zse = np.array([.022, .058, .154, .409, 1.085, 2.872])

        frac1 = zse[0] / sum(zse)
        frac2 = zse[1] / sum(zse)
        frac3 = zse[2] / sum(zse)
        frac4 = zse[3] / sum(zse)
        frac5 = zse[4] / sum(zse)
        frac6 = zse[5] / sum(zse)

        df['theta_weight'] = (ds['SoilMoist'][:,0] * frac1) + \
                             (ds['SoilMoist'][:,1] * frac2) + \
                             (ds['SoilMoist'][:,2] * frac3) + \
                             (ds['SoilMoist'][:,3] * frac4) + \
                             (ds['SoilMoist'][:,4] * frac5) + \
                             (ds['SoilMoist'][:,5] * frac6)

        frac1 = zse[0] / np.sum(zse[0:3])
        frac2 = zse[1] / np.sum(zse[0:3])
        frac3 = zse[2] / np.sum(zse[0:3])


        df['theta_20'] = (ds['SoilMoist'][:,0] * frac1) + \
                         (ds['SoilMoist'][:,1] * frac2) + \
                         (ds['SoilMoist'][:,2] * frac3)

        frac1 = zse[0] / np.sum(zse[0:4])
        frac2 = zse[1] / np.sum(zse[0:4])
        frac3 = zse[2] / np.sum(zse[0:4])
        frac4 = zse[3] / np.sum(zse[0:4])


        df['theta_50'] = (ds['SoilMoist'][:,0] * frac1) + \
                         (ds['SoilMoist'][:,1] * frac2) + \
                         (ds['SoilMoist'][:,2] * frac3) + \
                         (ds['SoilMoist'][:,3] * frac4)


    elif type == "MET":
        ds = ds[vars_to_keep].squeeze(dim=["x","y"], drop=True)
        #df = pd.DataFrame(ds['Rainf'], columns=['Rainf'])
        df = pd.DataFrame(ds['Precip'], columns=['Precip'])

        df['Tair'] = ds['Tair'].values[:] - 273.15
        df['Qair'] = ds['Qair'].values[:]
        df['Psurf'] = ds['Psurf'].values[:]
        df['VPD'] = qair_to_vpd(df['Qair'], df['Tair'], df['Psurf'])

    elif type == "FLUX":
        ds = ds[vars_to_keep].squeeze(dim=["x","y"], drop=True)
        df = pd.DataFrame(ds['Qle'].values[:], columns=['Qle'])
        df['GPP'] = ds['GPP'].values[:]

    start = reference_date.strip()[0:19].replace("-","/")
    #start = reference_date.strip().split(" ")[0].replace("-","/")
    df['dates'] = pd.date_range(start=start, periods=len(df), freq=freq)
    df = df.set_index('dates')

    return df

def resample_timestep(df, type=None, time_step='30min'):

    # Constants
    UMOL_TO_MOL = 1E-6
    MOL_C_TO_GRAMS_C = 12.0
    KG_TO_G = 1000.0

    # Time step conversion factor
    if time_step == '30min':
        SEC_CONVERSION = 1800.0
    elif time_step == 'hour':
        SEC_CONVERSION = 3600.0
    else:
        raise ValueError("Invalid time_step. Choose '30min' or 'hour'.")

    # Transformation functions for common operations
    def apply_conversion(data, conversion_factor):
        return data * conversion_factor

    def handle_negative_values(data, column):
        """Replace negative values in a column with NaN."""
        data.loc[data[column] < 0, column] = np.nan

    # Define transformations and aggregation methods based on the type
    if type == "JULES":
        df['GPP'] = apply_conversion(df['GPP'], KG_TO_G * SEC_CONVERSION)
        df['TVeg'] = apply_conversion(df['TVeg'], SEC_CONVERSION)
        df['Evap'] = apply_conversion(df['Evap'], SEC_CONVERSION)
        handle_negative_values(df, "Qle")
        aggregation_methods = {
            'GPP': 'sum', 'TVeg': 'sum', 'Qle': 'mean', 'LAI': 'mean',
            'SoilMoist1': 'mean', 'SoilMoist2': 'mean', 'SoilMoist3': 'mean',
            'SoilMoist4': 'mean', 'beta': 'min'
        }

    elif type == "CABLE":
        df['GPP'] = apply_conversion(df['GPP'], UMOL_TO_MOL * MOL_C_TO_GRAMS_C * SEC_CONVERSION)
        df['TVeg'] = apply_conversion(df['TVeg'], SEC_CONVERSION)
        df['ESoil'] = apply_conversion(df['ESoil'], SEC_CONVERSION)
        df['ECanop'] = apply_conversion(df['ECanop'], SEC_CONVERSION)
        handle_negative_values(df, "Qle")
        aggregation_methods = {
            'GPP': 'sum', 'TVeg': 'sum', 'Qle': 'mean', 'LAI': 'mean',
            'theta_weight': 'mean', 'theta_20': 'mean', 'theta_50': 'mean',
            'beta': 'min', 'ESoil': 'sum', 'ECanop': 'sum',
            'psi_can': 'min', 'psi_rootzone': 'min'
        }

    elif type == "FLUX":
        df['GPP'] = apply_conversion(df['GPP'], UMOL_TO_MOL * MOL_C_TO_GRAMS_C * SEC_CONVERSION)
        handle_negative_values(df, "Qle")
        aggregation_methods = {
            'Qle': 'mean', 'GPP': 'sum', 'Precip': 'sum', 'VPD': 'max'
        }

    elif type == "MET":
        df['Precip'] = apply_conversion(df['Precip'], SEC_CONVERSION)
        aggregation_methods = {
            'Precip': 'sum', 'Tair': 'max', 'Qair': 'mean',
            'Psurf': 'mean', 'VPD': 'max'
        }

    else:
        raise ValueError("Invalid type provided. Choose from 'JULES', 'CABLE', 'FLUX', or 'MET'.")

    # Resample and aggregate data
    resampled_df = df.resample("D").agg(aggregation_methods)

    return resampled_df

def read_jules_file(fname, zse, type=None):
    # Define variables to keep based on the type
    vars_to_keep = ['GPP', 'Qle', 'Qh', 'LAI', 'TVeg', 'Evap',\
                    'SoilMoist', 'fsmc']
    if type == "hydraulics":
        vars_to_keep += ['psi_root_zone_pft', 'psi_leaf_pft']

    # Load dataset
    ds = xr.open_dataset(fname, decode_times=False)

    # Determine frequency based on time step
    time_jump = int(ds.time[1].values) - int(ds.time[0].values)
    freq_map = {3600: "H", 1800: "30min", 10800: "3H"}
    freq = freq_map.get(time_jump)

    if not freq:
        raise ValueError("Unsupported time step detected in the dataset.")

    # Extract units and reference date from time attributes
    _, reference_date = ds.time.attrs['units'].split('since')

    ds = ds[vars_to_keep].squeeze(dim=["x","y"], drop=True)
    df = pd.DataFrame(ds['GPP'].values[:], columns=['GPP'])

    df['Qle'] = ds['Qle'].values[:]
    df['Qh'] = ds['Qh'].values[:]
    df['LAI'] = ds['LAI'].values[:]
    df['TVeg'] = ds['TVeg'].values[:]
    df['Evap'] = ds['Evap'].values[:]
    df['beta'] = ds['fsmc'][:,0] # just EBF (But only using one pft)
    if type == "hydraulics":
        df['psi_rootzone'] = ds['psi_root_zone_pft'][:,0] # just EBF (But only using one pft)
        df['psi_can'] = ds['psi_leaf_pft'][:,0] # just EBF (But only using one pft)


    df['SoilMoist1'] = ds['SoilMoist'].values[:,0] / (zse[0] * 1000) # divided by soil thickness (m) x water density (kg/m3 = 1000)
    df['SoilMoist2'] = ds['SoilMoist'].values[:,1] / (zse[1] * 1000)
    df['SoilMoist3'] = ds['SoilMoist'].values[:,2] / (zse[2] * 1000)
    df['SoilMoist4'] = ds['SoilMoist'].values[:,3] / (zse[3] * 1000)

    #def compute_weighted_avg(soil_moist, weights):
    #    return (soil_moist / zse[:len(weights)] * weights).sum(axis=1)
    #total_thickness = zse.sum()
    #df['theta_weight'] = compute_weighted_avg(ds['SoilMoist'], zse / (total_thickness * 1000)


    # Add date index
    start = reference_date.strip().split()[0].replace("-", "/")
    df['dates'] = pd.date_range(start=start, periods=len(df), freq=freq)
    df.set_index('dates', inplace=True)

    return df, freq

def label_generator(case='lower', start='', end=''):
    choose_type = {'lower': string.ascii_lowercase,
                   'upper': string.ascii_uppercase}
    generator = ('%s%s%s' %(start, letter, end) for letter in choose_type[case])

    return generator

def qair_to_vpd(qair, tair, press):
    """
    Qair : float
        specific humidity [kg kg-1]
    tair : float
        air temperature [deg C]
    press : float
        air pressure [Pa]
    """

    PA_TO_KPA = 0.001
    HPA_TO_PA = 100.0

    # saturation vapor pressure (Pa)
    es = HPA_TO_PA * 6.112 * np.exp((17.67 * tair) / (243.5 + tair))

    # vapor pressure
    ea = (qair * press) / (0.622 + (1.0 - 0.622) * qair)

    vpd = (es - ea) * PA_TO_KPA

    vpd = np.where(vpd < 0.05, 0.05, vpd)

    return vpd

def read_flux_file(fname):

    # Read the CSV file
    df = pd.read_csv(fname)

    # Convert timestamp to datetime and set as index
    df['date'] = pd.to_datetime(df['TIMESTAMP_START'], format='%Y%m%d%H%M')
    df.set_index('date', inplace=True)

    # Drop unnecessary columns
    df.drop(columns=['TIMESTAMP_START', 'TIMESTAMP_END'], inplace=True)

    # Add time-based columns
    df['year'] = df.index.year
    df['doy'] = df.index.dayofyear
    df['hod'] = df.index.hour

    # Rename columns for consistency
    rename_map = {
        "GPP_NT_VUT_REF": "GPP",
        "LE_F_MDS": "Qle",
        "H_F_MDS": "Qh",
        "P_ERA": "Precip",
        "VPD_F_MDS": "VPD",
    }
    df.rename(columns=rename_map, inplace=True)

    # Keep only relevant variables
    vars_to_keep = list(rename_map.values())
    df = df[vars_to_keep]
    df.VPD *= 0.1 # hpa to kpa

    return df


if __name__ == "__main__":


    site = "FR-Pue"

    parser = argparse.ArgumentParser(description="A simple command line parser to read a filename")
    parser.add_argument('plot_fname', type=str, nargs='?',  default='VPD_sensitivity.png')

    # Parse the command-line arguments
    args = parser.parse_args()

    # Access the filename
    plot_fname = args.plot_fname

    output_dir = "outputs"

    fname_ctl = "/Users/xj21307/research/JULES/runs/roses/FR_Pue/FR_Pue_prescribed_LAI/outputs/FR_Pue/FR_Pue_fluxnet2015.FR-Pue.nc"
    fname_sperry = "/Users/xj21307/research/JULES/runs/roses/FR_Pue/FR_Pue_gs_opt/outputs/FR_Pue/local_FR_Pue_fluxnet2015_FR_Pue.FR_Pue.nc"




    #fname_flux = "/Volumes/storage/FLUXNET2015/data/halfhourly/FLX_FR-Pue_FLUXNET2015_FULLSET_HH_2000-2014_2-4.csv"
    fname_flux = "FLX_FR-Pue_FLUXNET2015_FULLSET_HH_2000-2014_2-4.csv"

    # Soil layer thickness (mm)
    #zse = np.array([0.1000,0.2500,0.6500,2.0000]) # 3.0 m
    zse = np.array([0.1,0.15,0.2,0.25]) # 0.7 m

    #odir = "/Users/xj21307/Desktop/"
    odir = "plots/"
    plot_fname = os.path.join(odir, plot_fname)

    main(site, fname_flux, fname_ctl, fname_sperry, zse, plot_fname=plot_fname)
