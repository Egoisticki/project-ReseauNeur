import os, random
import numpy as np
import torch

CFG = {

    'DATA_DIR'   : 'data',
    'OUTPUT_DIR' : 'results',

    'N_BANDS'     : 10,
    'N_TIMESTEPS' : 36,

    'N_PER_CLASS_TV' : 300,
    'TRAIN_RATIO'    : 0.8,
    'N_STAGES'       : 3,
    'N_HEAD'         : 5,
    'D_MODEL'        : 10,
    'BATCH_SIZE'     : 32,
    'N_EPOCHS'       : 200,
    'LR'             : 0.001,
    'WEIGHT_DECAY'   : 0.0001,
    'SEED'           : 42,
}

STATES = {
    'arkansas': {
        'csv_s2'  : 'arkansas_samples_2021.csv',
        'csv_cov' : 'arkansas_covariates_2021.csv',
        'classes' : {1:'Corn', 2:'Cotton', 3:'Rice', 4:'Soybeans', 99:'Others'},
        'label_map': {1:0, 2:1, 3:2, 4:3, 99:4},
        'n_classes': 5,
    },
    'california': {
        'csv_s2'  : 'california_samples_2021.csv',
        'csv_cov' : 'california_covariates_2021.csv',
        'classes' : {1:'Grapes', 2:'Rice', 3:'Alfalfa',
                     4:'Almonds', 5:'Pistachios', 99:'Others'},
        'label_map': {1:0, 2:1, 3:2, 4:3, 5:4, 99:5},
        'n_classes': 6,
    },
}

COV_GROUPS = {
    'climate' : ['clim_temp_mean', 'clim_precip_annual',
                 'clim_srad_annual', 'clim_wind_mean'],
    'soil'    : ['soil_ph', 'soil_oc', 'soil_clay',
                 'soil_sand', 'soil_bulk_density'],
    'topo'    : ['topo_elevation', 'topo_slope', 'topo_aspect'],
}
COV_ALL = (COV_GROUPS['climate'] +
           COV_GROUPS['soil']    +
           COV_GROUPS['topo'])

ABLATION_CONFIGS = {
    'S2_only'    : [],
    'S2_Climate' : COV_GROUPS['climate'],
    'S2_Soil'    : COV_GROUPS['soil'],
    'S2_Topo'    : COV_GROUPS['topo'],
    'S2_All'     : COV_ALL,
}

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def ensure_output_dirs(base: str = 'results'):
    for sub in ['models', 'metrics', 'visualizations']:
        os.makedirs(os.path.join(base, sub), exist_ok=True)
