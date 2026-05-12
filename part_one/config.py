import os

DATA_DIR   = "data"
OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

REGIONS = {
    "arkansas": {
        "csv_s2":      "arkansas_samples_2021.csv",
        "label_map":   {1: "Corn", 2: "Cotton", 3: "Rice",
                        4: "Soybeans", 99: "Others"},
        "class_names": ["Soybeans", "Rice", "Corn", "Cotton", "Others"],
        "n_classes":   5,
        "n_stage":     3,
        "n_head":      5,
        "kernel_size": 3,
        "lr":          0.001,
    },
    "california": {
        "csv_s2":      "california_samples_2021.csv",
        "label_map":   {1: "Grapes", 2: "Rice", 3: "Alfalfa",
                        4: "Almonds", 5: "Pistachios", 99: "Others"},
        "class_names": ["Grapes", "Rice", "Alfalfa",
                        "Almonds", "Pistachios", "Others"],
        "n_classes":   6,
        "n_stage":     3,
        "n_head":      5,
        "kernel_size": 3,
        "lr":          0.001,
    },
}


N_BANDS     = 10
N_TIMESTEPS = 36


BAND_NAMES = ["Blue", "Green", "Red", "RE1", "RE2",
              "RE3", "NIR", "RE4", "SWIR1", "SWIR2"]

N_TRAIN_PER_CLASS = 240
N_VAL_PER_CLASS   = 60
RANDOM_SEED       = 42

BATCH_SIZE  = 32
N_EPOCHS    = 200
USE_AMP     = True
NUM_WORKERS = 4
PIN_MEMORY  = True
