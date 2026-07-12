import numpy as np
import pandas as pd

INPUT_CSV = "data/cluster_3.csv"
PARAMS_CSV = "data/normalization_params.csv"
OUTPUT_CSV = "data/cluster_3_denormalized.csv"


def main():
    df = pd.read_csv(INPUT_CSV)
    params = pd.read_csv(PARAMS_CSV)

    dim_cols = [c for c in df.columns if c.startswith("dim_")]
    meta_cols = [c for c in df.columns if not c.startswith("dim_")]

    mins = np.array([params.loc[i, "min"] for i in range(len(dim_cols))])
    maxs = np.array([params.loc[i, "max"] for i in range(len(dim_cols))])
    rng = maxs - mins

    norm_vals = df[dim_cols].values
    denorm_vals = norm_vals * rng + mins

    denorm_df = pd.DataFrame(denorm_vals, columns=dim_cols)
    result = pd.concat([df[meta_cols], denorm_df], axis=1)

    result.to_csv(OUTPUT_CSV, index=False)
    print(f"Archivo desnormalizado guardado en {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
