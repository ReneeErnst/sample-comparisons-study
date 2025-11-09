from itertools import combinations

import numpy as np
import pandas as pd
import pingouin as pg
import statsmodels.formula.api as smf
from scipy import stats


def pearsons_correlation_matrix(df_corrs: pd.DataFrame) -> pd.DataFrame:
    """
    Generate a cleaned-up correlation matrix, skipping pairs with insufficient data.

    This function iterates through all unique pairs of columns, calculates their
    correlation if they have at least two valid (non-NaN) overlapping data points,
    and skips them otherwise.

    Args:
        df_corrs (pd.DataFrame): DataFrame containing the data for correlation analysis.

    Returns:
        pd.DataFrame: A cleaned-up DataFrame containing correlation statistics.

    Raises:
        ValueError: If no column pairs have at least 2 valid data points.
    """
    results = []
    for col_x, col_y in combinations(df_corrs.columns, 2):
        df_pair = df_corrs[[col_x, col_y]].dropna()

        # Check if at least 2 valid data points remain
        if len(df_pair) < 2:
            continue

        corr_result = pg.corr(df_pair[col_x], df_pair[col_y])

        corr_result["X"] = col_x
        corr_result["Y"] = col_y

        results.append(corr_result)

    if not results:
        raise ValueError(
            "No column pairs with sufficient data (>= 2 valid points) were found."
        )

    # Combine all the individual correlation results into one DataFrame
    df_corr_matrix = pd.concat(results, ignore_index=True)

    df_corr_matrix["df"] = df_corr_matrix["n"] - 2
    df_corr_matrix = df_corr_matrix.rename(
        columns={"n": "Sample Size", "p-val": "p-value"}
    )
    final_columns = ["X", "Y", "r", "CI95%", "p-value", "df", "Sample Size"]

    return df_corr_matrix[final_columns]


def compare_correlation_matrices(
    corr_df1: pd.DataFrame, corr_df2: pd.DataFrame
) -> pd.DataFrame:
    """
    Compares correlation coefficients between two independent groups.

    This function takes two DataFrames produced by pearsons_correlation_matrix,
    aligns the correlation pairs, and tests for a significant difference using
    Fisher's z-transformation.

    Args:
        corr_df1 (pd.DataFrame): Correlation matrix for group 1.
        corr_df2 (pd.DataFrame): Correlation matrix for group 2.

    Returns:
        pd.DataFrame: A summary of the comparison for each variable pair.
    """
    # 1. Standardize variable pairs to ensure ('A', 'B') matches ('B', 'A')
    corr_df1["pair"] = corr_df1.apply(
        lambda row: tuple(sorted((row["X"], row["Y"]))), axis=1
    )
    corr_df2["pair"] = corr_df2.apply(
        lambda row: tuple(sorted((row["X"], row["Y"]))), axis=1
    )

    # 2. Merge the two DataFrames on the standardized pair
    merged_df = pd.merge(corr_df1, corr_df2, on="pair", suffixes=("_g1", "_g2"))

    # If no common pairs are found, return an empty DataFrame
    if merged_df.empty:
        print("No common correlation pairs found between the two groups.")
        return pd.DataFrame()

    # Extract r and n for vectorized calculation
    r1, n1 = merged_df["r_g1"], merged_df["Sample Size_g1"]
    r2, n2 = merged_df["r_g2"], merged_df["Sample Size_g2"]

    # 3. Perform Fisher's z-transformation test
    z1, z2 = np.arctanh(r1), np.arctanh(r2)
    se_diff = np.sqrt(1 / (n1 - 3) + 1 / (n2 - 3))
    z_stat = (z1 - z2) / se_diff
    p_value = 2 * (1 - stats.norm.cdf(abs(z_stat)))

    # 4. Assemble the final results DataFrame
    results_df = pd.DataFrame(
        {
            "X": merged_df["X_g1"],
            "Y": merged_df["Y_g1"],
            "r_g1": r1,
            "n_g1": n1,
            "r_g2": r2,
            "n_g2": n2,
            "z_stat": z_stat,
            "p_value_diff": p_value,
        }
    )

    return results_df.round(4)


def run_moderation_analysis(
    df: pd.DataFrame, dv_col: str, iv_centered_col: str, moderator_coded_col: str
):
    """
    Runs a moderation analysis using OLS regression.

    Args:
        df (pd.DataFrame): The prepared DataFrame (from prepare_moderation_data).
        dv_col (str): The name of the dependent variable (DV) column.
        iv_centered_col (str): The name of the mean-centered IV column.
        moderator_coded_col (str): The name of the dummy-coded moderator column.

    Returns:
        statsmodels.regression.linear_model.RegressionResultsWrapper:
            The fitted model object.
    """
    # Construct the formula for the moderation model
    formula = f"{dv_col} ~ {iv_centered_col} * {moderator_coded_col}"

    # Fit the Ordinary Least Squares (OLS) model
    model = smf.ols(formula=formula, data=df, missing="drop").fit()

    return model
