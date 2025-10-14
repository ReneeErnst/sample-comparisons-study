import pandas as pd
import pingouin as pg


def pearsons_correlation_matrix(df_corrs: pd.DataFrame) -> pd.DataFrame:
    """
    Generate a cleaned-up correlation matrix with additional statistics.

    This function computes pairwise correlations using Pingouin's `pairwise_corr`
    function and then enhances the resulting DataFrame by adding degrees of freedom,
    renaming columns for clarity, and removing unnecessary columns.

    Args:
        df_corrs (pd.DataFrame): DataFrame containing the data for correlation analysis.

    Returns:
        pd.DataFrame: A cleaned-up DataFrame containing correlation coefficients,
                      confidence intervals, p-values, degrees of freedom, and sample sizes.
    """

    df_corr_matrix = pg.pairwise_corr(df_corrs)

    # Calculate and add the 'df' (degrees of freedom) column
    df_corr_matrix["df"] = df_corr_matrix["n"] - 2

    # Rename columns for clarity
    df_corr_matrix = df_corr_matrix.rename(
        columns={"n": "Sample Size", "p-unc": "p-value"}
    )

    # Columns to keep
    final_columns = ["X", "Y", "r", "CI95%", "p-value", "df", "Sample Size"]

    return df_corr_matrix[final_columns]
