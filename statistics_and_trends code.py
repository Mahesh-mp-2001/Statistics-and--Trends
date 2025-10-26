

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.stats as ss # type: ignore


def plot_relational_plot(df):
    """Create a relational plot and save to 'relational_plot.png'."""
    if {'year', 'fossil_co2_emissions_tons', 'gdp_real_usd'}.issubset(df.columns):
        # Line plot with twin-axes
        fig = plt.figure(figsize=(9, 5))
        x = df['year']
        y1 = df['fossil_co2_emissions_tons']
        y2 = df['gdp_real_usd']
        plt.plot(x, y1, marker='o', linewidth=1.8)
        plt.title('CO2 Emissions over Time')
        plt.xlabel('Year')
        plt.ylabel('Fossil CO2 Emissions (tons)')
    else:
        # Fallback: scatter of first two numeric columns
        num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        fig = plt.figure(figsize=(7, 4))
        if len(num_cols) >= 2:
            x, y = num_cols[0], num_cols[1]
            plt.scatter(df[x], df[y], s=16, alpha=0.7)
            plt.xlabel(x)
            plt.ylabel(y)
            plt.title(f'Relational Plot: {y} vs {x}')
        else:
            plt.text(0.5, 0.5, 'Not enough numeric columns', ha='center')
    plt.tight_layout()
    plt.savefig('relational_plot.png', dpi=300)
    plt.close()
    return


def plot_categorical_plot(df):
    """Create a categorical plot and save to 'categorical_plot.png'."""
    fig = plt.figure(figsize=(7, 4))
    if {'gdp_growth', 'year'}.issubset(df.columns):
        tmp = df[['year', 'gdp_growth']].dropna().copy()
        tmp['decade'] = (tmp['year'] // 10) * 10
        g = tmp.groupby('decade', as_index=False)['gdp_growth'].mean()
        plt.bar(g['decade'].astype(int).astype(str), g['gdp_growth'])
        plt.xlabel('Decade')
        plt.ylabel('Mean GDP Growth (%)')
        plt.title('Mean GDP Growth by Decade')
    else:
        num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        if num_cols:
            col = num_cols[0]
            plt.hist(df[col].dropna(), bins=20)
            plt.xlabel(col)
            plt.ylabel('Frequency')
            plt.title(f'Histogram of {col}')
        else:
            plt.text(0.5, 0.5, 'No numeric data available', ha='center')
    plt.tight_layout()
    plt.savefig('categorical_plot.png', dpi=300)
    plt.close()
    return


def plot_statistical_plot(df):
    """Create a correlation heatmap with matplotlib and save to 'statistical_plot.png'."""
    num_df = df.select_dtypes(include=[np.number])
    fig = plt.figure(figsize=(8, 6))
    if num_df.shape[1] >= 2:
        try:
            corr = num_df.corr(numeric_only=True)
        except TypeError:
            corr = num_df.corr()
        im = plt.imshow(corr, aspect='equal')
        plt.colorbar(im, fraction=0.046, pad=0.04)
        labels = num_df.columns.tolist()
        plt.xticks(range(len(labels)), labels, rotation=45, ha='right')
        plt.yticks(range(len(labels)), labels)
        plt.title('Correlation Heatmap (Matplotlib)')
        # overlay values
        for i in range(len(labels)):
            for j in range(len(labels)):
                val = corr.iloc[i, j]
                plt.text(j, i, f'{val:.2f}', ha='center', va='center', fontsize=8)
    else:
        plt.text(0.5, 0.5, 'Not enough numeric columns', ha='center')
    plt.tight_layout()
    plt.savefig('statistical_plot.png', dpi=300)
    plt.close()
    return


def statistical_analysis(df, col: str):
    """Return (mean, stddev, skew, excess_kurtosis) for the given column."""
    series = pd.to_numeric(df[col], errors='coerce').dropna()
    mean = float(series.mean())
    stddev = float(series.std(ddof=1))
    skew = float(ss.skew(series, bias=False, nan_policy='omit'))
    excess_kurtosis = float(ss.kurtosis(series, fisher=True, bias=False, nan_policy='omit'))
    return mean, stddev, skew, excess_kurtosis


def preprocessing(df):
    """Minimal preprocessing & quick prints."""
    df = df.copy()
    print('\\nHead():\\n', df.head())
    print('\\nDescribe():\\n', df.describe(include='all'))
    num_df = df.select_dtypes(include=[np.number])
    if not num_df.empty:
        try:
            corr = num_df.corr(numeric_only=True)
        except TypeError:
            corr = num_df.corr()
        print('\\nCorrelation (numeric):\\n', corr)
    return df


def writing(moments, col):
    """Print a human-readable interpretation of the four moments."""
    mean, stddev, skew, excess_kurtosis = moments
    print(f'For the attribute {col}:')
    print(f'Mean = {mean:.2f}, Standard Deviation = {stddev:.2f}, '
          f'Skewness = {skew:.2f}, Excess Kurtosis = {excess_kurtosis:.2f}.')
    skew_text = 'not skewed'
    if skew > 0.5:
        skew_text = 'right-skewed'
    elif skew < -0.5:
        skew_text = 'left-skewed'
    if excess_kurtosis > 0.5:
        kurt_text = 'leptokurtic (heavy tails)'
    elif excess_kurtosis < -0.5:
        kurt_text = 'platykurtic (light tails)'
    else:
        kurt_text = 'mesokurtic (normal-like)'
    print(f'The distribution is {skew_text} and {kurt_text}.')
    return


def main():
    df = pd.read_csv('data.csv')
    df = preprocessing(df)
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if not num_cols:
        raise ValueError('No numeric columns found for statistical analysis.')
    col = sorted(num_cols, key=lambda c: df[c].isna().sum())[0]
    plot_relational_plot(df)
    plot_statistical_plot(df)
    plot_categorical_plot(df)
    moments = statistical_analysis(df, col)
    writing(moments, col)


if __name__ == '__main__':
    main()
