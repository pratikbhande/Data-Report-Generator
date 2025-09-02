import logging
from typing import Dict, Any, List, Optional, Union, Tuple
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.figure import Figure
import matplotlib.dates as mdates
import matplotlib.ticker as mticker
from matplotlib.patches import Rectangle
import matplotlib
import io
import base64
from pathlib import Path
import colorsys
from datetime import datetime

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("app.log")
    ]
)

# Set the default visualization styles
def set_visualization_defaults():
    """Set default visualization styles for consistent, professional charts."""
    # Important: Use one consistent layout engine to avoid colorbar warnings
    matplotlib.use('Agg')  # Use Agg backend which is non-interactive and stable
    
    # Explicitly set the same layout engine for all figures
    plt.rcParams['figure.constrained_layout.use'] = True
    
    # Use a modern style
    plt.style.use('seaborn-v0_8-whitegrid')
    
    # Set color palette - using a perceptually uniform colormap
    sns.set_palette("viridis")
    
    # Set context for better readability
    sns.set_context("talk")
    
    # Set default figure size
    plt.rcParams['figure.figsize'] = (12, 8)
    
    # Set font sizes
    plt.rcParams['font.size'] = 12
    plt.rcParams['axes.labelsize'] = 14
    plt.rcParams['axes.titlesize'] = 16
    plt.rcParams['xtick.labelsize'] = 11
    plt.rcParams['ytick.labelsize'] = 11
    plt.rcParams['legend.fontsize'] = 12
    plt.rcParams['figure.titlesize'] = 18
    
    # Other aesthetic settings
    plt.rcParams['axes.grid'] = True
    plt.rcParams['grid.alpha'] = 0.3
    plt.rcParams['axes.spines.top'] = False
    plt.rcParams['axes.spines.right'] = False
    
    # Quality settings
    plt.rcParams['savefig.dpi'] = 300
    plt.rcParams['savefig.bbox'] = 'tight'
    plt.rcParams['savefig.pad_inches'] = 0.1

# Call this function to set defaults
set_visualization_defaults()

# Color palette functions
def get_color_palette(n_colors: int, palette_name: str = "viridis") -> List[str]:
    """
    Get a list of hex color codes for a given palette.
    
    Args:
        n_colors: Number of colors needed
        palette_name: Name of the seaborn/matplotlib palette
        
    Returns:
        List[str]: List of hex color codes
    """
    palette = sns.color_palette(palette_name, n_colors=n_colors)
    return [rgb_to_hex(rgb) for rgb in palette]

def rgb_to_hex(rgb_tuple: Tuple[float, float, float]) -> str:
    """Convert an RGB tuple to hex color code."""
    return f"#{int(rgb_tuple[0]*255):02x}{int(rgb_tuple[1]*255):02x}{int(rgb_tuple[2]*255):02x}"

def get_contrasting_text_color(background_color: str) -> str:
    """
    Get a contrasting text color (black or white) based on background color.
    
    Args:
        background_color: Hex color code
        
    Returns:
        str: '#000000' (black) or '#ffffff' (white)
    """
    # Convert hex to RGB
    bg_hex = background_color.lstrip('#')
    bg_rgb = tuple(int(bg_hex[i:i+2], 16) / 255 for i in (0, 2, 4))
    
    # Convert RGB to HSL
    h, l, s = colorsys.rgb_to_hls(*bg_rgb)
    
    # Use lightness to determine text color
    return '#000000' if l > 0.5 else '#ffffff'

def create_basic_plots(df: pd.DataFrame) -> List[Figure]:
    """
    Create a set of basic exploratory data visualizations for a DataFrame.
    
    Args:
        df: The pandas DataFrame to visualize
        
    Returns:
        List[Figure]: A list of matplotlib figures
    """
    figures = []
    
    try:
        # Check if DataFrame is empty
        if df.empty:
            fig, ax = plt.subplots(figsize=(10, 6))
            ax.text(0.5, 0.5, "Empty DataFrame - No plots generated", 
                   horizontalalignment='center', verticalalignment='center',
                   fontsize=16, fontweight='bold')
            ax.set_axis_off()
            fig.tight_layout()
            figures.append(fig)
            return figures
        
        # Data overview figure - shape, dtypes, and missing values summary
        fig, ax = plt.subplots(figsize=(12, 6))
        ax.axis('off')
        
        # Create a summary text box
        summary_text = (
            f"Dataset Overview:\n"
            f"• Rows: {df.shape[0]:,}\n"
            f"• Columns: {df.shape[1]:,}\n"
            f"• Data Types: {', '.join(df.dtypes.value_counts().index.astype(str))}\n"
            f"• Missing Values: {df.isna().sum().sum():,} total ({df.isna().sum().sum() / (df.shape[0] * df.shape[1]):.1%} of all cells)\n"
            f"• Memory Usage: {df.memory_usage(deep=True).sum() / 1e6:.2f} MB"
        )
        
        ax.text(0.5, 0.5, summary_text, ha='center', va='center', 
                fontsize=14, linespacing=1.8,
                bbox=dict(boxstyle='round,pad=1', facecolor='lightblue', alpha=0.4))
        
        plt.tight_layout()
        figures.append(fig)
        
        # Data types count with enhanced styling
        fig, ax = plt.subplots(figsize=(10, 6))
        dtypes_count = df.dtypes.value_counts()
        
        # Get color palette
        colors = get_color_palette(len(dtypes_count), "viridis")
        
        # Create the bar chart
        bars = ax.bar(dtypes_count.index.astype(str), dtypes_count.values, color=colors)
        
        # Add value labels on top of bars
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + 0.1,
                   f'{height:,}', ha='center', va='bottom', fontweight='bold')
        
        ax.set_title('Data Types in Dataset', fontsize=16, fontweight='bold', pad=20)
        ax.set_ylabel('Count', fontsize=14)
        ax.grid(axis='y', linestyle='--', alpha=0.7)
        
        # Add data type percentage annotations
        total_cols = df.shape[1]
        for i, (dtype, count) in enumerate(dtypes_count.items()):
            percentage = count / total_cols * 100
            ax.annotate(f'{percentage:.1f}%', 
                       (i, count/2), 
                       ha='center', 
                       color=get_contrasting_text_color(colors[i]), 
                       fontweight='bold')
        
        plt.tight_layout()
        figures.append(fig)
        
        # Missing values visualization - heatmap or bar chart
        missing = df.isnull().sum()
        if missing.sum() > 0:
            # Create a more visual representation of missing values
            missing_pct = (missing / len(df) * 100).sort_values(ascending=False)
            missing_cols = missing_pct[missing_pct > 0]
            
            if len(missing_cols) <= 20:  # Bar chart for fewer columns
                fig, ax = plt.subplots(figsize=(12, 8))
                
                # Create color gradient based on percentage
                colors = plt.cm.YlOrRd(missing_cols.values / 100)
                
                bars = ax.bar(missing_cols.index, missing_cols.values, color=colors)
                
                # Add value labels on top of bars
                for bar in bars:
                    height = bar.get_height()
                    ax.text(bar.get_x() + bar.get_width()/2., height + 0.5,
                           f'{height:.1f}%', ha='center', va='bottom')
                
                ax.set_title('Missing Values by Column (Percentage)', fontsize=16, fontweight='bold', pad=20)
                ax.set_ylabel('Missing Percentage (%)', fontsize=14)
                ax.set_xlabel('Column', fontsize=14)
                ax.grid(axis='y', linestyle='--', alpha=0.7)
                
                # Rotate x-axis labels for better readability
                plt.xticks(rotation=45, ha='right')
                
                # Add a gradient colorbar - FIXED: Use consistent colorbar approach
                sm = plt.cm.ScalarMappable(cmap=plt.cm.YlOrRd, norm=plt.Normalize(0, 100))
                sm._A = []  # Dummy array for the colorbar
                cbar = plt.colorbar(sm, ax=ax)
                cbar.set_label('Missing Percentage (%)', fontsize=12)
                
                plt.tight_layout()
                figures.append(fig)
            else:  # Heatmap for many columns
                # Create a binary missing values DataFrame (1 for missing, 0 for present)
                missing_binary = df.isnull().astype(int)
                
                # To avoid too many rows, sample or aggregate
                if len(df) > 100:
                    # Create a heatmap showing percentage of missing values in chunks of rows
                    chunk_size = max(1, len(df) // 100)
                    chunks = [missing_binary.iloc[i:i+chunk_size].mean() for i in range(0, len(df), chunk_size)]
                    missing_heatmap = pd.DataFrame(chunks)
                else:
                    missing_heatmap = missing_binary
                
                fig, ax = plt.subplots(figsize=(14, 10))
                
                # Use heatmap with explicit colorbar to avoid layout engine conflicts
                heatmap = sns.heatmap(
                    missing_heatmap, 
                    cmap='YlOrRd', 
                    ax=ax, 
                    cbar_kws={'label': 'Missing Value Percentage'}
                )
                
                ax.set_title('Missing Values Heatmap', fontsize=16, fontweight='bold')
                ax.set_xlabel('Columns', fontsize=14)
                ax.set_ylabel('Rows (or Row Groups)', fontsize=14)
                
                plt.tight_layout()
                figures.append(fig)
        
        # Numerical columns distributions
        num_cols = df.select_dtypes(include=['number']).columns
        if len(num_cols) > 0:
            # Limit to first 5 numeric columns if there are many
            for col in num_cols[:5]:
                fig, ax = plt.subplots(figsize=(12, 8))
                
                # Check for outliers to determine appropriate visualization
                q1 = df[col].quantile(0.25)
                q3 = df[col].quantile(0.75)
                iqr = q3 - q1
                upper_bound = q3 + 1.5 * iqr
                lower_bound = q1 - 1.5 * iqr
                outlier_pct = ((df[col] > upper_bound) | (df[col] < lower_bound)).mean() * 100
                
                # Create a more sophisticated histogram with KDE
                sns.histplot(df[col].dropna(), kde=True, ax=ax, color='steelblue', 
                            edgecolor='black', linewidth=1, alpha=0.7)
                
                # Add a rug plot at the bottom
                sns.rugplot(df[col].dropna(), ax=ax, color='navy', alpha=0.5)
                
                # Add vertical lines for statistics
                median_val = df[col].median()
                mean_val = df[col].mean()
                
                ax.axvline(median_val, color='crimson', linestyle='--', linewidth=2, label=f'Median: {median_val:.2f}')
                ax.axvline(mean_val, color='darkgreen', linestyle='-', linewidth=2, label=f'Mean: {mean_val:.2f}')
                
                # Add statistical annotations
                stats_text = (
                    f"Min: {df[col].min():.2f}\n"
                    f"Max: {df[col].max():.2f}\n"
                    f"Mean: {mean_val:.2f}\n"
                    f"Median: {median_val:.2f}\n"
                    f"Std Dev: {df[col].std():.2f}\n"
                    f"Outliers: {outlier_pct:.1f}%"
                )
                
                # Place the text box in the top right or left corner (avoiding the histogram peak)
                if median_val < df[col].mean():
                    # If right-skewed, put text box on the left
                    ax.text(0.05, 0.95, stats_text, transform=ax.transAxes, fontsize=12,
                          verticalalignment='top', bbox=dict(boxstyle='round,pad=0.5', facecolor='white', alpha=0.8))
                else:
                    # If left-skewed or symmetric, put text box on the right
                    ax.text(0.75, 0.95, stats_text, transform=ax.transAxes, fontsize=12,
                          verticalalignment='top', bbox=dict(boxstyle='round,pad=0.5', facecolor='white', alpha=0.8))
                
                ax.set_title(f'Distribution of {col}', fontsize=16, fontweight='bold', pad=20)
                ax.set_xlabel(col, fontsize=14)
                ax.set_ylabel('Frequency', fontsize=14)
                ax.legend(loc='best', frameon=True, framealpha=0.9)
                
                plt.tight_layout()
                figures.append(fig)
            
            # Correlation heatmap if there are at least 2 numeric columns
            if len(num_cols) >= 2:
                # Create a custom colormap for correlations
                colors = ["#4b0082", "#0000ff", "#ffffff", "#ff0000", "#8b0000"]
                cmap = matplotlib.colors.LinearSegmentedColormap.from_list("custom_corr", colors, N=256)
                
                fig, ax = plt.subplots(figsize=(12, 10))
                corr = df[num_cols].corr()
                
                # Create a mask for the upper triangle
                mask = np.triu(np.ones_like(corr, dtype=bool))
                
                # FIXED: Use consistent approach to heatmap and colorbar
                heatmap = sns.heatmap(
                    corr, 
                    mask=mask,
                    annot=True, 
                    fmt=".2f", 
                    cmap=cmap,
                    vmin=-1, vmax=1, 
                    linewidths=0.5, 
                    cbar_kws={"shrink": 0.8, "label": "Correlation Coefficient"},
                    ax=ax
                )
                
                # Add stronger lines between variables
                for _, spine in ax.spines.items():
                    spine.set_visible(True)
                    spine.set_linewidth(2)
                
                ax.set_title('Correlation Matrix', fontsize=16, fontweight='bold', pad=20)
                
                # Rotate tick labels
                plt.xticks(rotation=45, ha='right')
                plt.yticks(rotation=0)
                
                # Annotate strong correlations (but don't use Rectangle patches as they can cause issues)
                for i in range(len(corr.columns)):
                    for j in range(i):
                        if abs(corr.iloc[i, j]) >= 0.75:
                            # Use text annotation instead of Rectangle
                            ax.text(j+0.5, i+0.5, 'STRONG', 
                                   ha='center', va='center', 
                                   color='lime', fontweight='bold')
                
                plt.tight_layout()
                figures.append(fig)
                
                # Pair plot for most correlated numeric columns (top 4-5)
                if len(num_cols) >= 2:
                    # Find top correlated columns
                    corr_pairs = []
                    for i in range(len(num_cols)):
                        for j in range(i+1, len(num_cols)):
                            corr_value = abs(corr.iloc[i, j])
                            if not np.isnan(corr_value):
                                corr_pairs.append((corr_value, num_cols[i], num_cols[j]))
                    
                    corr_pairs.sort(reverse=True)
                    
                    # Take top correlations (up to 4 pairs, 5-8 columns)
                    top_columns = set()
                    for _, col1, col2 in corr_pairs[:4]:
                        top_columns.add(col1)
                        top_columns.add(col2)
                        if len(top_columns) >= 5:
                            break
                    
                    top_columns = list(top_columns)[:5]  # Limit to 5 columns for readability
                    
                    if len(top_columns) >= 2:
                        # Use PairGrid instead of pairplot for more control
                        g = sns.PairGrid(df[top_columns])
                        g.map_diag(sns.kdeplot)
                        g.map_lower(sns.scatterplot, alpha=0.6)
                        g.map_upper(sns.kdeplot, levels=3)
                        g.fig.suptitle('Pair Plot of Most Correlated Variables', 
                                     fontsize=18, fontweight='bold', y=1.02)
                        
                        figures.append(g.fig)
        
        # Categorical columns distributions with enhanced visuals
        cat_cols = df.select_dtypes(include=['object', 'category']).columns
        if len(cat_cols) > 0:
            # Limit to first 5 categorical columns if there are many
            for col in cat_cols[:5]:
                # Only plot if the number of unique values is reasonable
                if df[col].nunique() <= 20:
                    # Get value counts and percentages
                    value_counts = df[col].value_counts().sort_values(ascending=False).head(10)
                    value_percentages = (value_counts / value_counts.sum() * 100)
                    
                    # Create a figure with two subplots
                    fig, axes = plt.subplots(1, 2, figsize=(18, 8))
                    
                    # Bar chart of counts
                    colors = plt.cm.viridis(np.linspace(0, 0.8, len(value_counts)))
                    bars = axes[0].bar(value_counts.index, value_counts.values, color=colors)
                    
                    # Add value labels on top of bars
                    for bar in bars:
                        height = bar.get_height()
                        axes[0].text(bar.get_x() + bar.get_width()/2., height + 0.1,
                                   f'{height:,}', ha='center', va='bottom', fontweight='bold')
                    
                    axes[0].set_title(f'Top 10 Values in {col}', fontsize=16, fontweight='bold', pad=20)
                    axes[0].set_ylabel('Count', fontsize=14)
                    axes[0].set_xlabel(col, fontsize=14)
                    axes[0].grid(axis='y', linestyle='--', alpha=0.7)
                    
                    # Rotate x-axis labels for better readability
                    plt.setp(axes[0].get_xticklabels(), rotation=45, ha='right')
                    
                    # Pie chart of percentages - FIXED: Use ax.pie() instead of plt.pie()
                    wedges, texts, autotexts = axes[1].pie(
                        value_percentages,
                        labels=value_percentages.index,
                        autopct='%1.1f%%',
                        startangle=90,
                        colors=colors,
                        wedgeprops={'edgecolor': 'white', 'linewidth': 1}
                    )
                    
                    # Styling for pie chart
                    for autotext in autotexts:
                        autotext.set_fontsize(12)
                        autotext.set_fontweight('bold')
                    
                    axes[1].set_title(f'Percentage Distribution of {col}', fontsize=16, fontweight='bold', pad=20)
                    axes[1].axis('equal')  # Equal aspect ratio ensures that pie is drawn as a circle
                    
                    # Add a legend for the pie chart
                    axes[1].legend(
                        wedges, value_counts.index,
                        title="Categories",
                        loc="center left",
                        bbox_to_anchor=(1, 0, 0.5, 1)
                    )
                    
                    plt.tight_layout()
                    figures.append(fig)
                elif df[col].nunique() <= 50:
                    # For more categories, use a simple horizontal bar chart
                    value_counts = df[col].value_counts().sort_values(ascending=True).tail(20)
                    
                    fig, ax = plt.subplots(figsize=(12, 10))
                    
                    # Create color gradient
                    colors = plt.cm.viridis(np.linspace(0, 0.8, len(value_counts)))
                    
                    bars = ax.barh(value_counts.index, value_counts.values, color=colors)
                    
                    # Add value labels
                    for bar in bars:
                        width = bar.get_width()
                        ax.text(width + 0.5, bar.get_y() + bar.get_height()/2,
                               f'{width:,}', ha='left', va='center', fontweight='bold')
                    
                    ax.set_title(f'Top 20 Values in {col}', fontsize=16, fontweight='bold', pad=20)
                    ax.set_xlabel('Count', fontsize=14)
                    ax.set_ylabel(col, fontsize=14)
                    ax.grid(axis='x', linestyle='--', alpha=0.7)
                    
                    plt.tight_layout()
                    figures.append(fig)
        
        # Numeric by Categorical: Create boxplots or violin plots for combinations
        if len(num_cols) > 0 and len(cat_cols) > 0:
            # Find categorical columns with a reasonable number of categories
            for cat_col in cat_cols:
                n_categories = df[cat_col].nunique()
                if 2 <= n_categories <= 10:  # Good candidate for comparison
                    # Take the first 2 numeric columns
                    for num_col in num_cols[:2]:
                        fig, ax = plt.subplots(figsize=(14, 8))
                        
                        # Violin plot with boxplot inside
                        sns.violinplot(
                            x=cat_col, 
                            y=num_col, 
                            data=df,
                            inner='box',
                            palette='viridis',
                            ax=ax
                        )
                        
                        # Add individual points with jitter
                        sns.stripplot(
                            x=cat_col, 
                            y=num_col, 
                            data=df,
                            size=3, 
                            alpha=0.3,
                            jitter=True,
                            color='black',
                            ax=ax
                        )
                        
                        ax.set_title(f'Distribution of {num_col} by {cat_col}', fontsize=16, fontweight='bold', pad=20)
                        ax.set_xlabel(cat_col, fontsize=14)
                        ax.set_ylabel(num_col, fontsize=14)
                        
                        # Rotate x-axis labels for better readability
                        plt.xticks(rotation=45, ha='right')
                        
                        # Add statistical annotations
                        means_by_category = df.groupby(cat_col)[num_col].mean().to_dict()
                        
                        # Draw a line connecting means
                        category_positions = range(len(means_by_category))
                        category_means = [means_by_category[cat] for cat in df[cat_col].unique()]
                        ax.plot(category_positions, category_means, 'o-', color='red', linewidth=2, label='Mean')
                        
                        ax.legend(loc='best')
                        
                        plt.tight_layout()
                        figures.append(fig)
                        
                        # Only create one plot per numeric column
                        break
        
        return figures
        
    except Exception as e:
        logging.error(f"Error creating basic plots: {e}")
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.text(0.5, 0.5, f"Error creating plots: {str(e)}", 
               horizontalalignment='center', verticalalignment='center',
               fontsize=12, color='red')
        ax.set_axis_off()
        fig.tight_layout()
        figures.append(fig)
        return figures

def create_time_series_plots(df: pd.DataFrame, date_col: str) -> List[Figure]:
    """
    Create time series visualizations for a DataFrame with a date column.
    
    Args:
        df: The pandas DataFrame to visualize
        date_col: The column containing date/time data
        
    Returns:
        List[Figure]: A list of matplotlib figures
    """
    figures = []
    
    try:
        # Check if DataFrame is empty or date column doesn't exist
        if df.empty or date_col not in df.columns:
            fig, ax = plt.subplots(figsize=(10, 6))
            ax.text(0.5, 0.5, "Cannot create time series plots - Missing data or date column", 
                   horizontalalignment='center', verticalalignment='center',
                   fontsize=14)
            ax.set_axis_off()
            fig.tight_layout()
            figures.append(fig)
            return figures
        
        # Ensure date column is in datetime format
        if not pd.api.types.is_datetime64_any_dtype(df[date_col]):
            df = df.copy()
            df[date_col] = pd.to_datetime(df[date_col], errors='coerce')
        
        # Sort by date and drop NaT values
        df = df.sort_values(date_col).dropna(subset=[date_col])
        
        # Calculate date range and determine appropriate frequency
        date_range = df[date_col].max() - df[date_col].min()
        
        # Create an overview plot showing data availability
        fig, ax = plt.subplots(figsize=(14, 6))
        
        # Count records by day/week/month depending on date range
        if date_range.days > 365*3:  # More than 3 years of data
            freq = 'M'
            freq_name = 'Monthly'
            date_format = '%Y-%m'
        elif date_range.days > 60:  # More than 2 months of data
            freq = 'W'
            freq_name = 'Weekly'
            date_format = '%Y-%m-%d'
        else:
            freq = 'D'
            freq_name = 'Daily'
            date_format = '%Y-%m-%d'
        
        # Group by frequency and count records
        record_counts = df.groupby(pd.Grouper(key=date_col, freq=freq)).size()
        
        # Plot record counts
        bars = ax.bar(record_counts.index, record_counts.values, width=15, alpha=0.7, color='steelblue')
        
        # Format x-axis with dates
        if freq == 'M':
            ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
            ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
        elif freq == 'W':
            ax.xaxis.set_major_locator(mdates.WeekdayLocator(interval=2))
            ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
        else:
            ax.xaxis.set_major_locator(mdates.DayLocator(interval=5))
            ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
        
        plt.xticks(rotation=45, ha='right')
        
        # Add trend line (rolling average)
        if len(record_counts) > 5:
            window = max(3, len(record_counts) // 10)
            rolling_avg = record_counts.rolling(window=window, center=True).mean()
            ax.plot(rolling_avg.index, rolling_avg.values, color='red', linewidth=3, label=f'{window}-period Moving Average')
            ax.legend(loc='best')
        
        ax.set_title(f'{freq_name} Record Counts Over Time', fontsize=16, fontweight='bold', pad=20)
        ax.set_xlabel('Date', fontsize=14)
        ax.set_ylabel('Number of Records', fontsize=14)
        ax.grid(axis='y', linestyle='--', alpha=0.7)
        
        # Add total count annotation
        total_records = record_counts.sum()
        date_span = (df[date_col].max() - df[date_col].min()).days
        text = (f"Total Records: {total_records:,}\n"
                f"Date Range: {df[date_col].min().strftime('%Y-%m-%d')} to {df[date_col].max().strftime('%Y-%m-%d')}\n"
                f"Time Span: {date_span} days")
        
        ax.text(0.02, 0.95, text, transform=ax.transAxes, fontsize=12,
                bbox=dict(boxstyle='round,pad=0.5', facecolor='white', alpha=0.8),
                verticalalignment='top')
        
        plt.tight_layout()
        figures.append(fig)
        
        # Time series plots for numeric columns
        num_cols = df.select_dtypes(include=['number']).columns
        
        # Limit to first 5 numeric columns
        for i, col in enumerate(num_cols[:5]):
            # Create a figure with double y-axis to show both the values and the cumulative sum
            fig, ax1 = plt.subplots(figsize=(14, 8))
            
            # Use a line plot with markers for clarity
            ax1.plot(df[date_col], df[col], marker='.', markersize=5, linewidth=1, alpha=0.6, color='steelblue')
            
            # Format axis
            if freq == 'M':
                ax1.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
                ax1.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
            elif freq == 'W':
                ax1.xaxis.set_major_locator(mdates.WeekdayLocator(interval=2))
                ax1.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
            else:
                ax1.xaxis.set_major_locator(mdates.DayLocator(interval=5))
                ax1.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
            
            plt.xticks(rotation=45, ha='right')
            
            # Add trend line (rolling average)
            if len(df) > 5:
                window = max(3, len(df) // 20)
                df_with_avg = df.copy()
                df_with_avg['rolling_avg'] = df_with_avg[col].rolling(window=window, center=True).mean()
                ax1.plot(df_with_avg[date_col], df_with_avg['rolling_avg'], color='red', linewidth=3, 
                        label=f'{window}-period Moving Average')
            
            ax1.set_xlabel('Date', fontsize=14)
            ax1.set_ylabel(col, fontsize=14, color='steelblue')
            ax1.tick_params(axis='y', labelcolor='steelblue')
            ax1.grid(True, linestyle='--', alpha=0.7)
            
            # Add second y-axis for cumulative sum
            ax2 = ax1.twinx()
            df_with_cumsum = df.copy()
            df_with_cumsum['cumsum'] = df_with_cumsum[col].cumsum()
            ax2.plot(df_with_cumsum[date_col], df_with_cumsum['cumsum'], color='green', linewidth=2, alpha=0.7, label='Cumulative Sum')
            ax2.set_ylabel(f'Cumulative {col}', fontsize=14, color='green')
            ax2.tick_params(axis='y', labelcolor='green')
            
            # Add combined legend
            lines1, labels1 = ax1.get_legend_handles_labels()
            lines2, labels2 = ax2.get_legend_handles_labels()
            ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper left')
            
            ax1.set_title(f'{col} Over Time', fontsize=16, fontweight='bold', pad=20)
            
            # Add annotations for key statistics
            if not df[col].isna().all():
                min_val = df[col].min()
                max_val = df[col].max()
                min_idx = df[col].idxmin()
                max_idx = df[col].idxmax()
                
                if min_idx is not None and max_idx is not None:
                    min_date = df.loc[min_idx, date_col]
                    max_date = df.loc[max_idx, date_col]
                    
                    ax1.annotate(f'Min: {min_val:.2f}',
                            xy=(min_date, min_val),
                            xytext=(0, -30),
                            textcoords='offset points',
                            arrowprops=dict(arrowstyle='->', lw=1.5),
                            bbox=dict(boxstyle='round,pad=0.3', fc='yellow', alpha=0.7))
                    
                    ax1.annotate(f'Max: {max_val:.2f}',
                            xy=(max_date, max_val),
                            xytext=(0, 30),
                            textcoords='offset points',
                            arrowprops=dict(arrowstyle='->', lw=1.5),
                            bbox=dict(boxstyle='round,pad=0.3', fc='yellow', alpha=0.7))
            
            plt.tight_layout()
            figures.append(fig)
        
        # Create a heatmap for time-based patterns (e.g., day of week, hour of day)
        if len(df) >= 100:  # Only if we have enough data
            fig, axes = plt.subplots(1, 2, figsize=(18, 8))
            
            # Add day of week analysis if we have enough days
            if date_range.days >= 14:  # At least 2 weeks of data
                df_with_day = df.copy()
                df_with_day['day_of_week'] = df_with_day[date_col].dt.day_name()
                day_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
                
                # Get the first numeric column for the heatmap
                if len(num_cols) > 0:
                    pivot_col = num_cols[0]
                    
                    # Create hour of day if we have time data
                    if df[date_col].dt.hour.nunique() > 1:
                        df_with_day['hour_of_day'] = df_with_day[date_col].dt.hour
                        
                        # Create pivot table of average values by day and hour
                        pivot = df_with_day.pivot_table(
                            values=pivot_col,
                            index='day_of_week',
                            columns='hour_of_day',
                            aggfunc='mean'
                        )
                        
                        # Reindex to ensure days are in correct order
                        pivot = pivot.reindex(day_order)
                        
                        # FIXED: Consistent heatmap approach
                        heatmap = sns.heatmap(
                            pivot, 
                            cmap='viridis', 
                            annot=True, 
                            fmt='.2f',
                            linewidths=0.5,
                            ax=axes[0]
                        )
                        
                        axes[0].set_title(f'Average {pivot_col} by Day and Hour', fontsize=14, fontweight='bold')
                        axes[0].set_xlabel('Hour of Day', fontsize=12)
                        axes[0].set_ylabel('Day of Week', fontsize=12)
                    else:
                        # If no hourly data, show by day of week only
                        daily_avg = df_with_day.groupby('day_of_week')[pivot_col].mean().reindex(day_order)
                        
                        bars = axes[0].bar(daily_avg.index, daily_avg.values, color='steelblue')
                        
                        # Add value labels
                        for bar in bars:
                            height = bar.get_height()
                            axes[0].text(bar.get_x() + bar.get_width()/2., height + 0.1,
                                       f'{height:.2f}', ha='center', va='bottom')
                        
                        axes[0].set_title(f'Average {pivot_col} by Day of Week', fontsize=14, fontweight='bold')
                        axes[0].set_xlabel('Day of Week', fontsize=12)
                        axes[0].set_ylabel(f'Average {pivot_col}', fontsize=12)
                        axes[0].grid(axis='y', linestyle='--', alpha=0.7)
                        plt.setp(axes[0].get_xticklabels(), rotation=45, ha='right')
                
                # Monthly pattern if enough data
                if date_range.days >= 60:  # At least 2 months
                    df_with_month = df.copy()
                    df_with_month['month'] = df_with_month[date_col].dt.month_name()
                    month_order = ['January', 'February', 'March', 'April', 'May', 'June', 
                                  'July', 'August', 'September', 'October', 'November', 'December']
                    
                    # Record counts by month
                    monthly_counts = df_with_month.groupby('month').size().reindex(month_order)
                    
                    # Plot monthly pattern
                    colors = plt.cm.viridis(np.linspace(0, 0.8, len(monthly_counts)))
                    bars = axes[1].bar(monthly_counts.index, monthly_counts.values, color=colors)
                    
                    # Add value labels
                    for bar in bars:
                        height = bar.get_height()
                        axes[1].text(bar.get_x() + bar.get_width()/2., height + 0.1,
                                   f'{height:,}', ha='center', va='bottom')
                    
                    axes[1].set_title('Record Count by Month', fontsize=14, fontweight='bold')
                    axes[1].set_xlabel('Month', fontsize=12)
                    axes[1].set_ylabel('Record Count', fontsize=12)
                    axes[1].grid(axis='y', linestyle='--', alpha=0.7)
                    plt.setp(axes[1].get_xticklabels(), rotation=45, ha='right')
            
            plt.tight_layout()
            figures.append(fig)
        
        return figures
        
    except Exception as e:
        logging.error(f"Error creating time series plots: {e}")
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.text(0.5, 0.5, f"Error creating time series plots: {str(e)}", 
               horizontalalignment='center', verticalalignment='center',
               fontsize=12, color='red')
        ax.set_axis_off()
        fig.tight_layout()
        figures.append(fig)
        return figures

def create_categorical_analysis(df: pd.DataFrame, cat_col: str, num_col: Optional[str] = None) -> List[Figure]:
    """
    Create enhanced visualizations for analyzing categorical data.
    
    Args:
        df: The pandas DataFrame to visualize
        cat_col: The categorical column to analyze
        num_col: Optional numeric column for aggregations by category
        
    Returns:
        List[Figure]: A list of matplotlib figures
    """
    figures = []
    
    try:
        # Check if DataFrame is empty or categorical column doesn't exist
        if df.empty or cat_col not in df.columns:
            fig, ax = plt.subplots(figsize=(10, 6))
            ax.text(0.5, 0.5, "Cannot create categorical plots - Missing data or column", 
                   horizontalalignment='center', verticalalignment='center',
                   fontsize=14)
            ax.set_axis_off()
            fig.tight_layout()
            figures.append(fig)
            return figures
        
        # Get category counts and limit to top 20 if there are too many
        value_counts = df[cat_col].value_counts()
        
        if len(value_counts) > 20:
            # Create two rows: one for top 10, one for "Others"
            top_n = value_counts.head(10)
            others_count = value_counts[10:].sum()
            value_counts = top_n.copy()
            value_counts['Others'] = others_count
        
        # Create a comprehensive figure with multiple visualizations
        fig, axes = plt.subplots(2, 2, figsize=(20, 16))
        axes = axes.flatten()
        
        # 1. Bar chart of counts
        colors = plt.cm.viridis(np.linspace(0, 0.8, len(value_counts)))
        bars = axes[0].bar(value_counts.index, value_counts.values, color=colors)
        
        # Add value labels on top of bars
        for bar in bars:
            height = bar.get_height()
            axes[0].text(bar.get_x() + bar.get_width()/2., height + 0.1,
                       f'{height:,}', ha='center', va='bottom', fontweight='bold')
        
        axes[0].set_title(f'Counts by {cat_col}', fontsize=16, fontweight='bold', pad=20)
        axes[0].set_ylabel('Count', fontsize=14)
        axes[0].set_xlabel(cat_col, fontsize=14)
        axes[0].grid(axis='y', linestyle='--', alpha=0.7)
        
        # Rotate x-axis labels for better readability
        plt.setp(axes[0].get_xticklabels(), rotation=45, ha='right')
        
        # 2. Pie chart of percentages - FIXED: Use ax.pie() not plt.pie()
        wedges, texts, autotexts = axes[1].pie(
            value_counts,
            labels=value_counts.index,
            autopct='%1.1f%%',
            startangle=90,
            colors=colors,
            wedgeprops={'edgecolor': 'white', 'linewidth': 1},
            textprops={'fontsize': 12}
        )
        
        # Styling for pie chart
        for autotext in autotexts:
            autotext.set_fontsize(12)
            autotext.set_fontweight('bold')
        
        axes[1].set_title(f'Percentage Distribution of {cat_col}', fontsize=16, fontweight='bold', pad=20)
        axes[1].axis('equal')  # Equal aspect ratio ensures that pie is drawn as a circle
        
        # 3. Numeric analysis by category (if numeric column provided)
        if num_col and num_col in df.columns and pd.api.types.is_numeric_dtype(df[num_col]):
            # Aggregate statistics by category
            agg_stats = df.groupby(cat_col)[num_col].agg(['count', 'mean', 'median', 'sum', 'std'])
            
            # Only if we have enough categories, sort by sum
            if len(agg_stats) > 3:
                agg_stats = agg_stats.sort_values('sum', ascending=False)
                
                # Limit to top 15 categories for readability
                if len(agg_stats) > 15:
                    agg_stats = agg_stats.head(15)
            
            # Plot the mean values
            bars = axes[2].bar(agg_stats.index, agg_stats['mean'], color=colors[:len(agg_stats)])
            
            # Add value labels
            for bar in bars:
                height = bar.get_height()
                axes[2].text(bar.get_x() + bar.get_width()/2., height + 0.1,
                           f'{height:.2f}', ha='center', va='bottom', fontweight='bold')
            
            axes[2].set_title(f'Average {num_col} by {cat_col}', fontsize=16, fontweight='bold', pad=20)
            axes[2].set_ylabel(f'Average {num_col}', fontsize=14)
            axes[2].set_xlabel(cat_col, fontsize=14)
            axes[2].grid(axis='y', linestyle='--', alpha=0.7)
            
            # Rotate x-axis labels for better readability
            plt.setp(axes[2].get_xticklabels(), rotation=45, ha='right')
            
            # 4. Box plot or violin plot to show distribution by category
            if len(df[cat_col].unique()) <= 10:  # Only if we have a reasonable number of categories
                # Violin plot with box inside
                sns.violinplot(
                    x=cat_col, 
                    y=num_col, 
                    data=df,
                    palette=colors[:len(df[cat_col].unique())],
                    inner='box',
                    ax=axes[3]
                )
                
                # Add swarm plots for data points (limit points for performance)
                if len(df) <= 1000:
                    sns.swarmplot(
                        x=cat_col, 
                        y=num_col, 
                        data=df,
                        color='black',
                        alpha=0.5,
                        size=3,
                        ax=axes[3]
                    )
                else:
                    # For larger datasets, sample points
                    sample_size = min(1000, len(df) // 3)
                    sns.stripplot(
                        x=cat_col, 
                        y=num_col, 
                        data=df.sample(sample_size),
                        jitter=True,
                        alpha=0.4,
                        color='black',
                        size=3,
                        ax=axes[3]
                    )
                
                axes[3].set_title(f'Distribution of {num_col} by {cat_col}', fontsize=16, fontweight='bold', pad=20)
                axes[3].set_ylabel(num_col, fontsize=14)
                axes[3].set_xlabel(cat_col, fontsize=14)
                
                # Rotate x-axis labels for better readability
                plt.setp(axes[3].get_xticklabels(), rotation=45, ha='right')
            else:
                # Too many categories for a box plot - show a regression plot instead
                if len(value_counts) <= 10:  # Only show if we have a manageable number
                    # For too many categories, use a scatter plot with category counts
                    axes[3].scatter(
                        agg_stats['count'], 
                        agg_stats['mean'],
                        s=agg_stats['count'] / agg_stats['count'].max() * 500,  # Size by count
                        c=range(len(agg_stats)),  # Color by index
                        cmap='viridis',
                        alpha=0.7
                    )
                    
                    # Add category labels to the points
                    for i, (idx, row) in enumerate(agg_stats.iterrows()):
                        axes[3].annotate(
                            idx,
                            (row['count'], row['mean']),
                            xytext=(5, 0),
                            textcoords='offset points',
                            fontsize=10
                        )
                    
                    # Add trendline
                    z = np.polyfit(agg_stats['count'], agg_stats['mean'], 1)
                    p = np.poly1d(z)
                    axes[3].plot(
                        agg_stats['count'], 
                        p(agg_stats['count']), 
                        "r--", 
                        linewidth=2,
                        label=f"Trend: y={z[0]:.2e}x+{z[1]:.2f}"
                    )
                    axes[3].legend()
                    
                    axes[3].set_title(f'Relationship Between Count and Average {num_col}', 
                                     fontsize=16, fontweight='bold', pad=20)
                    axes[3].set_xlabel('Count', fontsize=14)
                    axes[3].set_ylabel(f'Average {num_col}', fontsize=14)
                    axes[3].grid(True, linestyle='--', alpha=0.7)
                else:
                    # Too many categories - show a summary statistics table instead
                    axes[3].axis('off')
                    axes[3].set_title('Summary Statistics by Category', fontsize=16, fontweight='bold', pad=20)
                    
                    # Create a table with the top 10 categories by count
                    top_stats = agg_stats.head(10)
                    
                    # Format the table data
                    table_data = [
                        [f"{idx[:20]}..." if len(str(idx)) > 20 else idx for idx in top_stats.index],
                        [f"{val:,.0f}" for val in top_stats['count']],
                        [f"{val:.2f}" for val in top_stats['mean']],
                        [f"{val:.2f}" for val in top_stats['median']],
                        [f"{val:,.2f}" for val in top_stats['sum']],
                        [f"{val:.2f}" for val in top_stats['std']]
                    ]
                    
                    # Transpose for better presentation
                    table_data = list(map(list, zip(*table_data)))
                    
                    # Create the table
                    tbl = axes[3].table(
                        cellText=table_data,
                        colLabels=['Category', 'Count', 'Mean', 'Median', 'Sum', 'Std Dev'],
                        loc='center',
                        cellLoc='center'
                    )
                    
                    # Style the table
                    tbl.auto_set_font_size(False)
                    tbl.set_fontsize(12)
                    tbl.scale(1.2, 1.5)
                    
                    # Style header row
                    for (row, col), cell in tbl.get_celld().items():
                        if row == 0:
                            cell.set_text_props(fontproperties=dict(weight='bold'))
                            cell.set_facecolor('#4b78a8')
                            cell.set_text_props(color='white')
        else:
            # No numeric column - use the remaining plots for other insights
            # use other visualization approaches that don't require color bars
            
            # 3. Word cloud or frequency distribution for longer text categories
            axes[2].axis('off')
            
            if df[cat_col].apply(lambda x: len(str(x))).mean() > 10:
                # For longer text values, show a word frequency analysis
                axes[2].set_title(f'Most Common Words in {cat_col}', fontsize=16, fontweight='bold', pad=20)
                axes[2].text(0.5, 0.5, "Text Analysis Feature\n(Would show word frequency here)", 
                           ha='center', va='center', fontsize=14,
                           bbox=dict(boxstyle='round,pad=1', facecolor='lightblue', alpha=0.4))
            else:
                # For normal categories, show character length distribution
                if len(df) > 0:
                    char_lengths = df[cat_col].astype(str).apply(len)
                    
                    # Plot histogram of string lengths without KDE to avoid colorbar issues
                    sns.histplot(char_lengths, kde=False, ax=axes[2], color='steelblue')
                    
                    axes[2].set_title(f'Character Length Distribution in {cat_col}', 
                                     fontsize=16, fontweight='bold', pad=20)
                    axes[2].set_xlabel('Character Length', fontsize=14)
                    axes[2].set_ylabel('Frequency', fontsize=14)
                    
                    # Add annotations for statistics
                    stats_text = (
                        f"Min Length: {char_lengths.min()}\n"
                        f"Max Length: {char_lengths.max()}\n"
                        f"Mean Length: {char_lengths.mean():.2f}\n"
                        f"Median Length: {char_lengths.median()}"
                    )
                    
                    axes[2].text(0.95, 0.95, stats_text, transform=axes[2].transAxes, fontsize=12,
                               verticalalignment='top', horizontalalignment='right',
                               bbox=dict(boxstyle='round,pad=0.5', facecolor='white', alpha=0.8))
            
            # 4. Time trend if date column exists
            axes[3].set_title('Categorical Distribution Over Time', fontsize=16, fontweight='bold', pad=20)
            
            # Look for date columns that don't use colorbar for visualization
            date_cols = []
            for col in df.columns:
                if col != cat_col:
                    try:
                        # Check if column is datetime or convertible to datetime
                        if pd.api.types.is_datetime64_any_dtype(df[col]):
                            date_cols.append(col)
                        elif df[col].dtype == object:
                            sample = df[col].dropna().iloc[0] if not df[col].dropna().empty else None
                            if sample and isinstance(sample, str) and (
                                '-' in sample or '/' in sample or '.' in sample):
                                try:
                                    pd.to_datetime(df[col].iloc[0])
                                    date_cols.append(col)
                                except:
                                    pass
                    except:
                        pass
            
            if date_cols:
                # Use the first date column found
                date_col = date_cols[0]
                
                # Convert to datetime if not already
                df_copy = df.copy()
                if not pd.api.types.is_datetime64_any_dtype(df_copy[date_col]):
                    try:
                        df_copy[date_col] = pd.to_datetime(df_copy[date_col])
                    except:
                        date_col = None
                
                if date_col:
                    # Group by month and category safely
                    try:
                        df_copy['year_month'] = df_copy[date_col].dt.to_period('M')
                        
                        # Get the top categories
                        top_cats = value_counts.head(5).index
                        
                        # Filter to only include top categories and valid dates
                        plot_df = df_copy[df_copy[cat_col].isin(top_cats)].dropna(subset=[date_col])
                        
                        if not plot_df.empty:
                            # Count by month and category
                            time_counts = plot_df.groupby(['year_month', cat_col]).size().unstack().fillna(0)
                            
                            # Plot time trends using a line chart approach that doesn't have colorbar issues
                            time_counts.plot(marker='o', ax=axes[3], colormap='viridis')
                            
                            axes[3].set_title(f'Top Categories Over Time', fontsize=16, fontweight='bold', pad=20)
                            axes[3].set_xlabel('Time Period', fontsize=14)
                            axes[3].set_ylabel('Count', fontsize=14)
                            axes[3].grid(True, linestyle='--', alpha=0.7)
                            axes[3].legend(title=cat_col)
                        else:
                            axes[3].text(0.5, 0.5, "Insufficient data to plot time trends", 
                                       ha='center', va='center', fontsize=14)
                            axes[3].set_axis_off()
                    except Exception as e:
                        axes[3].text(0.5, 0.5, f"Error creating time trend: {str(e)}", 
                                   ha='center', va='center', fontsize=12)
                        axes[3].set_axis_off()
                else:
                    axes[3].text(0.5, 0.5, "No valid date column found for time analysis", 
                               ha='center', va='center', fontsize=14)
                    axes[3].set_axis_off()
            else:
                axes[3].text(0.5, 0.5, "No date column available for time analysis", 
                           ha='center', va='center', fontsize=14)
                axes[3].set_axis_off()
            
            # Clean up temporary columns
            if 'year_month' in df.columns:
                df.drop(columns=['year_month'], inplace=True)
        
        plt.tight_layout()
        figures.append(fig)
        
        return figures
        
    except Exception as e:
        logging.error(f"Error creating categorical analysis plots: {e}")
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.text(0.5, 0.5, f"Error creating categorical plots: {str(e)}", 
               horizontalalignment='center', verticalalignment='center',
               fontsize=12, color='red')
        ax.set_axis_off()
        fig.tight_layout()
        figures.append(fig)
        return figures

def figures_to_html(figures: List[Figure]) -> str:
    """
    Convert a list of matplotlib figures to HTML for display.
    
    Args:
        figures: List of matplotlib figures
        
    Returns:
        str: HTML string with embedded images
    """
    html = "<div style='text-align: center;'>"
    
    for i, fig in enumerate(figures):
        # Save figure to a base64 encoded string
        buf = io.BytesIO()
        fig.savefig(buf, format='png', dpi=100, bbox_inches='tight')
        buf.seek(0)
        img_str = base64.b64encode(buf.read()).decode('utf-8')
        
        # Add the image to the HTML with a caption
        title = ""
        if fig._suptitle:  # Try to get figure title
            title = fig._suptitle.get_text()
        
        # Create responsive image container
        html += f"""
        <div style="margin: 20px 0; max-width: 100%;">
            <img src="data:image/png;base64,{img_str}" alt="Figure {i+1}" style="max-width: 100%; height: auto; border: 1px solid #ddd; border-radius: 8px; box-shadow: 0 4px 8px rgba(0,0,0,0.1);">
            <p style="margin-top: 10px; font-style: italic;">{title if title else f'Figure {i+1}'}</p>
        </div>
        """
    
    html += "</div>"
    return html

def save_figures(figures: List[Figure], save_dir: Union[str, Path], prefix: str = "figure") -> List[str]:
    """
    Save a list of figures to files.
    
    Args:
        figures: List of matplotlib figures
        save_dir: Directory to save figures in
        prefix: Prefix for filenames
        
    Returns:
        List[str]: List of saved file paths
    """
    save_dir = Path(save_dir)
    save_dir.mkdir(exist_ok=True, parents=True)
    
    saved_paths = []
    
    for i, fig in enumerate(figures):
        # Get figure title if available
        title = ""
        if fig._suptitle:
            title = fig._suptitle.get_text()
            # Clean title for use in filename
            title = "".join(c if c.isalnum() or c in " -_" else "_" for c in title).strip()
            title = title.replace(" ", "_")
        
        # Use title in filename if available
        if title:
            filepath = save_dir / f"{prefix}_{i+1:02d}_{title[:50]}.png"
        else:
            filepath = save_dir / f"{prefix}_{i+1:02d}.png"
        
        # Save with high quality
        fig.savefig(filepath, dpi=300, bbox_inches='tight')
        saved_paths.append(str(filepath))
    
    return saved_paths

def get_figure_insights(figures: List[Figure]) -> Dict[str, str]:
    """
    Generate insights about the figures for reporting.
    
    Args:
        figures: List of matplotlib figures
        
    Returns:
        Dict[str, str]: Dictionary of figure titles and insights
    """
    insights = {}
    
    for i, fig in enumerate(figures):
        # Get figure title if available
        title = ""
        if fig._suptitle:
            title = fig._suptitle.get_text()
        else:
            title = f"Figure {i+1}"
        
        # Extract insights based on figure type
        # This is a simple implementation - a real version would use more sophisticated analysis
        insight = f"Analysis of {title}"
        
        # Add the insight to the dictionary
        insights[title] = insight
    
    return insights