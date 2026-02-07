"""
Scientific Visualization Style Module

This module provides a unified interface for applying publication-quality styles
using the scientific-viz-ext plugin.

Usage:
    from viz_style import apply_publication_style, review_and_save_figure

    # Apply style at the start of your script
    apply_publication_style()

    # Create your figure
    fig, ax = plt.subplots()
    ...

    # Review and save with quality check
    review_and_save_figure(fig, 'output/my_figure', doc_type='journal')
"""

import sys
from pathlib import Path
from contextlib import contextmanager
from string import ascii_uppercase
from typing import List, Optional, Tuple, Union

# Load .env file
try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parents[2] / '.env')
except ImportError:
    pass

# Add scientific-viz-ext to path
SCIENTIFIC_VIZ_PATH = Path.home() / '.claude/plugins/cache/scientific-viz-ext/scientific-viz-ext/unknown/skills/scientific-viz-ext/scripts'
if SCIENTIFIC_VIZ_PATH.exists():
    sys.path.insert(0, str(SCIENTIFIC_VIZ_PATH))

import matplotlib.pyplot as plt
import matplotlib as mpl

# Okabe-Ito colorblind-friendly palette
OKABE_ITO_COLORS = [
    '#E69F00',  # Orange
    '#56B4E9',  # Sky Blue
    '#009E73',  # Bluish Green
    '#F0E442',  # Yellow
    '#0072B2',  # Blue
    '#D55E00',  # Vermillion
    '#CC79A7',  # Reddish Purple
    '#000000'   # Black
]

# Quality thresholds
QUALITY_THRESHOLD = 9.0  # Target score for this project
DOC_TYPE = 'journal'
MAX_ITERATIONS = 5


def apply_publication_style(style: str = 'nature') -> None:
    """
    Apply publication-quality matplotlib style.

    Parameters
    ----------
    style : str, default 'nature'
        Style preset: 'nature', 'science', 'cell', 'default', 'presentation'
    """
    base_style = {
        # Figure
        'figure.dpi': 100,
        'figure.facecolor': 'white',
        'figure.constrained_layout.use': True,

        # Font
        'font.size': 8,
        'font.family': 'sans-serif',
        'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],

        # Axes
        'axes.linewidth': 0.5,
        'axes.labelsize': 9,
        'axes.titlesize': 9,
        'axes.labelweight': 'normal',
        'axes.spines.top': False,
        'axes.spines.right': False,
        'axes.spines.left': True,
        'axes.spines.bottom': True,
        'axes.edgecolor': 'black',
        'axes.labelcolor': 'black',
        'axes.axisbelow': True,
        'axes.prop_cycle': mpl.cycler(color=OKABE_ITO_COLORS),

        # Grid
        'axes.grid': False,

        # Ticks
        'xtick.major.size': 3,
        'xtick.minor.size': 2,
        'xtick.major.width': 0.5,
        'xtick.minor.width': 0.5,
        'xtick.labelsize': 7,
        'xtick.direction': 'out',
        'ytick.major.size': 3,
        'ytick.minor.size': 2,
        'ytick.major.width': 0.5,
        'ytick.minor.width': 0.5,
        'ytick.labelsize': 7,
        'ytick.direction': 'out',

        # Lines
        'lines.linewidth': 1.5,
        'lines.markersize': 4,
        'lines.markeredgewidth': 0.5,

        # Legend
        'legend.fontsize': 7,
        'legend.frameon': False,
        'legend.loc': 'best',

        # Savefig
        'savefig.dpi': 300,
        'savefig.format': 'pdf',
        'savefig.bbox': 'tight',
        'savefig.pad_inches': 0.05,
        'savefig.transparent': False,
        'savefig.facecolor': 'white',

        # Image
        'image.cmap': 'viridis',
        'image.aspect': 'auto',
    }

    # Style-specific modifications
    if style == 'nature':
        base_style.update({
            'font.size': 7,
            'axes.labelsize': 8,
            'axes.titlesize': 8,
            'xtick.labelsize': 6,
            'ytick.labelsize': 6,
            'legend.fontsize': 6,
            'savefig.dpi': 600,
        })
    elif style == 'science':
        base_style.update({
            'font.size': 7,
            'axes.labelsize': 8,
            'xtick.labelsize': 6,
            'ytick.labelsize': 6,
            'legend.fontsize': 6,
            'savefig.dpi': 600,
        })

    plt.rcParams.update(base_style)
    print(f"Applied '{style}' publication style with Okabe-Ito palette")


def get_color_palette(n_colors: int = 8) -> List[str]:
    """Get colorblind-friendly colors."""
    return OKABE_ITO_COLORS[:n_colors]


def add_panel_label(ax, label: str, x: float = -0.12, y: float = 1.02,
                    fontsize: int = 10, fontweight: str = 'bold',
                    ha: str = 'right', va: str = 'bottom', **kwargs) -> None:
    """
    Add a single panel label (A, B, C, etc.) to an axis.

    符合 Nature/Science 期刊规范:
    - 加粗大写字母 (A, B, C, ...)
    - 不带括号
    - 位于子图左上角外侧

    Parameters
    ----------
    ax : Axes
        The matplotlib axes object
    label : str
        The label text (e.g., 'A', 'B')
    x, y : float
        Label position in axes coordinates (transform=ax.transAxes)
    fontsize : int
        Font size (default 10)
    fontweight : str
        Font weight (default 'bold')
    """
    ax.text(x, y, label, transform=ax.transAxes, fontweight=fontweight,
            fontsize=fontsize, va=va, ha=ha, **kwargs)


def add_panel_labels(
    axes,
    labels: Optional[List[str]] = None,
    x: float = -0.12,
    y: float = 1.02,
    fontsize: int = 10,
    fontweight: str = 'bold',
    ha: str = 'right',
    va: str = 'bottom',
    **kwargs
) -> None:
    """
    为多面板图批量添加加粗大写标签。

    符合 Nature/Science 期刊规范:
    - 加粗大写字母 (A, B, C, ...)
    - 不带括号
    - 位于子图左上角外侧

    Parameters
    ----------
    axes : Axes or array-like of Axes
        单个或多个子图对象
    labels : list of str, optional
        自定义标签。默认为 ['A', 'B', 'C', ...]
    x, y : float
        标签位置 (相对于子图坐标系, transform=ax.transAxes)
    fontsize : int
        字号 (推荐 9-10)
    fontweight : str
        字重 ('bold' 为期刊标准)

    Examples
    --------
    >>> fig, axes = plt.subplots(2, 2)
    >>> add_panel_labels(axes)  # 自动添加 A, B, C, D

    >>> add_panel_labels(axes, labels=['i', 'ii', 'iii', 'iv'])  # 自定义
    """
    import numpy as np

    # 统一处理为一维数组
    if hasattr(axes, 'flatten'):
        axes_flat = axes.flatten()
    elif hasattr(axes, '__iter__'):
        axes_flat = list(axes)
    else:
        axes_flat = [axes]

    # 生成默认标签
    if labels is None:
        labels = list(ascii_uppercase[:len(axes_flat)])

    # 添加标签
    for ax, label in zip(axes_flat, labels):
        add_panel_label(ax, label, x=x, y=y, fontsize=fontsize,
                        fontweight=fontweight, ha=ha, va=va, **kwargs)


@contextmanager
def disable_tight_layout():
    """
    临时禁用 tight_layout (用于第三方绑图函数)。

    Usage
    -----
    >>> with disable_tight_layout():
    ...     some_third_party_plot_function()
    """
    original = plt.rcParams.get('figure.constrained_layout.use', True)
    plt.rcParams['figure.constrained_layout.use'] = False
    try:
        yield
    finally:
        plt.rcParams['figure.constrained_layout.use'] = original


def auto_adjust_layout(fig, method: str = 'constrained') -> None:
    """
    自动调整布局避免重叠。

    Parameters
    ----------
    fig : Figure
        Matplotlib figure object
    method : str
        Layout method: 'constrained', 'tight', or 'none'
    """
    if method == 'constrained':
        fig.set_constrained_layout(True)
    elif method == 'tight':
        fig.tight_layout()
    # 'none' does nothing


def smart_label_placement(ax, x, y, labels, **kwargs):
    """
    使用 adjustText 智能避让标签。

    Parameters
    ----------
    ax : Axes
        Matplotlib axes object
    x, y : array-like
        Label positions
    labels : list of str
        Label texts
    **kwargs
        Additional arguments for adjust_text

    Returns
    -------
    list of Text
        Text objects created
    """
    try:
        from adjustText import adjust_text
    except ImportError:
        # Fallback: simple text without adjustment
        texts = []
        for xi, yi, label in zip(x, y, labels):
            texts.append(ax.text(xi, yi, label, **kwargs))
        return texts

    texts = []
    for xi, yi, label in zip(x, y, labels):
        texts.append(ax.text(xi, yi, label, **kwargs))

    adjust_text(texts, ax=ax)
    return texts


def save_figure_simple(fig, filename: Union[str, Path],
                       formats: List[str] = ['pdf', 'png'],
                       dpi: int = 300) -> List[Path]:
    """
    Save figure without AI review.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        The figure to save
    filename : str or Path
        Base filename (without extension)
    formats : list of str
        Output formats
    dpi : int
        Resolution for raster formats

    Returns
    -------
    List[Path]
        List of saved file paths
    """
    filename = Path(filename)
    filename.parent.mkdir(parents=True, exist_ok=True)

    saved_files = []
    for fmt in formats:
        output_path = filename.with_suffix(f'.{fmt}')
        fig.savefig(output_path, format=fmt, dpi=dpi, bbox_inches='tight',
                   facecolor='white', edgecolor='none')
        saved_files.append(output_path)
        print(f"Saved: {output_path}")

    return saved_files


def review_and_save_figure(
    fig,
    filename: Union[str, Path],
    formats: List[str] = ['pdf', 'png'],
    dpi: int = 300,
    doc_type: str = 'journal',
    description: Optional[str] = None,
    threshold: float = 9.0,
    on_fail: str = 'warn',
    max_iterations: int = 5,
    verbose: bool = True
) -> Tuple[List[Path], Optional['ReviewResult']]:
    """
    Review figure with AI and save if quality passes.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        The figure to review and save
    filename : str or Path
        Base filename (without extension)
    formats : list of str
        Output formats
    dpi : int
        Resolution for raster formats
    doc_type : str
        Document type for quality threshold
    description : str, optional
        Description of the figure content
    threshold : float
        Minimum acceptable score (default 9.0)
    on_fail : str
        Action when review fails: 'raise', 'warn', 'ignore'
    max_iterations : int
        Maximum retry attempts
    verbose : bool
        Print progress information

    Returns
    -------
    Tuple[List[Path], ReviewResult or None]
        Tuple of (saved file paths, review result)
    """
    filename = Path(filename)
    filename.parent.mkdir(parents=True, exist_ok=True)

    try:
        from figure_review import FigureReviewer

        reviewer = FigureReviewer(verbose=verbose)
        result = reviewer.review(fig, doc_type=doc_type, description=description)

        if verbose:
            print(f"\n{'='*60}")
            print(f"Figure Quality Review")
            print(f"{'='*60}")
            print(f"Score: {result.score}/10 (threshold: {threshold})")
            print(f"Verdict: {'PASS' if result.score >= threshold else 'NEEDS IMPROVEMENT'}")

            if result.dimensions:
                print("\nDimensions:")
                for name, dim in result.dimensions.items():
                    status = '✓' if dim.score >= 1.5 else '⚠' if dim.score >= 1.0 else '✗'
                    print(f"  {status} {dim.name}: {dim.score}/{dim.max_score} - {dim.feedback}")

            if result.issues:
                print("\nIssues:")
                for issue in result.issues:
                    panel = f"[Panel {issue.panel}] " if issue.panel else ""
                    print(f"  - {panel}{issue.issue}")
                    if issue.suggestion:
                        print(f"    -> {issue.suggestion}")

            print(f"{'='*60}\n")

        # Save review JSON
        review_path = filename.with_suffix('.review.json')
        result.save_json(review_path)
        if verbose:
            print(f"Saved review: {review_path}")

        # Handle failure
        if result.score < threshold:
            if on_fail == 'raise':
                raise ValueError(f"Figure quality {result.score} < {threshold}")
            elif on_fail == 'warn':
                print(f"WARNING: Figure quality {result.score} < {threshold}")

        # Save figure
        saved_files = save_figure_simple(fig, filename, formats, dpi)

        return saved_files, result

    except ImportError as e:
        print(f"Warning: AI review not available ({e}). Saving without review.")
        saved_files = save_figure_simple(fig, filename, formats, dpi)
        return saved_files, None
    except Exception as e:
        print(f"Warning: Review failed ({e}). Saving without review.")
        saved_files = save_figure_simple(fig, filename, formats, dpi)
        return saved_files, None


if __name__ == '__main__':
    # Demo
    apply_publication_style('nature')

    import numpy as np

    fig, ax = plt.subplots(figsize=(3.5, 2.5))
    x = np.linspace(0, 10, 100)
    ax.plot(x, np.sin(x), label='Sin(x)')
    ax.plot(x, np.cos(x), label='Cos(x)')
    ax.set_xlabel('Time (hours)')
    ax.set_ylabel('Response (AU)')
    ax.legend()

    print("Demo figure created with publication style")
    plt.close(fig)
