"""Four plotting helpers for already computed arrays and wide DataFrames.

No fitting, statistical aggregation or implicit ``show`` happens here. For a
DataFrame choose x/y columns; with arrays use ``plot_line(x, y)`` or analogous
bar calls. Multiple y columns represent separate series. Every function returns
the supplied/new Axes and optionally saves its whole figure to ``save``.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

__all__ = ["plot_bar", "plot_grouped_bar", "plot_heatmap", "plot_line"]


def _xy(data, x, y):
    if isinstance(data, pd.DataFrame):
        columns = (
            [column for column in data.columns if column != x]
            if y is None
            else [y]
            if np.isscalar(y)
            else list(y)
        )
        horizontal = data.index.to_numpy() if x is None else data[x].to_numpy()
        values = data[columns].to_numpy()
        names = list(map(str, columns))
    else:
        if y is not None:
            raise ValueError(
                "With arrays use (x_values, y_values); y is a DataFrame column selector"
            )
        values = np.asarray(data if x is None else x)
        if values.ndim == 0:
            raise ValueError("Plot data must contain at least one array dimension")
        horizontal = np.arange(len(values)) if x is None else np.asarray(data)
        names = None
    if values.ndim == 1:
        values = values[:, None]
    if (
        values.ndim != 2
        or not values.size
        or np.ndim(horizontal) != 1
        or len(horizontal) != len(values)
    ):
        raise ValueError("Expected aligned, nonempty x and one- or two-dimensional y")
    return horizontal, values, names


def _finish(ax, *, title, xlabel, ylabel, legend, save):
    if title is not None:
        ax.set_title(title)
    if xlabel is not None:
        ax.set_xlabel(xlabel)
    if ylabel is not None:
        ax.set_ylabel(ylabel)
    if legend and ax.get_legend_handles_labels()[1]:
        ax.legend()
    if save is not None:
        ax.figure.savefig(save, bbox_inches="tight")
    return ax


def plot_line(
    data,
    x=None,
    y=None,
    *,
    ax=None,
    labels=None,
    title=None,
    xlabel=None,
    ylabel=None,
    legend=True,
    save=None,
    **kwargs,
):
    """Plot one/multiple ready series; a DataFrame uses selected wide columns."""
    horizontal, values, names = _xy(data, x, y)
    names = names if labels is None else list(labels)
    if names is not None and len(names) != values.shape[1]:
        raise ValueError("labels must match the number of series")
    ax = plt.subplots()[1] if ax is None else ax
    for j in range(values.shape[1]):
        options = dict(kwargs)
        if names is not None:
            options.setdefault("label", names[j])
        ax.plot(horizontal, values[:, j], **options)
    return _finish(
        ax, title=title, xlabel=xlabel, ylabel=ylabel, legend=legend, save=save
    )


def plot_bar(
    data,
    x=None,
    y=None,
    *,
    ax=None,
    horizontal=False,
    title=None,
    xlabel=None,
    ylabel=None,
    legend=True,
    save=None,
    **kwargs,
):
    """Plot one ready score per label; set horizontal=True for a horizontal bar."""
    positions, values, _ = _xy(data, x, y)
    if values.shape[1] != 1:
        raise ValueError(
            "plot_bar needs one value per category; use plot_grouped_bar for multiple series"
        )
    ax = plt.subplots()[1] if ax is None else ax
    draw = ax.barh if horizontal else ax.bar
    draw(positions, values[:, 0], **kwargs)
    return _finish(
        ax, title=title, xlabel=xlabel, ylabel=ylabel, legend=legend, save=save
    )


def plot_grouped_bar(
    data,
    x=None,
    y=None,
    *,
    ax=None,
    labels=None,
    width=0.8,
    title=None,
    xlabel=None,
    ylabel=None,
    legend=True,
    save=None,
    **kwargs,
):
    """Plot a category-by-series matrix; no grouping/averaging of rows is done."""
    categories, values, names = _xy(data, x, y)
    names = names if labels is None else list(labels)
    if names is not None and len(names) != values.shape[1]:
        raise ValueError("labels must match the number of series")
    if not np.isfinite(width) or not 0 < width <= 1:
        raise ValueError("width must be in (0, 1]")
    ax = plt.subplots()[1] if ax is None else ax
    positions = np.arange(len(categories))
    bar_width = width / values.shape[1]
    for j in range(values.shape[1]):
        options = dict(kwargs)
        if names is not None:
            options.setdefault("label", names[j])
        offset = (j - (values.shape[1] - 1) / 2) * bar_width
        ax.bar(positions + offset, values[:, j], width=bar_width, **options)
    ax.set_xticks(positions, categories)
    return _finish(
        ax, title=title, xlabel=xlabel, ylabel=ylabel, legend=legend, save=save
    )


def plot_heatmap(
    data,
    *,
    ax=None,
    xlabels=None,
    ylabels=None,
    colorbar=True,
    title=None,
    xlabel=None,
    ylabel=None,
    save=None,
    **kwargs,
):
    """Plot a ready matrix, using DataFrame columns/index as labels by default."""
    if isinstance(data, pd.DataFrame):
        xlabels = data.columns if xlabels is None else xlabels
        ylabels = data.index if ylabels is None else ylabels
    matrix = np.asarray(data, dtype=float)
    if matrix.ndim != 2 or not matrix.size:
        raise ValueError("Heatmap data must be a nonempty two-dimensional matrix")
    ax = plt.subplots()[1] if ax is None else ax
    options = {"aspect": "auto", **kwargs}
    image = ax.imshow(matrix, **options)
    for labels, length, setter in (
        (xlabels, matrix.shape[1], ax.set_xticks),
        (ylabels, matrix.shape[0], ax.set_yticks),
    ):
        if labels is not None:
            if len(labels) != length:
                raise ValueError("Tick labels must match matrix dimensions")
            setter(np.arange(length), labels)
    if colorbar:
        ax.figure.colorbar(image, ax=ax)
    return _finish(
        ax, title=title, xlabel=xlabel, ylabel=ylabel, legend=False, save=save
    )
