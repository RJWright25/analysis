# PYTHON DATA ANALYSIS TOOLS
# Ruby Wright (2018, updated 2026)

import numpy as np

# =============================================================================
#  BINNING TOOLS
# =============================================================================
#
#  gen_bins           -- build a set of bin edges/midpoints/widths
#  _digitize_bins     -- (internal) vectorised bin-index lookup
#  bin_2d             -- summary stats of y vs. x, binned in 1D on x
#  bin_3d             -- summary stats of z vs. (x, y), binned in 2D
#  find_excess_2d     -- normalise y against a binned x-y control relation
#  find_excess_3d     -- normalise z against a binned x-y-z control relation
#
# =============================================================================


# --- Bin generation ----------------------------------------------------------

def gen_bins(lo, hi, n=10, log=False):
    """
    gen_bins : function
    ----------
    Generate bins for statistics with specified interval.

    Parameters
    ----------
    lo : float
        lower bound of parameter range
    hi : float
        upper bound of parameter range
    n : int
        number of bin midpoints
    log : bool
        assume lo and hi are log10 base values, convert to regular space

    Returns
    -------
    bin_output : dict

    Dictionary of bin details:
    'mid': midpoints of bins (length n)
    'edges': edges of bins (length n+1)
    'width': width of each bin (length n)

    """

    bin_output = dict()
    edges = np.linspace(lo, hi, n + 1)

    if log:
        edges = 10 ** edges

    bin_output['edges'] = edges
    bin_output['mid'] = 0.5 * (edges[:-1] + edges[1:])

    # Computed after the log conversion so widths are always in linear
    # space, matching 'edges'/'mid' above -- important since log bins are
    # not equal width, and callers use 'width' for density normalisation.
    bin_output['width'] = np.diff(edges)

    return bin_output


def _digitize_bins(values, edges):
    """
    Assign each value in `values` to a bin index in [0, len(edges)-2], using
    half-open bins [edges[i], edges[i+1]) except the last bin, which is
    closed on both ends (matching np.histogram's convention). Values
    outside [edges[0], edges[-1]] get index -1 (invalid). Used by bin_2d,
    bin_3d, find_excess_2d, and find_excess_3d.
    """
    values = np.asarray(values)
    nbin = len(edges) - 1

    # One vectorised lookup rather than looping over bins/points -- for
    # every value, searchsorted finds where it would slot into the edge
    # array, which is exactly its bin index (minus one for the offset).
    idx = np.searchsorted(edges, values, side='right') - 1
    idx[values == edges[-1]] = nbin - 1       # right-most edge belongs to the last bin
    idx[(values < edges[0]) | (values > edges[-1])] = -1  # outside range -> invalid
    return idx


# --- 1D and 2D binned statistics ---------------------------------------------

def bin_2d(x, y, bins, bs=0, bin_min=10):
    """
    Bin y as a function of x and return summary statistics in each x-bin.

    Parameters
    ----------
    x : array-like
        Values used for binning.
    y : array-like
        Values to summarise within each x-bin.
    bins : array-like
        Bin edges for x.
    bs : int, optional
        Number of bootstrap resamples. If bs=0, no bootstrap is performed.
    bin_min : int, optional
        Minimum number of objects in a bin required to compute statistics.

    Returns
    -------
    bin_output : dict
        Dictionary of binned summary statistics.
    """

    x = np.asarray(x)
    y = np.asarray(y)
    bin_edges = np.asarray(bins)
    nbin = len(bin_edges) - 1

    # ---------------------------------------------------------
    # Basic masks
    # ---------------------------------------------------------
    y_good = np.isfinite(y)
    y_bad = ~y_good
    x_bin_idx = _digitize_bins(x, bin_edges)

    # ---------------------------------------------------------
    # Percentile definitions
    # ---------------------------------------------------------
    pciles = [0, 2.5, 5, 10, 16, 20, 25, 50, 75, 80, 84, 90, 95, 97.5, 100]
    pcile_names = ['0P', '2.5P', '5P', '10P', '16P', '20P', '25P', '50P', '75P', '80P', '84P', '90P', '95P', '97.5P', '100P']
    pcile_err_names = [
        '0P_err', '2.5P_err', '5P_err', '10P_err', '16P_err', '20P_err', '25P_err',
        '50P_err', '75P_err', '80P_err', '84P_err', '90P_err', '95P_err', '97.5P_err', '100P_err'
    ]

    # ---------------------------------------------------------
    # Initialise output dictionary
    # ---------------------------------------------------------
    nanarr = np.full(nbin, np.nan)

    bin_output = {
        'Counts': np.zeros(nbin, dtype=int),
        'Invalids': np.zeros(nbin, dtype=int),
        'bin_Means': nanarr.copy(),
        'bin_Medians': nanarr.copy(),
        'Means': nanarr.copy(),
        'Medians': nanarr.copy(),
        'Sigma': nanarr.copy(),
        'Sum': nanarr.copy(),
    }

    # Add percentile outputs
    for pcile_name, pcile_err_name in zip(pcile_names, pcile_err_names):
        bin_output[pcile_name] = nanarr.copy()
        bin_output[pcile_err_name] = nanarr.copy()

    # Add bootstrap outputs -- one lo/hi pair per confidence level, for
    # every percentile plus the mean and sigma.
    bs_stat_names = pcile_names + ['Means', 'Sigma']
    bs_ci_suffixes = [
        'lo_1sigma', 'hi_1sigma',
        'lo_2sigma', 'hi_2sigma',
        'lo_90CI', 'hi_90CI'
    ]

    for stat in bs_stat_names:
        for suffix in bs_ci_suffixes:
            bin_output[f'bs_{stat}_{suffix}'] = nanarr.copy()

    # ---------------------------------------------------------
    # Loop through bins
    # ---------------------------------------------------------
    for ibin in range(nbin):

        # Objects in this x-bin (vectorized assignment computed above)
        bin_mask = x_bin_idx == ibin

        # Count all objects in bin, plus invalid y values
        bin_output['Counts'][ibin] = np.sum(bin_mask)
        bin_output['Invalids'][ibin] = np.sum(bin_mask & y_bad)

        # Require enough total objects in the bin
        if bin_output['Counts'][ibin] <= bin_min:
            continue

        # Keep only finite y values for summary stats
        bin_valid = bin_mask & y_good
        counts = np.sum(bin_valid)

        # Require enough valid values too
        if counts <= bin_min:
            continue

        x_subset = x[bin_valid]
        y_subset = y[bin_valid]

        # -----------------------------------------------------
        # Basic statistics
        # -----------------------------------------------------
        y_median = np.median(y_subset)
        bin_output['Means'][ibin] = np.mean(y_subset)
        bin_output['Medians'][ibin] = y_median
        bin_output['Sigma'][ibin] = np.std(y_subset)
        bin_output['Sum'][ibin] = np.sum(y_subset)

        # Percentiles and errors relative to median. All percentiles are
        # computed together in a single call rather than one call each.
        pcile_vals = np.percentile(y_subset, pciles)
        for val, pcile, pcile_name, pcile_err_name in zip(pcile_vals, pciles, pcile_names, pcile_err_names):
            bin_output[pcile_name][ibin] = val
            if pcile < 50:
                bin_output[pcile_err_name][ibin] = y_median - val
            elif pcile > 50:
                bin_output[pcile_err_name][ibin] = val - y_median
            else:
                bin_output[pcile_err_name][ibin] = 0.0

        # -----------------------------------------------------
        # Bootstrap
        # -----------------------------------------------------
        if bs and counts > 1:

            # Draw bootstrap indices (with replacement):
            # shape = (number of resamples, sample size per resample)
            boot_idx = np.random.randint(0, counts, size=(bs, counts))
            y_boot = y_subset[boot_idx]

            # Bootstrap percentile distributions -- again, every percentile
            # for every resample is computed in one call rather than looped.
            pcile_samples = np.percentile(y_boot, pciles, axis=1)  # shape (len(pciles), bs)
            for ipcile, pcile_name in enumerate(pcile_names):
                pcile_sample = pcile_samples[ipcile]
                bin_output[f'bs_{pcile_name}_lo_1sigma'][ibin] = np.percentile(pcile_sample, 16)
                bin_output[f'bs_{pcile_name}_hi_1sigma'][ibin] = np.percentile(pcile_sample, 84)
                bin_output[f'bs_{pcile_name}_lo_2sigma'][ibin] = np.percentile(pcile_sample, 2.5)
                bin_output[f'bs_{pcile_name}_hi_2sigma'][ibin] = np.percentile(pcile_sample, 97.5)
                bin_output[f'bs_{pcile_name}_lo_90CI'][ibin] = np.percentile(pcile_sample, 5)
                bin_output[f'bs_{pcile_name}_hi_90CI'][ibin] = np.percentile(pcile_sample, 95)

            # Bootstrap mean and sigma distributions
            stat_samples = {
                'Means': np.mean(y_boot, axis=1),
                'Sigma': np.std(y_boot, axis=1),
            }

            for stat, stat_sample in stat_samples.items():
                bin_output[f'bs_{stat}_lo_1sigma'][ibin] = np.percentile(stat_sample, 16)
                bin_output[f'bs_{stat}_hi_1sigma'][ibin] = np.percentile(stat_sample, 84)
                bin_output[f'bs_{stat}_lo_2sigma'][ibin] = np.percentile(stat_sample, 2.5)
                bin_output[f'bs_{stat}_hi_2sigma'][ibin] = np.percentile(stat_sample, 97.5)
                bin_output[f'bs_{stat}_lo_90CI'][ibin] = np.percentile(stat_sample, 5)
                bin_output[f'bs_{stat}_hi_90CI'][ibin] = np.percentile(stat_sample, 95)

    return bin_output


def bin_3d(x, y, z, xbins, ybins, bin_min=5):
    """
    Calculate binned statistic (mean/median/16th-84th percentile) for z as
    a function of x and y, on a 2D grid of bins.

    Parameters
    ----------
    x, y : array-like
        Coordinates used for binning.
    z : array-like
        Values to summarise within each (x, y) cell.
    xbins, ybins : array-like
        Bin edges for x and y.
    bin_min : int, optional
        Minimum number of objects in a cell required to compute statistics.

    Returns
    -------
    output : dict
        'Means', '50P', '16P', '84P', 'Count' -- each shape (ny, nx).
    """

    x = np.asarray(x)
    y = np.asarray(y)
    z = np.asarray(z)
    xbins = np.asarray(xbins)
    ybins = np.asarray(ybins)

    nbins_x = len(xbins) - 1
    nbins_y = len(ybins) - 1

    output = {
        'Means': np.full((nbins_y, nbins_x), np.nan),
        '50P': np.full((nbins_y, nbins_x), np.nan),
        '16P': np.full((nbins_y, nbins_x), np.nan),
        '84P': np.full((nbins_y, nbins_x), np.nan),
        'Count': np.zeros((nbins_y, nbins_x)),
    }

    # Bin assignment for x and y is done once up front (vectorised), then
    # each grid cell just looks up which precomputed indices match -- much
    # cheaper than re-testing `(x >= xlo) & (x < xhi)` against the whole
    # array for every one of the nbins_x * nbins_y cells.
    x_bin_idx = _digitize_bins(x, xbins)
    y_bin_idx = _digitize_bins(y, ybins)
    in_range = (x_bin_idx >= 0) & (y_bin_idx >= 0)

    for ixbin in range(nbins_x):
        ix_mask = in_range & (x_bin_idx == ixbin)
        if not np.any(ix_mask):
            continue  # skip empty x-columns entirely
        for iybin in range(nbins_y):
            cell_mask = ix_mask & (y_bin_idx == iybin)
            ibin_z = z[cell_mask]
            z_count = len(ibin_z)

            output['Count'][iybin, ixbin] = z_count
            if z_count > bin_min:
                z_good = ibin_z[np.isfinite(ibin_z)]
                if len(z_good) == 0:
                    continue

                output['Means'][iybin, ixbin] = np.mean(z_good)
                output['50P'][iybin, ixbin] = np.median(z_good)
                output['16P'][iybin, ixbin] = np.percentile(z_good, 16)
                output['84P'][iybin, ixbin] = np.percentile(z_good, 84)

    return output


# --- Excess / normalisation relative to a control relation -------------------

def find_excess_2d(x, y, bins, prop='50P', xmatch=None, ymatch=None, ylog=False):
    """
    find_excess_2d : function
    ----------------------
    Normalise y against a control x-y relation, binned in x. For each point
    (x_i, y_i), the point is assigned to its x-bin, the control relation's
    summary statistic (`prop`) is looked up for that bin, and y_i is divided
    by (or, if ylog, has subtracted from it) that matched value. This is the
    "excess relative to the control sample" -- e.g. how far above/below the
    typical y is for objects of similar x, relative to some reference
    population.

    Parameters
    ----------
    x : array-like
        x values of data to normalise.
    y : array-like
        y values of data to normalise.
    bins : array-like
        Edges of x bins.
    prop : str
        Which `bin_2d` output statistic to use as the control relation
        (e.g. '50P', 'Means').
    xmatch : array-like, optional
        x values of the control/reference set. Defaults to `x` (i.e. the
        data is normalised against its own binned relation) if omitted.
    ymatch : array-like, optional
        y values of the control/reference set. Defaults to `y` if omitted.
    ylog : bool
        If True, compute `y - matched_value` (an additive/log-style excess)
        instead of the default `y / matched_value` (a multiplicative excess).

    Returns
    -------
    y_normalised : ndarray
        Normalised y values, same length as `y`. Points whose x falls
        outside the range of `bins` are returned as NaN.
    """

    x = np.asarray(x)
    y = np.asarray(y)

    # Build (or reuse) the control relation.
    if xmatch is None or ymatch is None:
        xmatch, ymatch = x, y
    else:
        xmatch = np.asarray(xmatch)
        ymatch = np.asarray(ymatch)

    median_relation = bin_2d(x=xmatch, y=ymatch, bins=bins, bin_min=5)[prop]

    # Look up each point's control value directly by its bin index. Points
    # outside the bin range are marked invalid (-1) and get NaN rather than
    # being matched to whichever bin the index would otherwise wrap to.
    bin_allocation = _digitize_bins(x, bins)
    matched_medians = np.full(len(x), np.nan)
    valid = bin_allocation >= 0
    matched_medians[valid] = median_relation[bin_allocation[valid]]

    if not ylog:
        y_normalised = y / matched_medians
    else:
        y_normalised = y - matched_medians

    return y_normalised


def find_excess_3d(x, y, z, xbins, ybins, xmatch=None, ymatch=None, zmatch=None, zlog=False, use='50P'):
    """
    find_excess_3d : function
    ----------------------
    Normalise z against a control x-y-z relation, binned on a 2D (x, y)
    grid. For each point (x_i, y_i, z_i), the point is assigned to its
    (x, y) cell, the control relation's summary statistic (`use`) is looked
    up for that cell, and z_i is divided by (or, if zlog, has subtracted
    from it) that matched value.

    Parameters
    ----------
    x : array-like
        x values of data to normalise.
    y : array-like
        y values of data to normalise.
    z : array-like
        z values of data to normalise.
    xbins : array-like
        Edges of x bins.
    ybins : array-like
        Edges of y bins.
    xmatch : array-like, optional
        x values of the control/reference set. Defaults to `x` if omitted.
    ymatch : array-like, optional
        y values of the control/reference set. Defaults to `y` if omitted.
    zmatch : array-like, optional
        z values of the control/reference set. Defaults to `z` if omitted.
    zlog : bool
        If True, compute `z - matched_value` instead of `z / matched_value`.
    use : str
        Which `bin_3d` output statistic to use as the control relation
        (e.g. '50P', 'Means').

    Returns
    -------
    z_normalised : ndarray
        Normalised z values, same length as `z`. Points whose (x, y) falls
        outside the (xbins, ybins) grid are returned as NaN.
    """

    x = np.asarray(x)
    y = np.asarray(y)
    z = np.asarray(z)

    # Build (or reuse) the control relation.
    if xmatch is None or ymatch is None or zmatch is None:
        xmatch, ymatch, zmatch = x, y, z
    else:
        xmatch = np.asarray(xmatch)
        ymatch = np.asarray(ymatch)
        zmatch = np.asarray(zmatch)

    median_relation = bin_3d(xmatch, ymatch, zmatch, xbins, ybins)[use]

    # Same idea as find_excess_2d, just across a 2D (x, y) grid: look up
    # each point's cell directly, and anything outside the grid gets NaN.
    bin_allocation_x = _digitize_bins(x, xbins)
    bin_allocation_y = _digitize_bins(y, ybins)
    valid = (bin_allocation_x >= 0) & (bin_allocation_y >= 0)

    matched_medians = np.full(len(z), np.nan)
    matched_medians[valid] = median_relation[bin_allocation_y[valid], bin_allocation_x[valid]]

    if not zlog:
        z_normalised = z / matched_medians
    else:
        z_normalised = z - matched_medians

    return z_normalised


# =============================================================================
#  PLOTTING TOOLS
# =============================================================================
#
#  lighten_color      -- lighten/darken a matplotlib color
#  adjust_alpha       -- return a color with a given alpha (transparency)
#
# =============================================================================

import matplotlib
import colorsys


def lighten_color(color, fac=1.0):
    """
    lighten_color : function
    ----------------------
    Lightens the given color by multiplying its luminosity by `fac`
    (fac > 1 lightens, fac < 1 darkens). Input can be matplotlib color
    string, hex string, or RGB tuple.

    """

    try:
        c = matplotlib.colors.cnames[color]
    except (KeyError, TypeError):
        # Not a recognised color name (or not hashable, e.g. already an
        # RGB tuple) -- fall through and pass it to to_rgb() as-is.
        c = color

    h, l, s = colorsys.rgb_to_hls(*matplotlib.colors.to_rgb(c))
    l = min(max(l * fac, 0.0), 1.0)  # clamp -- colorsys won't do it for us
    return colorsys.hls_to_rgb(h, l, s)


def adjust_alpha(color, alpha=1):
    """
    adjust_alpha : function
    ----------------------
    Adjust the alpha value of a color.

    """
    return matplotlib.colors.to_rgba(color, alpha=alpha)