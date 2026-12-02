# Plugins to Phy2
These plugins add additional features to Phy2. Originally created for Phy1 by Peter Petersen and made compatible with Phy2 by Thomas Hainmueller. Newly updated implementations made by Mingze Dou.

## Features

### Newly Updated Features 
* **ImprovedISIAnalysis** (`alt+i`): Detects ISI conflicts using multiple metrics
* **StableMahalanobisDetection** (`alt+x`): Outlier detection with interactive visualization
* **ReclusterUMAP** (`alt+k`): Modern reclustering using UMAP and template matching
* **GoodLabelsPlugin**: Improved cluster organization that sorts by quality (good > mua > noise). Provides better workflow organization despite Phy's real-time update limitations.

### Legacy Features
* **Reclustering** (`alt+shift+k`, `alt+shift+t`): KlustaKwik 2.0 based reclustering
* **Mahalanobis Distance** (`alt+shift+x`): Outlier detection (threshold: 16 std)
* **K-means Clustering** (`alt+shift+q`): Basic clustering with adjustable clusters
* **ISI Violation** (`alt+shift+i`): Visualize refractory period violations

## Dependencies
```bash
pip install pandas numpy scipy scikit-learn umap-learn
```

## Installation
1. Copy the plugin files from the `plugins` directory of this repository to your Phy user configuration directory, inside a `plugins` subfolder.
   - On Windows, this is typically `C:\Users\<YourUserName>\.phy\plugins`.
   - If the `plugins` folder doesn't exist, you will need to create it.
2. Copy other supporting files (e.g., `phy_config.py`, `klustakwik.exe` if used) from the root of this repository to your Phy user configuration directory (e.g., `~/.phy/` or `C:\Users\<YourUserName>\.phy`).
3. Install dependencies (see [Dependencies](#dependencies) section above).
4. Copy 'tempdir.py' (from the `plugins` directory of this repository) to `*YourPhyDirectory*/phy/utils`.

## Authors
- Original Phy1: Peter Petersen
- Phy2 compatibility: Thomas Hainmueller
- New implementations: Mingze Dou

## How to Cite
[![DOI](https://zenodo.org/badge/126424002.svg)](https://zenodo.org/badge/latestdoi/126424002)

## Experimental Kwik GUI actions

`plugins/kwik_curation.py` provides a separate `KwikCurationPlugin` for Kwik datasets. It does not replace the Template GUI plugins. These are exploratory operations and may change cluster assignments in the open `.kwik` file; use a working copy, inspect the result, and undo unwanted splits before saving.

- **Alt+I:** split both spikes in each adjacent pair separated by less than 1.5 ms. This is a review aid, not a classification of noise. It is not identical to the existing ISI plugins.
- **Alt+X:** split feature-space outliers using a Ledoit-Wolf regularized covariance and a chi-square upper-tail probability of 0.001. This is not equivalent to the original Mahalanobis plugin's method or threshold.
- **Alt+K:** prompt for the number of groups and split using PCA, UMAP and k-means on stored features. This does not perform the template-similarity merging in the original UMAP plugin.

Select exactly one cluster before invoking an action. Alt+K can be slow on large clusters. Actions use every spike from that selected cluster, and never write Neurosuite files; phy saves changes to the opened `.kwik`. Input feature quality and channel mapping must be validated independently. This is especially important when converting `.fet` files, because the meaning and order of columns vary by extraction pipeline. These actions have not been validated as scientific classifiers.

Install the scientific dependencies in the same environment as phy (`numpy`, `scipy`, `scikit-learn`, `umap-learn`), then copy `kwik_curation.py` into a configured plugin directory. Enable it by adding this line to the existing `~/.phy/phy_config.py`, without replacing other configuration:

```python
c.KwikGUI.plugins = ['KwikCurationPlugin']
```

If `c.KwikGUI.plugins` already contains entries, add the new name to the existing list instead of replacing it. Restart phy, choose a cluster, and check its actions menu and terminal log. Before any real curation, test the actions on a copy of the complete `.kwik` and `.kwx` pair. Existing template-specific and legacy plugins, including `GoodLabelsPlugin`, are not ported by this addition; duplicate plugin names or keyboard shortcuts can conflict if both sets are enabled. Disable those conflicting plugins when testing this one.
