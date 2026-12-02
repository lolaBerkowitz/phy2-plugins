"""KwikGUI curation actions for existing Klusta/Neurosuite feature files.

These actions are deliberately separate from the template-specific plugins. They
operate on the current Kwik clustering, not the original .clu/.fet files.
"""
import logging
import numpy as np
from phy import IPlugin, connect

logger = logging.getLogger(__name__)


def selected_spikes(controller):
    """Return time-ordered spike IDs for exactly one selected cluster."""
    clusters = list(controller.supervisor.selected)
    if len(clusters) != 1:
        raise ValueError('Select exactly one cluster in ClusterView.')
    ids = np.asarray(controller.supervisor.clustering.spikes_in_clusters(clusters), dtype=np.int64)
    if len(ids) < 2:
        raise ValueError('The selected cluster needs at least two spikes.')
    times = np.asarray(controller.model.spike_times[ids])
    order = np.argsort(times, kind='stable')
    return ids[order], times[order]


def features_for_spikes(model, spike_ids):
    """Read the stored channel features in spike order as a 2-D matrix."""
    if model.all_features is None:
        raise ValueError('This Kwik dataset has no stored features.')
    # The Kwik memmap supports advanced indexing. Sort for storage access and
    # restore order so feature rows, spike IDs and labels always stay aligned.
    order = np.argsort(spike_ids, kind='stable')
    inverse = np.argsort(order, kind='stable')
    f = np.asarray(model.all_features[spike_ids[order]])[inverse]
    f = f.reshape(len(spike_ids), -1).astype(np.float64)
    if not np.all(np.isfinite(f)):
        raise ValueError('Features contain non-finite values.')
    return f


def short_isi_labels(times, threshold_seconds=0.0015):
    """Flag both spikes of each adjacent pair closer than threshold."""
    if threshold_seconds <= 0 or np.any(np.diff(times) < 0):
        raise ValueError('Times must be sorted and threshold must be positive.')
    short = np.diff(times) < threshold_seconds
    flagged = np.zeros(len(times), dtype=bool)
    flagged[:-1] |= short
    flagged[1:] |= short
    return flagged.astype(np.int64)


def mahalanobis_labels(features, tail_probability=0.001):
    """Flag multivariate feature outliers using regularized covariance."""
    from scipy.stats import chi2
    from sklearn.covariance import LedoitWolf
    from sklearn.preprocessing import StandardScaler
    if not 0 < tail_probability < 1:
        raise ValueError('Tail probability must be between zero and one.')
    if len(features) < max(20, features.shape[1] + 1):
        raise ValueError('Not enough spikes to estimate feature covariance.')
    standardized = StandardScaler().fit_transform(features)
    varying = np.std(standardized, axis=0) > 1e-12
    if not varying.any():
        raise ValueError('All feature dimensions are constant.')
    standardized = standardized[:, varying]
    dist2 = LedoitWolf().fit(standardized).mahalanobis(standardized)
    return (dist2 > chi2.ppf(1-tail_probability, standardized.shape[1])).astype(np.int64)


def umap_labels(features, n_clusters):
    """Cluster scaled features in a reproducible 2-D UMAP embedding."""
    from sklearn.cluster import MiniBatchKMeans
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler
    from umap import UMAP
    n = len(features)
    if not 2 <= n_clusters <= min(20, n - 1):
        raise ValueError('Choose between 2 and min(20, number of spikes - 1) clusters.')
    if n < 20:
        raise ValueError('UMAP clustering requires at least 20 spikes.')
    x = StandardScaler().fit_transform(features)
    x = PCA(n_components=min(30, x.shape[1], n - 1), random_state=42).fit_transform(x)
    embedding = UMAP(n_neighbors=min(30, n-1), n_components=2,
                     min_dist=0.2, random_state=42, n_jobs=1).fit_transform(x)
    return MiniBatchKMeans(n_clusters=n_clusters, random_state=42,
                           n_init=10, batch_size=1024).fit_predict(embedding).astype(np.int64)


def apply_split(controller, spike_ids, labels, operation):
    if len(spike_ids) != len(labels):
        raise ValueError('Spike and label counts do not match.')
    unique, counts = np.unique(labels, return_counts=True)
    if len(unique) < 2:
        logger.info('%s: no split (all spikes have the same label).', operation)
        return
    logger.info('%s: split %d spikes into %s; inspect and undo if needed.',
                operation, len(spike_ids), dict(zip(unique.tolist(), counts.tolist())))
    controller.supervisor.actions.split(spike_ids, labels)


class KwikCurationPlugin(IPlugin):
    """Experimental Kwik-specific versions of the ISI, outlier and UMAP actions."""
    def attach_to_controller(self, controller):
        if controller.gui_name != 'KwikGUI':
            raise ValueError('KwikCurationPlugin requires KwikGUI.')

        @connect
        def on_gui_ready(sender, gui):
            if sender is not controller:
                return

            @controller.supervisor.actions.add(shortcut='alt+i')
            def kwik_short_isi():
                """Split both members of spike pairs less than 1.5 ms apart."""
                try:
                    ids, times = selected_spikes(controller)
                    apply_split(controller, ids, short_isi_labels(times), 'Short ISI')
                except Exception:
                    logger.exception('Short ISI action failed')

            @controller.supervisor.actions.add(shortcut='alt+x')
            def kwik_feature_outliers():
                """Split feature-space Mahalanobis outliers (chi-square tail 0.001)."""
                try:
                    ids, _ = selected_spikes(controller)
                    labels = mahalanobis_labels(features_for_spikes(controller.model, ids))
                    apply_split(controller, ids, labels, 'Feature outliers')
                except Exception:
                    logger.exception('Feature outlier action failed')

            @controller.supervisor.actions.add(shortcut='alt+k', prompt=True, prompt_default=lambda: 4)
            def kwik_umap_recluster(n_clusters):
                """Split the selected cluster using UMAP and k-means."""
                try:
                    ids, _ = selected_spikes(controller)
                    labels = umap_labels(features_for_spikes(controller.model, ids), int(n_clusters))
                    apply_split(controller, ids, labels, 'UMAP reclustering')
                except Exception:
                    logger.exception('UMAP reclustering failed')
