import importlib.util
from pathlib import Path
from types import SimpleNamespace
import unittest
import numpy as np

spec = importlib.util.spec_from_file_location('kwik_curation', Path(__file__).parents[1] / 'plugins/kwik_curation.py')
plugin = importlib.util.module_from_spec(spec)
spec.loader.exec_module(plugin)

class Tests(unittest.TestCase):
    def test_selected_spikes_are_ordered_and_cluster_required(self):
        c = SimpleNamespace(supervisor=SimpleNamespace(selected=[3], clustering=SimpleNamespace(spikes_in_clusters=lambda c: [3, 0, 2])), model=SimpleNamespace(spike_times=np.array([.1, .2, .3, .4])))
        ids, times = plugin.selected_spikes(c)
        np.testing.assert_array_equal(ids, [0,2,3])
        np.testing.assert_allclose(times, [.1,.3,.4])
        c.supervisor.selected = [1,2]
        with self.assertRaises(ValueError): plugin.selected_spikes(c)

    def test_feature_alignment_even_when_ids_are_unordered(self):
        data = np.arange(60).reshape(10, 2, 3)
        ids = np.array([4,1,7])
        np.testing.assert_array_equal(plugin.features_for_spikes(SimpleNamespace(all_features=data), ids), data[ids].reshape(3,6))

    def test_short_isi_flags_both_spikes(self):
        np.testing.assert_array_equal(plugin.short_isi_labels(np.array([0., .001, .01, .0105, .020])), [1,1,1,1,0])
        with self.assertRaises(ValueError): plugin.short_isi_labels(np.array([1.,0.]))

    def test_mahalanobis_identifies_extreme_outlier(self):
        r = np.random.default_rng(42)
        x = r.normal(size=(500, 3)); x[-1] = 50
        out = plugin.mahalanobis_labels(x)
        self.assertEqual(out[-1], 1)
        self.assertLess(out.sum(), 20)

    def test_actions_register_only_for_target_controller(self):
        from phy import emit
        callbacks = {}
        class Actions:
            def add(self, **kwargs):
                def register(f):
                    callbacks[f.__name__] = f
                    return f
                return register
        supervisor = SimpleNamespace(actions=Actions())
        controller = SimpleNamespace(gui_name='KwikGUI', supervisor=supervisor)
        plugin.KwikCurationPlugin().attach_to_controller(controller)
        emit('gui_ready', object(), None)
        self.assertEqual(callbacks, {})
        emit('gui_ready', controller, None)
        self.assertEqual(set(callbacks), {'kwik_short_isi', 'kwik_feature_outliers', 'kwik_umap_recluster'})

    def test_noop_does_not_split(self):
        calls = []
        c = SimpleNamespace(supervisor=SimpleNamespace(actions=SimpleNamespace(split=lambda *a: calls.append(a))))
        plugin.apply_split(c, np.arange(4), np.zeros(4), 'test')
        self.assertEqual(calls, [])
        plugin.apply_split(c, np.arange(4), np.array([0,1,0,1]), 'test')
        self.assertEqual(len(calls), 1)

if __name__ == '__main__': unittest.main()
