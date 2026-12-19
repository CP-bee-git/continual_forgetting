import unittest
import torch
import numpy as np
from replay import Memory, batches
from metrics import metrics


def data(classes):
    y = torch.tensor(classes)
    return y[:, None].float().expand(-1, 2048), y


class TestReplay(unittest.TestCase):
    def test_capacity_alignment_and_rebalancing(self):
        m = Memory(12, True)
        m.add(0, data([0]*100 + [1]*10), 5)
        self.assertEqual(sorted(m.counts().values()), [6, 6])
        m.add(1, data([0]*10 + [2]*60), 6)
        self.assertEqual(sorted(m.counts().values()), [3]*4)
        m.add(2, data([0]*10 + [4]*10), 7)
        self.assertEqual(sorted(m.counts().values()), [2]*6)
        self.assertTrue(torch.equal(m.x[:,0].long(), m.y))
        np.testing.assert_array_equal(m.groups % 5, m.y.numpy())
        self.assertEqual(m.x.untyped_storage().nbytes(), 12*2048*4)

    def test_uniform_matches_global_priorities(self):
        m = Memory(17, False)
        keys = []
        for i in range(3):
            m.add(i, data([i]*50), 100+i)
            keys.extend(np.random.default_rng(100+i).random(50))
        np.testing.assert_array_equal(sorted(m.keys), sorted(keys)[:17])

    def test_shuffle_and_no_singleton(self):
        for n in (2, 63, 64, 65, 128, 129):
            b = batches(n, 12)
            self.assertGreater(min(map(len,b)), 1)
            self.assertTrue(torch.equal(torch.cat(b).sort().values, torch.arange(n)))
            self.assertTrue(torch.equal(torch.cat(b), torch.cat(batches(n,12))))

    def test_peak_excludes_future_and_current(self):
        result = metrics([[80,99,99],[95,60,99],[70,65,90]])
        self.assertEqual(result['AF'], 10)
        self.assertEqual(result['BWT'], -2.5)
        self.assertEqual(result['final'], 75)
        self.assertEqual(result['last'], 90)


if __name__ == '__main__':
    unittest.main()
