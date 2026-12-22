import unittest
import numpy as np
import acceptance_queue_shape_fix_v2 as fix


class ShapeModeRoutingTests(unittest.TestCase):
    def test_shape_aligned_routes_to_credited_ceil_not_legacy(self):
        cum=np.tile(np.arange(145,dtype=float),(2,1));rho=np.ones(2)
        created=np.array([0,1]);idx=np.arange(2);seen=np.array([1,0])
        for lag in (0,28):
            shape=fix.greedy_for_mode("shape_aligned",cum,rho,created,0,lag)
            aligned=fix.greedy_for_mode("aligned",cum,rho,created,0,lag)
            legacy=fix.greedy_for_mode("legacy",cum,rho,created,0,lag)
            np.testing.assert_array_equal(shape(idx,seen,0),[143-lag,143-lag])
            np.testing.assert_array_equal(shape(idx,seen,0),aligned(idx,seen,0))
            self.assertEqual(legacy(idx,seen,0)[0],142-lag)
            self.assertEqual(legacy(idx,seen,0)[1],143-lag)

    def test_unknown_mode_fails(self):
        with self.assertRaises(KeyError):fix.greedy_for_mode("misspelled_shape",None,None,None,None,None)


if __name__=="__main__":unittest.main()
