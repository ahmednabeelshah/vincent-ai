import unittest
from experiments.arithmetic_transfer import panel,tensors
class TransferTests(unittest.TestCase):
    def test_labels(self):
        x,y=tensors([(12,35)],2,True)
        self.assertEqual(x.tolist(),[[[5,2],[3,1],[0,0]]])
        self.assertEqual(y.tolist(),[[3,2,0]])
    def test_panel(self):
        p=panel(2,123,1280)
        self.assertEqual(len(set(p)),1280)
        self.assertEqual(p,panel(2,123,1280))
