"""Independent checks. Run via python -m unittest -v test_lab."""
import unittest
import numpy as np
import torch
from data import generate, labels, SPLITS, TASKS
from model import Transformer, VARIANTS, FOLLOWUP

torch.set_num_threads(1)


class LabTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(13)
        self.x = generate(9876,24,8)

    def test_disjoint_and_distinct(self):
        seen = set()
        for spec in SPLITS.values():
            x = generate(*spec).numpy()
            rows = {r.tobytes() for r in x.astype(np.uint8)}
            self.assertEqual(len(rows),len(x))
            self.assertFalse(rows & seen)
            seen.update(rows)
            for field in (0,1):
                self.assertTrue((np.diff(np.sort(x[:,:,field],1),axis=1)>0).all())
            np.testing.assert_array_equal(np.sort(x[:,:,0],1),np.sort(x[:,:,2],1))

    def test_oracle(self):
        for task in TASKS:
            y,src = labels(self.x,task)
            for i,seq in enumerate(self.x.tolist()):
                values = {k:v for k,v,q,s in seq}
                for j,(_,_,q,s) in enumerate(seq[1:],1):
                    truth = values[q] if task=='lookup' or (task=='switch' and s) else seq[j-1][1]
                    self.assertEqual(truth,y[i,j-1].item())
                    self.assertEqual(truth,seq[src[i,j-1]][1])

    def test_equivariance(self):
        order = torch.randperm(8)
        net = Transformer('no_pos')
        torch.testing.assert_close(net(self.x[:,order]),net(self.x)[:,order],atol=2e-6,rtol=1e-5)
        net = Transformer()
        self.assertGreater((net(self.x[:,order])-net(self.x)[:,order]).abs().max(),.01)

    def test_paired_weights(self):
        torch.manual_seed(123)
        ref = Transformer().state_dict()
        for v in VARIANTS + FOLLOWUP:
            torch.manual_seed(123)
            model = Transformer(v)
            state = model.state_dict()
            for k in ref.keys() & state.keys():
                self.assertTrue(torch.equal(state[k],ref[k]))
            if v.startswith('h') or 'skip' in v or v=='linear_mlp':
                self.assertEqual(sum(p.numel() for p in state.values()),sum(p.numel() for p in ref.values()))

    def test_all_models(self):
        for v in VARIANTS + FOLLOWUP:
            model = Transformer(v)
            z,a,_ = model(self.x,trace=True)
            self.assertEqual(z.shape,(24,8,16))
            for w in a:
                torch.testing.assert_close(w.sum(-1),torch.ones_like(w[...,0]))
            z.square().mean().backward()
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))
            self.assertEqual(model(generate(150,4,16)).shape,(4,16,16))

    def test_head_mask(self):
        net = Transformer('h1')
        masked = net(self.x,mute=(0,0))
        with torch.no_grad():
            net.blocks[0].out.weight.zero_()
        torch.testing.assert_close(masked,net(self.x))

    def test_relative_direction(self):
        model = Transformer('relative')
        with torch.no_grad():
            block = model.blocks[0]
            block.qkv.weight.zero_()
            block.bias[:,6] = 4
            for length in (8,12,16):
                _,a,_ = model(generate(101,5,length),trace=True)
                pred = a[0][:,:,1:].argmax(-1)
                self.assertTrue((pred==torch.arange(length-1)).all())


if __name__ == '__main__':
    unittest.main()
