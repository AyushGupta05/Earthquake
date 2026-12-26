import unittest
import torch

from experiments.ablation import KINDS, VariantHead, power_sum
from experiments.response import training_prior, ResponseHead


class AblationTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(81)
        self.z = torch.randn(12,7)
        self.a = torch.randn(12)-6.
        self.j = torch.arange(3).repeat(4)
        self.n = torch.randn(12)-7.
        self.prior = training_prior([1.,1.4,1.6,5.,6.1])

    def test_power_sum_for_common_and_extreme_signals(self):
        torch.testing.assert_close(power_sum(self.a,self.n),
                                   .5*torch.log10(10**(2*self.a)+10**(2*self.n)))
        q = torch.tensor([-100.,100.])
        torch.testing.assert_close(power_sum(q,q),q+.150514998)
        torch.testing.assert_close(power_sum(q,-q),q.abs())

    def test_initial_control_matches_static(self):
        for name in ("auxiliary","conditional","variance"):
            torch.manual_seed(5)
            base = ResponseHead(7,self.prior,"static")
            torch.manual_seed(5)
            control = VariantHead(7,self.prior,name)
            p,_ = control(self.z,self.a,self.j)
            torch.testing.assert_close(p.logp,base(self.z,self.a,self.j).logp)

    def test_information_set_and_gradients(self):
        for name in KINDS:
            head = VariantHead(7,self.prior,name)
            if isinstance(head.reg,torch.nn.Linear):
                with torch.no_grad():
                    head.reg.weight.normal_(0,.2)
            if name=="measured":
                with self.assertRaises(ValueError):
                    head(self.z,self.a,self.j)
                pred,n = head(self.z,self.a,self.j,self.n)
                torch.testing.assert_close(n,self.n)
            else:
                with self.assertRaises(ValueError):
                    head(self.z,self.a,self.j,self.n)
                pred,n = head(self.z,self.a,self.j)
            if name!="unrestricted":
                self.assertGreaterEqual(torch.diff(pred.loc,dim=1).min(),-2.e-6)
            if name=="concave":
                self.assertLess(torch.diff(pred.loc,n=2,dim=1).max(),1.e-5)
            torch.testing.assert_close(pred.p.sum(-1),torch.ones(12))
            loss = pred.losses(torch.linspace(1,6,12)).sum()
            if n is not None:
                loss = loss+(n-self.n).square().mean()
            loss.backward()
            self.assertTrue(all(x.grad is None or x.grad.isfinite().all() for x in head.parameters()))


if __name__=="__main__":
    unittest.main()
