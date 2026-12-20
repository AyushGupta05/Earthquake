import unittest

import torch
from experiments.decoder import Decoder,late_gain,tokenize
from experiments.response import response


class DecoderTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(219)
        self.x = torch.randn(5,3,500)
        self.a = torch.randn(5,3)-6.
        self.inv = torch.randn(5,3,8)
        self.station = torch.randn(5,7)

    def test_token_invariance(self):
        z = tokenize(self.x)
        torch.testing.assert_close(z[:,:4],tokenize(self.x[:,:,:100]))
        torch.testing.assert_close(z,tokenize(3.1*self.x+1.7),rtol=1.e-4,atol=1.e-5)
        self.assertTrue(torch.isfinite(tokenize(torch.zeros_like(self.x))).all())

    def test_causal(self):
        for kind in ("growth","ordered","flat","flexible"):
            net = Decoder(7,torch.zeros(101),kind,d=16).eval()
            def evaluate(x,a,v):
                law,_ = net(tokenize(x),a,v,self.station)
                return law.p.reshape(len(x),-1,101)
            full = evaluate(self.x,self.a,self.inv)
            for k,n in enumerate((100,300),1):
                earlier = evaluate(self.x[:,:,:n],self.a[:,:k],self.inv[:,:k])
                later = self.x.clone()
                later[:,:,n:] *= -1.e5
                a = self.a.clone()
                a[:,k:] += 10.
                v = self.inv.clone()
                v[:,k:] += 20.
                other = evaluate(later,a,v)
                torch.testing.assert_close(full[:,:k],earlier,atol=1.e-6,rtol=1.e-5)
                torch.testing.assert_close(full[:,:k],other[:,:k],atol=1.e-6,rtol=1.e-5)
            terms = net.terms(net(tokenize(self.x),self.a,self.inv,self.station),torch.arange(5.),self.a)
            self.assertTrue(torch.isfinite(terms).all())
            terms.sum().backward()
            self.assertTrue(torch.isfinite(net.embed.weight.grad).all())

    def test_coupled_response(self):
        y = torch.arange(-5,96).double()/10
        beta = torch.tensor([[.7],[1.1]],dtype=torch.double)
        t = torch.tensor([[1.],[3.]],dtype=torch.double)
        knee = torch.full_like(beta,5.)
        gain = late_gain(y,beta,.2,knee,t)
        self.assertTrue((gain.diff(dim=1)>=-1.e-10).all())
        torch.testing.assert_close(gain[:,40],torch.zeros(2,dtype=gain.dtype))
        moved = response(y,beta,.2,5.+2*torch.log10(5./t))
        torch.testing.assert_close(response(y,beta,.2,knee)+gain,moved)
