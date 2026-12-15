import math

import torch
import numpy as np
from scipy.stats import pearsonr
try:
    import skfda
except:
    skfda = None

try:
    from matplotlib import pyplot as plt
except:
    plt = None


class FuncBasisTRF(torch.nn.Module):

    def __init__(self, inDim, outDim, tmin_idx, tmax_idx, timeshiftLimit_idx ,device) -> None:
        super().__init__()
        self.timeshiftLimit_idx = torch.tensor(timeshiftLimit_idx)
        self.time_embedding = self.get_time_embedding(
            tmin_idx, tmax_idx, device) 
        self.time_embedding_ext = self.get_time_embedding(
            tmin_idx-timeshiftLimit_idx, tmax_idx+timeshiftLimit_idx, device) 
        nWin = self.time_embedding_ext.shape[-2]
        TRFs = torch.zeros((outDim, inDim, nWin),device=device)
        self.register_buffer('TRFs',TRFs)

    # def corrected_time_embedding(self, t):
        # return t + + self.timeshiftLimit_idx

    def TRF(self):
        # (outDim, inDim, nWin)
        #(nBatch, 1, 1, nWin, nSeq)
        return self.forward(1, 0, 1)[0,...,0]#.detach().cpu().numpy()      

    @property
    def inDim(self):
        return self.TRFs.shape[1]
    
    @property
    def outDim(self):
        return self.TRFs.shape[0]
    
    @property
    def nWin(self):
        return self.TRFs.shape[2]
    
    @property
    def nBasis(self):
        raise NotImplementedError
    
    def vis(self):
        raise NotImplementedError
    
    def forward(self, a,  b, c):
        raise NotImplementedError
    
    def fitTRFs(self, TRFs:np.ndarray):
        raise NotImplementedError
    
    def get_time_embedding(self, tmin_idx, tmax_idx, device = 'cpu'):
        #(1, 1, 1, nWin, 1) 
        return torch.arange(tmin_idx,tmax_idx+1, device=device)\
            .view(1,1,1,-1,1)
    
    @property
    def timelag_idx(self,):
        return self.time_embedding.detach().cpu().squeeze()

    @property
    def timelag_idx_ext(self,):
        return self.time_embedding_ext.detach().cpu().squeeze()

    def disable_grad_weights(self):
        pass

    def enable_grad_weights(self):
        pass

def build_gaussian_response(x, mu, sigma):
    # x: (nBatch, 1, 1, nWin, nSeq)
    # mu: (nBasis)
    # sigma: (nBasis, outDim, inDim)
    # output: (nBatch, nBasis, outDim, inDim, nWin, nSeq)

    # x: (nBatch, 1, 1, 1, nWin, nSeq)
    if x.ndim == 5:
        x = x[:, None, ...]
    # mu: (nBasis, 1, 1, 1, 1)
    mu = mu[..., None, None, None, None]
    # sigma: (nBasis, outDim, inDim,  1, 1)
    sigma = sigma[..., None, None]
    # output: (nBatch, nBasis, outDim, inDim, nWin, nSeq)
    return torch.exp(-(x-mu)**2 / (2*(sigma)**2))

def solve_coef(gaussresps, trf):
    nWin = trf.shape[0]
    A = np.concatenate([gaussresps, np.ones((1,nWin))], axis = 0).T
    coefs = np.linalg.lstsq(A, trf, rcond=None)[0]
    return coefs

class GaussianBasisTRF(FuncBasisTRF):
    
    def __init__(
        self,
        inDim,
        outDim,
        tmin_idx, 
        tmax_idx,
        nBasis,
        timeshiftLimit_idx = 0,
        sigmaMin = None,
        sigmaMax = None,
        ifSumInDim = False,
        device = 'cpu',
        mu = None,
        sigma = None,
        include_constant_term = True
    ):
        super().__init__(inDim, outDim, tmin_idx, tmax_idx, timeshiftLimit_idx, device)
        nWin = self.nWin

        if sigmaMin is None:
            sigmaMin = 0.5 * (tmax_idx - tmin_idx) / (nBasis - 1)
        
        if sigmaMax is None:
            sigmaMax = 0.5 * (tmax_idx - tmin_idx) / (nBasis - 1)
                

        ### Fittable Parameters
        ## out projection init
        coefs = torch.ones((nBasis + 1, outDim, inDim), device = device, dtype = torch.float32)
        torch.nn.init.kaiming_uniform_(coefs, a=math.sqrt(5))
        self.coefs = torch.nn.Parameter(coefs)
        ## bias init
        # k = 1 / (inDim * nWin)
        # lower = - np.sqrt(k)
        # upper = np.sqrt(k)
        # self.bias = torch.nn.Parameter(torch.ones(outDim))
        # torch.nn.init.uniform_(self.bias, a = lower, b = upper)
        ## sigma init
        if sigma is not None:
            assert len(sigma) == nBasis
            sigma = torch.tensor(sigma)
        else:
            sigma = torch.ones(nBasis, outDim, inDim, device = device, dtype = torch.float32) * (sigmaMin + sigmaMax) / 2
        self.sigma = torch.nn.Parameter(sigma)
        # torch.nn.init.uniform_(self.sigma, a = lower, b = upper)

        ### Fixed Values
        # timeEmbed = torch.arange(nWin) 
        # self.register_buffer('timeEmbed', timeEmbed)
        time_embedding_ext = self.time_embedding_ext.squeeze()
        tmin_idx_ext, tmax_idx_ext = time_embedding_ext[0], time_embedding_ext[-1]
        if mu is not None:
            assert len(mu) == nBasis
            mu = torch.tensor(mu, device = device, dtype = torch.float32)
        else:
            mu = torch.linspace(tmin_idx_ext.item(), tmax_idx_ext.item(), nBasis + 2, device=device)[1:-1]
        self.register_buffer('mu', mu)
        # self.mu = torch.nn.Parameter(mu)

        sigmaMin = torch.tensor(sigmaMin, device=device)
        self.register_buffer('sigmaMin', sigmaMin)
        sigmaMax = torch.tensor(sigmaMax, device=device)
        self.register_buffer('sigmaMax', sigmaMax)
        self.ifSumInDim = ifSumInDim
        self.include_constant_term = include_constant_term
        self.device = device

    def vec_sum(self, x):
        return self.vec_gauss_sum(x)

    def vec_gauss_sum(self, x):
        sigma = self.sigma
        sigma = torch.maximum(sigma, self.sigmaMin)
        sigma = torch.minimum(sigma, self.sigmaMax)
        # print(sigma)
        # (nBatch, nBasis, outDim, inDim, nWin, nSeq)
        # print(self.mu, sigma)
        gaussResps = build_gaussian_response(
            x, 
            self.mu, 
            sigma
        )
        
        # coefs: (nBasis + 1, outDim, inDim, 1, 1)
        coefs = self.coefs[..., None, None]
        # print(gaussResps.shape)
        # nBatch, _, outDim, inDim, nWin, nSeq = gaussResps.shape
        # (nBatch, nBasis+1, outDim, inDim, nWin, nSeq)
        # aug_gaussResps = torch.cat([gaussResps, torch.ones(nBatch, 1, outDim, inDim, nWin, nSeq, device = self.device)], dim = -5)
        # # wGaussResps = coefs[:-1,...] * gaussResps
        # wGaussResps = coefs * aug_gaussResps
        # # (nBatch, outDim, inDim, nWin, nSeq)
        # wGaussResps = wGaussResps.sum((-5))

        # (nBasis, outDim, inDim, 1, 1)
        coefs_1 = coefs[:-1]
        # (outDim, inDim, 1, 1)
        coefs_2 = coefs[-1]
        # (nBatch, nBasis+1, outDim, inDim, nWin, nSeq)
        w_gauss_resps_1 = coefs_1 * gaussResps
        if self.include_constant_term:
            # print('include constant term')
            w_gauss_resps = w_gauss_resps_1.sum(-5) +  coefs_2
        else:
            w_gauss_resps = w_gauss_resps_1.sum(-5)

        return w_gauss_resps

    def forward(self, a, b, c):
        """
            a,b,c in most strict case (nBatch, 1, 1, 1, nSeq)
            loosly: a,b,c can be (nBatch, nOut, nIn, nWin, nSeq)
        """
        # print(x.shape)
        # output (nBatch, outDim, (inDim), nWin, nSeq)
        # x: x: (nBatch, 1, 1, nWin, nSeq)
        # currently just support the 'component' mode
        x = c * (self.time_embedding - b)
        # x = self.corrected_time_embedding(x)
        wGaussResps = a * self.vec_gauss_sum(x)
        # print(coefs[:,0,0,0,0])
        if self.ifSumInDim:
            # (nBatch, outDim, nWin, nSeq)
            wGaussResps = wGaussResps.sum((-3))
            # wGaussResps = wGaussResps + self.bias[:, None, None]
        # print(wGaussResps)
        return wGaussResps
    
    @property
    def nBasis(self):
        return self.sigma.shape[0]
    
    def fitTRFs(self, TRFs:np.ndarray):
        '''
        TRFs is the numpy array of mtrf weights
        Shape: [nInDim, nLags, nOutput]

        self.coefs: (nBasis+1, outDim, inDim)
        sigma: (nBasis, outDim, inDim)
        '''
        # print(TRFs.shape)
        TRFs = torch.from_numpy(TRFs)
        TRFs = TRFs.permute(2, 0, 1)
        self.TRFs[:,:,:] = TRFs.to(self.device)[:,:,:]
        x = self.time_embedding_ext
        sigma = self.sigma
        # print(sigma)
        # (nBasis, outDim, inDim, nWin)
        with torch.no_grad():
            gaussResps = build_gaussian_response(
                x, 
                self.mu, 
                sigma
            )[0, ..., 0].cpu().numpy()

        nWin = TRFs.shape[2]
        assert nWin == self.nWin
        # (nBasis+1, outDim, inDim)
        coefs = np.zeros(self.coefs.shape)
        for i in range(self.outDim):
            for j in range(self.inDim):
                t_trf = TRFs[i,j,:].cpu().numpy()
                # (nBasis, nWin)
                t_gauss = gaussResps[:, i, j, :] 
                t_coef = solve_coef(
                    t_gauss,
                    t_trf
                )
                # print(coefs[:, i, j].shape, t_coef.shape)
                coefs[:, i, j] = t_coef
        
        with torch.no_grad():
            self.coefs[:,:,:] = torch.from_numpy(coefs)
            # (nBatch, outDim, inDim, nWin, nSeq)
            torchTRFs = self.vec_gauss_sum(
                self.time_embedding_ext,
            ).cpu().numpy()[0, ..., 0]
            for j in range(self.outDim):
                for i in range(self.inDim):
                    curFTRF = torchTRFs[j, i,:]
                    TRF = TRFs[j, i, :]
                    # print(pearsonr(curFTRF, TRF))
                    assert np.around(pearsonr(curFTRF, TRF)[0]) >= 0.99

    def vis(self, fs = None):
        if plt is None:
            raise ValueError('matplotlib should be installed')
        with torch.no_grad():
            FTRFs = self.vec_gauss_sum(
                self.time_embedding_ext,
            ).cpu()[0, ..., 0]
        nInChan = self.inDim
        nOutChan = self.outDim
        fig, axs = plt.subplots(2)
        fig.suptitle('top: original TRF, bottom: reconstructed TRF')
        if fs is None:
            timelag = self.timelag_idx_ext
        else:
            timelag = self.timelag_idx_ext.numpy() / fs
        for j in range(nOutChan):
            for i in range(nInChan):
                TRF = self.TRFs[j,i,:].cpu()
                FTRF = FTRFs[j,i,:].cpu()
                # print(pearsonr(FTRF, TRF)[0])
                axs[0].plot(timelag, TRF)
                # if j == 0:
                axs[1].plot(timelag, FTRF)
        return fig

    def disable_grad_weights(self):
        self.coefs.requires_grad_(False)
        self.coefs.grad = None
        self.sigma.requires_grad_(False)
        self.sigma.grad = None
            
    def enable_grad_weights(self):
        self.requires_grad_(True)
        self.coefs.grad = torch.zeros_like(
            self.coefs
        )
        self.sigma.grad = torch.zeros_like(
            self.sigma
        )



class FourierBasisTRF(FuncBasisTRF):
    
    def __init__(
        self,
        nInChan,
        nOutChan,
        tmin_idx,
        tmax_idx,
        nBasis,
        timeshiftLimit_idx,
        device = 'cpu',
        if_fit_coefs = False
    ):
        #TRFs the TRF for some channels
        super().__init__(nInChan, nOutChan, tmin_idx, tmax_idx, timeshiftLimit_idx, device)
        # self.nBasis = nBasis
        # self.nInChan = nInChan
        # self.nOutChan = nOutChan
        # self.nWin = nWin
        coefs = torch.empty((nOutChan, nInChan, nBasis),device=device)
        if if_fit_coefs:
            torch.nn.init.kaiming_uniform_(coefs, a=math.sqrt(5))
            self.coefs = torch.nn.Parameter(coefs)
        else:
            self.register_buffer('coefs', coefs)
        self.T = self.nWin - 1
        self.device = device
        maxN = nBasis // 2
        self.seqN = torch.arange(1,maxN+1,device = self.device)
        # self.saveMem = False #expr for saving memory usage

    @property
    def nBasis(self):
        return self.coefs.shape[2]

    def fitTRFs(self,TRFs):
        '''
        TRFs is the numpy array of mtrf weights
        Shape: [nInDim, nLags, nOutput]
        '''

        TRFs = torch.from_numpy(TRFs)
        TRFs = TRFs.permute(2, 0, 1)
        self.TRFs[:,:,:] = TRFs.to(self.device)[:,:,:]
        fd_basis_s = []
        # grid_points = list(range(self.nWin))
        grid_points = self.time_embedding_ext.squeeze().cpu().numpy()
        for j in range(self.outDim):
            for i in range(self.inDim):
                TRF = TRFs[j, i, :]
                fd = skfda.FDataGrid(
                    data_matrix=TRF,
                    grid_points=grid_points,
                )
                basis = skfda.representation.basis.Fourier(n_basis = self.nBasis)
                fd_basis = fd.to_basis(basis)
                coef = fd_basis.coefficients[0]
                self.coefs[j, i, :] = torch.from_numpy(coef).to(self.device)
                
                T = fd_basis.basis.period
                assert T == self.T
                fd_basis_s.append(fd_basis)
                
        out = self.vec_fourier_sum(
            self.nBasis,
            self.T,
            self.time_embedding_ext,
            self.coefs
        )[0, ..., 0]
        for j in range(self.outDim):
            for i in range(self.inDim):
                fd_basis = fd_basis_s[j*self.inDim + i]
                temp = fd_basis(grid_points).squeeze() #np.arange(0,self.nWin)
                curFTRF = out[j, i,:].cpu().numpy()
                TRF = TRFs[j, i,:]
                assert np.around(pearsonr(TRF, temp)[0]) >= 0.99
                try:
                    assert np.allclose(curFTRF,temp,atol = 1e-6)
                except:
                    print(TRF, curFTRF,temp)
                    raise 
                # print(i,j,pearsonr(TRF, curFTRF))
                
    
    def phi0(self,T):
        return 1 / ((2 ** 0.5) * ((T/2) ** 0.5))

    def phi2n_1(self,n,T,t):
        #n: (maxN)
        #t: (nBatch, 1, 1, nWin, nSeq, 1)

        #(nBatch, 1, 1, nWin, nSeq, maxN)
        t_input = 2 * torch.pi * t * n / T
        #(nBatch, 1, 1, nSeq, maxN, nWin)
        t_input = t_input.permute(0, 1, 2, 4, 5, 3)
        signal = torch.sin(t_input) / (T/2)**0.5
        return signal.permute(0, 1, 2, 5, 3, 4)
    
    def phi2n(self,n,T,t):
        #n: (maxN)
        #t: (nBatch, 1, 1, nWin, nSeq, 1)
        #(nBatch, 1, 1, nWin, nSeq, maxN)
        t_input = 2 * torch.pi * t * n / T
        #(nBatch, 1, 1, nSeq, maxN, nWin)
        t_input = t_input.permute(0, 1, 2, 4, 5, 3)
        signal = torch.cos(t_input) / (T/2)**0.5
        return signal.permute(0, 1, 2, 5, 3, 4)
    
    def vec_sum(self, x):
        return self.vec_fourier_sum(self.nBasis, self.T, x, self.coefs)
    
    def vec_fourier_sum(self,nBasis, T, t,coefs):
        #coefs: (nOutChan, nInChan, nBasis)
        #t: (nBatch, 1, 1, nWin, nSeq)
        #   if tChan of t is just 1, which means we share
        #   the same time-axis transformation for all channels
        #return: (nBatch, outDim, inDim, nWin, nSeq)

        #(nBatch, 1, 1, nWin, nSeq, 1)
        t = t[..., None]
        # print(t.shape)
        const0 = self.phi0(T)
        maxN = nBasis // 2
        # (maxN)
        seqN = self.seqN
        # (nBatch, 1, 1, nWin, nSeq, maxN)
        constSin = self.phi2n_1(seqN, T, t) 
        constCos = self.phi2n(seqN, T, t)

        # (nBatch, 1, 1, nWin, nSeq, 2 * maxN)
        constN = torch.stack(
            [constSin,constCos],
            axis = -1
        ).reshape(*constSin.shape[:5], 2*maxN)
        # print(const0,[i.shape for i in [constN, coefs]])

        nBatch, _, _, nWin, nSeq, nBasis =  constN.shape
        nOutChan, nInChan, nBasis = coefs.shape

        #(nOutChan, nInChan, 1, 1, nBasis)
        coefs = coefs[:, :, None, None, :]
        nBasis = nBasis
        # print(constN.shape, coefs.shape)
        '''
        #expr for saving memory usage
        memAvai,_ = torch.cuda.mem_get_info()
        nMemReq = nBatch * nSeq * nInChan * nOutChan * nBasis * nWin * 4 # 4 indicates 4 bytes
        # print(torch.cuda.memory_allocated()/1024/1024)
        if nMemReq > memAvai * 0.9 or self.saveMem:
            out = const0 * coefs[...,0] #(nOutChan, nInChan, 1, 1)
            for nB in range(2 * maxN):
                out = out + constN[...,nB] * coefs[...,1+nB]
        else:
            # (nbatch, nOutChan, nInChan, nWin, nSeq, nBasis)
            out =  const0 * coefs[...,0] + (constN * coefs[...,1:]).sum(-1)
        '''   
        out =  const0 * coefs[...,0] + (constN * coefs[...,1:]).sum(-1)
        # print(torch.cuda.memory_allocated()/1024/1024)
        # (nBatch, outDim, inDim, nWin, nSeq)
        return out
    
    def forward(self,a, b, c):
        # a,b,c in most strict case (nBatch, 1, 1, 1, nSeq)
        # loosly: a,b,c can be (nBatch, nOut, nIn, nWin, nSeq)

        #self.time_embedding #(1, 1, 1, nWin, 1) 
        
        # x: (nBatch, 1, 1, nWin, nSeq) 
        nSeq = self.time_embedding
        x = c * (nSeq - b)
        # x = self.corrected_time_embedding(x)
        #(nBatch, outDim, inDim, nWin, nSeq)
        # nonLinTRFs = aSeq * self.basisTRF( cSeq * ( nSeq -  bSeq) ) 

        # return: 
        coefs = self.coefs
        out = a * self.vec_fourier_sum(self.nBasis,self.T,x,coefs)
        return out
        
    def vis(self ,fs = None):
        if fs is None:
            timelag = self.timelag_idx_ext
        else:
            timelag = self.timelag_idx_ext.numpy() / fs
        if plt is None:
            raise ValueError('matplotlib should be installed')
        with torch.no_grad():
            FTRFs = self.vec_fourier_sum(
                self.nBasis,
                self.T,
                self.time_embedding_ext,
                self.coefs
            )[0, ..., 0]
        nInChan = self.inDim
        nOutChan = self.outDim
        fig, axs = plt.subplots(2)
        fig.suptitle('top: original TRF, bottom: reconstructed TRF')
        for j in range(nOutChan):
            for i in range(nInChan):
                TRF = self.TRFs[j,i,:].cpu()
                FTRF = FTRFs[j,i,:].cpu()
                axs[0].plot(timelag, TRF)
                axs[1].plot(timelag, FTRF)
        return fig

basisTRFNameMap = {
    'gauss': GaussianBasisTRF,
    'fourier': FourierBasisTRF
}
