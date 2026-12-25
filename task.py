import torch

class Plain(torch.nn.Module):
    def forward(self,x,w):
        n=x.shape[1]
        l=w.shape[0]
        idx=torch.arange(n,device=x.device)
        c=torch.ones((n,n),dtype=x.dtype,device=x.device)
        for k in range(l):
            bits=(idx>>k)&1
            c=c*w[k][bits.unsqueeze(1),bits.unsqueeze(0)]
        return x@c.T

class Fast(torch.nn.Module):
    def forward(self,x,w):
        b,n=x.shape
        l=w.shape[0]
        y=x
        for k in range(l):
            step=1<<k
            t=y.reshape(b,n//(2*step),2,step)
            t0=t[:,:,0:1,:]
            t1=t[:,:,1:2,:]
            w00=w[k:k+1,0:1,0:1].unsqueeze(-1)
            w01=w[k:k+1,0:1,1:2].unsqueeze(-1)
            w10=w[k:k+1,1:2,0:1].unsqueeze(-1)
            w11=w[k:k+1,1:2,1:2].unsqueeze(-1)
            o0=w00*t0+w01*t1
            o1=w10*t0+w11*t1
            y=torch.cat((o0,o1),dim=2).reshape(b,n)
        return y

def schedule(name,sch,block,dims,axes):
    # 由 bridge.py 逐个调用。dims 给出循环范围，axes 中 S 为空间轴，R 为归约轴。
    # 接管并完成 GPU 调度后返回 True，其余返回 False。
    return False
