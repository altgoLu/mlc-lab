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
            y=torch.matmul(w[k],t).reshape(b,n)
        return y

def schedule(name,sch,block,dims,axes):
    # 由 bridge.py 逐个调用。dims 给出循环范围，axes 中 S 为空间轴，R 为归约轴。
    # 接管并完成 GPU 调度后返回 True，其余返回 False。
    return False
