import torch

class Plain(torch.nn.Module):
    def forward(self,x,w):
        # 按伪代码直接实现
        raise NotImplementedError

class Fast(torch.nn.Module):
    def forward(self,x,w):
        # 用数学等价变换完成算法优化
        raise NotImplementedError

def schedule(name,sch,block,dims,axes):
    # 由 bridge.py 逐个调用。dims 给出循环范围，axes 中 S 为空间轴，R 为归约轴。
    # 接管并完成 GPU 调度后返回 True，其余返回 False。
    return False
