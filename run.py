"""从学生目录执行 python run.py --case 0 --mode cpu"""
import argparse, time, json
import numpy as np
import torch
from bridge import lower, schedule_graph, build, runner

SHAPES=[(1,4),(8,64),(128,64),(16,512),(127,256)]

def inputs(shape,seed):
    b,n=shape
    if n<2 or n&(n-1):raise ValueError('N 必须是大于 1 的 2 的幂')
    g=torch.Generator().manual_seed(seed)
    x=2*torch.rand((b,n),generator=g)-1
    w=(2*torch.rand((n.bit_length()-1,2,2),generator=g)-1)*0.75
    return x,w

def reference(xs):
    x,w=[v.detach().cpu().numpy().astype('float64') for v in xs]
    n=x.shape[1]
    coeff=np.ones((n,n))
    for k,table in enumerate(w):
        bits=(np.arange(n)//(2**k))%2
        coeff*=table[bits[:,None],bits[None,:]]
    return x@coeff.T

def errors(y,ref):
    if isinstance(y,torch.Tensor): y=y.detach().cpu().numpy()
    elif hasattr(y,'numpy'):y=y.numpy()
    y=np.asarray(y)
    if y.shape!=ref.shape or y.dtype!=np.float32 or not np.isfinite(y).all():
        raise ValueError('输出形状、dtype 或有限性不正确')
    delta=np.abs(y-ref)
    return dict(ok=bool(np.all(delta<=1e-4+1e-4*np.abs(ref))),
                max_abs=float(delta.max()),rmse=float(np.sqrt((delta**2).mean())))

def compare(jobs,ref,repeat=10):
    times={key:[] for key in jobs}
    for key,(fn,sync) in jobs.items():
        result=errors(fn(),ref)
        print(key,result)
        if not result['ok']:raise ValueError('未通过精度检查，停止计时')
        for _ in range(5):fn()
        sync()
    names=list(jobs)
    for i in range(9):
        for key in names[i%len(names):]+names[:i%len(names)]:
            fn,sync=jobs[key]
            sync()
            start=time.perf_counter_ns()
            for _ in range(repeat):fn()
            sync()
            times[key].append((time.perf_counter_ns()-start)/repeat/1000)
    for key,ts in times.items():
        b='torch_plain' if key.startswith('torch') else 'tvm_base'
        p25,mid,p75=np.percentile(ts,[25,50,75])
        print(json.dumps(dict(version=key,median_us=float(mid),iqr_us=float(p75-p25),
               speedup=float(np.median(times[b])/mid),rounds_us=ts)))

def experiment(sol,shape,mode,arch,seed=2026,repeat=10):
    xs=inputs(shape,seed)
    print(shape,mode,arch,seed,flush=True)
    fast=sol.Fast().eval()
    mod=lower(fast,xs)
    if mode=='ir':
        print(mod.script())
        print(schedule_graph(mod,sol.schedule,True).script())
        return
    if mode=='compile':
        scheduled=schedule_graph(mod,sol.schedule,True)
        build(mod,arch)
        build(scheduled,arch)
        print('CUDA compile OK',flush=True)
        return
    plain=sol.Plain().eval()
    ref=reference(xs)
    gpu=mode=='gpu'
    if gpu:
        if not torch.cuda.is_available():raise RuntimeError('GPU 计时需要 CUDA 版 PyTorch')
        device=torch.device('cuda:0')
        cap=torch.cuda.get_device_capability(0)
        if arch!='sm_'+str(cap[0])+str(cap[1]): raise ValueError('请传入与 GPU 一致的 --arch')
        print(torch.cuda.get_device_name(0))
        xs=tuple(x.to(device) for x in xs)
        plain.to(device);fast.to(device)
    sync=(lambda:torch.cuda.synchronize(0)) if gpu else (lambda:None)
    jobs={'torch_plain':(lambda:plain(*xs),sync),'torch_fast':(lambda:fast(*xs),sync)}
    jobs['tvm_base']=runner(build(mod,arch if gpu else None),xs,gpu)
    if gpu:
        schmod=schedule_graph(mod,sol.schedule,True)
        jobs['tvm_user']=runner(build(schmod,arch),xs,True)
    with torch.no_grad():
        compare(jobs,ref,repeat)

if __name__=='__main__':
    import task, tvm
    p=argparse.ArgumentParser()
    p.add_argument('--case',type=int,choices=range(5),default=0)
    p.add_argument('--shape',type=int,nargs='+',help='覆盖 case，按题面表头次序给尺寸')
    p.add_argument('--mode',choices=['ir','cpu','compile','gpu'],default='cpu')
    p.add_argument('--arch',choices=['sm_80','sm_86','sm_89'],default='sm_86')
    p.add_argument('--seed',type=int,default=2026)
    p.add_argument('--repeat',type=int,default=10)
    args=p.parse_args()
    if args.repeat<1:p.error('repeat 必须为正数')
    print(torch.__version__,tvm.__version__,torch.get_num_threads())
    shape=tuple(args.shape or SHAPES[args.case])
    if len(shape)!=len(SHAPES[0]) or min(shape)<1:p.error('尺寸数量不符或非正')
    experiment(task,shape,args.mode,args.arch,args.seed,args.repeat)
