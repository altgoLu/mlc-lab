"""PyTorch 2.8 -> TVM 0.26，静态 FP32、无参、单输出的课程子集。"""
import tvm
import torch
from tvm import relax, tirx, s_tir
from tvm.relax.frontend.torch import from_exported_program

def lower(net, xs):
    net.eval()
    ep = torch.export.export(net, tuple(x.contiguous() for x in xs))
    mod = from_exported_program(ep,keep_params_as_input=False,unwrap_unit_return_tuple=True)
    return relax.transform.LegalizeOps()(mod)

def schedule_graph(mod, callback, verbose=False):
    """callback(name, sch, block, extents, axes) 返回 True 表示接管此函数。"""
    result = tvm.IRModule(mod.functions, attrs=mod.attrs)
    for gv,func in list(mod.functions_items()):
        if not isinstance(func,tirx.PrimFunc):
            continue
        sch=s_tir.Schedule(tvm.IRModule({"main":func}))
        blocks=sch.get_child_blocks(sch.get_sblock("root"))
        if len(blocks)!=1:
            if verbose: print(gv.name_hint,"多块，使用默认调度")
            continue
        block=blocks[0]
        loops=sch.get_loops(block)
        dims=tuple(int(sch.get(i).extent) for i in loops)
        axes=''.join('S' if int(iv.iter_type)==0 else 'R' for iv in sch.get(block).iter_vars)
        if verbose: print(gv.name_hint,sch.get(block).name_hint,dims,axes)
        if callback(gv.name_hint,sch,block,dims,axes):
            result[gv]=sch.mod["main"].with_attr("tirx.is_scheduled",1)
    return result

def build(mod, arch=None):
    target=tvm.target.Target({"kind":"cuda","arch":arch}) if arch else tvm.target.Target("llvm")
    if not arch:
        return relax.build(mod,target=target)
    from tvm.relax.backend.cuda import pipeline
    # 各个独立 PrimFunc 边界固定，学生未接管的函数由 DLight 调度。
    from tvm.s_tir import dlight as dl
    fallback=dl.ApplyDefaultSchedule(dl.gpu.Matmul(),dl.gpu.GEMV(),dl.gpu.Reduction(),
                                     dl.gpu.GeneralReduction(),dl.gpu.Fallback())
    seq=tvm.transform.Sequential([fallback]+pipeline.dataflow_lower_passes(target)+pipeline.finalize_passes(target))
    with target:
        return relax.build(mod,target=target,relax_pipeline=seq)

def runner(exe,xs,gpu=False):
    dev=tvm.cuda(0) if gpu else tvm.cpu()
    vm=relax.VirtualMachine(exe,dev)
    args=[tvm.runtime.tensor(x.detach().cpu().contiguous().numpy(),device=dev) for x in xs]
    return lambda:vm["main"](*args),dev.sync
