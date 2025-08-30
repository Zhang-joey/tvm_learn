# MLC goal

    最小化依赖
    *** 利用硬件自身加速特性 ***
    通用优化
        减小内存使用
        多节点优化

# 2_TIR

## prime_func 原函数

    仅由一个简单计算操作组成
    可以用多种形式表示
        不同框架之间
        同一框架内不同计算方式

### 张量程序抽象(可以进行一系列变换)

    import tvm
    from tvm.script import tir as T
    @tvm.script.ir_module
    class my_module:
        @T.prim_func
        def main(A: T.Buffer(128, "float32"), B: T.Buffer(128, "float32"), C: T.Buffer(128, "float32")):
            T.func_attr({"globle_symbol":"main", "tir.noalias" : True})
            for i in range(128):
                with T.block("C"):
                    vi = T.axis.spatial(128, i) 
                    C[vi] = A[vi] + B[vi]

### vi表示对于i变量的所有遍历都是独立的

### 

### 张量程序变换

# module : tvm.ir.IRModule

    sch = tvm.tir.Schedule(module)
    block_c = sch.get_block("compute", func_name = "mm_relu") # 一个IRModule内可能包含多个prim_func, 指定func_name
    i, = sch.get_loops(block_c)
    i0, i1 = sch.split(i, factors=[None, 4]) # 将i变量分割成两个变量

# 查看变换后的张量程序

    print(sch.mod["main"].script())
    
    sch.reorder(i1, i0) # 调整循环顺序为i1, i0
    sch.parallel(i0) # 并行化i0  

### 

### 张量程序build

# IRModule:只用于变换

# rt_module可以用于执行

    rt_module = tvm.build(sch.mod, target="llvm") # 编译为llvm代码
    func = rt_module["main"] # 获取主函数, func : tvm.runtime.packed_func.PackedFunc, 可执行函数
    
    a = tvm.nd.array(np.arange(128, dtype = "float32")) # 创建ndarray
    b = tvm.nd.array(np.arange(128, dtype = "float32"))
    c = tvm.nd.array(np.empty(128, dtype = "float32")) # 创建输出ndarray
    func(a, b, c) # 执行函数

### 

# 3_TIR_practice

### block/block axis: 用于张量程序优化

### spacial维度,之间相互独立,可以任意改变顺序,

### reduce维度,不会出现在输出维度

    vi = T.axis.spatial(128, i)
    vj = T.axis.spatial(128, j)
    vk = T.axis.reduce(128, k)

# 等价于

    vi, vj, vk = T.axis.remap("SSR", [i, j, k])

### T.func_attr( {"globle_symbol":"mm_relu", "tir.noalias" : True})

    globle_symbol: 最后生成代码函数名 sch.mod['xxx'], MYModule["mm_relu"]
    tir.noalias: 禁止内存指针,减少内存使用,对优化友好

### 一个IRModule内可以包含多个prim_func

    @tvm.script.ir_module
    class MYModule:
        @T.prim_func
        def mm():
            ...
    
        @T.prim_func
        def relu():
            ...

### 算子融合

    sch.reverse_compute_at(block_C, j0)

### T.init scrpt中与求和累加(reduce dim)放在一起, 实际操作中初始化是分离的

# 手动分离

    sch.decompose_reduction(block_Y, k) # 与分离reduce维度

### 时间估计测试

    f_timer_after = rt_mod_after.time_evaluator("mm_relu", tvm.cpu())

## 创建/生成TensorIR

### 1. 手写TVMScript

### 2. tensor expression

/
    from tvm import te
    A = te.placeholder((128, 128), dtype = "float32", name = "A")
    B = te.placeholder((128, 128), dtype = "float32", name = "B")
    k = te.reduce_axis((0, 128), "k")
    Y = te.compute((128, 128), lambda i, j: te.sum(A[i, k]*B[k, j], axis=k), name = "Y")
    C = te.compute((128, 128), lambda i, j: te.max(Y[i, j], 0), name = "C")

    te_func = te.create_prim_func([A, B, C]).with_attr({"globle_symbol": "mm_relu", "tir.noalias": T.bool(True)})
    ModuleFromTE = tvm.IRModule({"mm_relu": te_func})

### 

# 4_E2E_model

## tir输入输出自动匹配： T.handel + T.match_buffer

    @T.prim_func
    def linear0(x: T.handle,
                w: T.handle,
                b: T.handle,
                z: T.handle):
        m, n, k = T.int64(), T.int64(), T.int64()
        X = T.match_buffer(x, (1, m), "float32")
        W = T.match_buffer(w, (n, m), "float32")
        B = T.match_buffer(b, (n, ), "float32")
        Z = T.match_buffer(z, (1, n), "float32")
        Y = T.alloc_buffer((1, n), "float32")

## relax: 高层模块, 将多个tir组合起来(计算图)

    from tvm.script import relax as R
    @R.function
    def main(x: R.Tensor((1, "m"), "float32"),
             w0: R.Tensor(("n", "m"), "float32"),
             b0: R.Tensor(("n", ), "float32"),
             w1: R.Tensor(("k", "n"), "float32"),
             b1: R.Tensor(("k", ), "float32")):
        m, n, k = T.int64(), T.int64(), T.int64()
    
    # call_tir
    cls = MyModule
    with R.dataflow():
        lv0 = R.call_tir(cls.linear0, (x, w0, b0), R.Tensor((1, n), "float32"))
        lv1 = R.call_tir(cls.relu0, (lv0, ), R.Tensor((1, n), "float32"))
        out = R.call_tir(cls.linear0, (lv1, w1, b1), R.Tensor((1, k), "float32"))
        R.output(out)
    
    # call_dps_packed
    with R.dataflow():
        lv0 = R.call_dps_packed("linear0", (x, w0, b0), R.Tensor((1, n), "float32"))
        lv1 = R.call_dps_packed("relu0", (lv0, ), R.Tensor((1, n), "float32"))
        out = R.call_dps_packed("linear0", (lv1, w1, b1), R.Tensor((1, k), "float32"))
        R.output(out)
    return out

## R.call_tir / R.call_dps_packed(计算点节点): 算子 + 输入 + 输出

### 包含: 输出的内存分配 + 调用tir(destination passing), 更加符合计算图的构造

### 计算图要求: pure, without side effects, 只对输出做写操作, 便于计算图优化

### 

## with R.dataflow: 计算图子图, 非pure操作将整个计算图分为多个子图

### 

## relax module build: 生成一个供Relax VM使用的可执行文件

    from tvm import relax
    ex = relax.build(MyModule, target = "llvm")
    type(ex) # tvm.relax.vm_build.VMExecutable
    
    vm = relax.VirtualMachine(ex, tvm.cpu())
    output = vm["main"](data_nd, w0_nd, b0_nd, w1_nd, b1_nd)

## relax调用外部执行库(也可以与tir混合使用)

    lv0 = R.call_dps_packed("env.linear", (x, w0, b0), R.Tensor((1, n), "float32"))

# env需要注册

## 注册运行时: from_dlpack, 不同框架间的张量可以共享内存

    @tvm.register_func("env.linear", override=True)
    def torch_linear(x: tvm.nd.NDArray,
                     w: tvm.nd.NDArray,
                     b: tvm.nd.NDArray,
                     out: tvm.nd.NDArray):
        x_torch = torch.from_dlpack(x)
        w_torch = torch.from_dlpack(w)
        b_torch = torch.from_dlpack(b)
        out_torch = torch.from_dlpack(out)
        torch.mm(x_torch, w_torch.T, out=out_torch)
        torch.add(out_torch, b_torch, out=out_torch)
    
    @tvm.register_func("env.relu", override=True)
    def lnumpy_relu(x: tvm.nd.NDArray,
                    out: tvm.nd.NDArray):
        x_torch = torch.from_dlpack(x)
        out_torch = torch.from_dlpack(out)
        torch.maximum(x_torch, torch.Tensor([0.0]), out=out_torch)

## 将参数绑定到relax module

    nd_params = {"w0": w0_nd, "b0": b0_nd, "w1": w1_nd, "b1": b1_nd}
    MyModuleWithParams = relax.transform.BindParams("main", nd_params)(MyModuleWithExternCall)
    
    @I.ir_module
    class Module:
        @R.function
        def main(x: R.Tensor((1, 784), dtype="float32")) -> R.Tensor((1, 10), dtype="float32"):

### main简化为了只有1个参数

# 5_auto_program_opt

# 转换trace

    def schedule_mm(sch: tvm.tir.Schedule, jfactor = 4):
        block_C = sch.get_block("C", func_name="main")
        i, j, k = sch.get_loops(block = block_C)
        j0, j1 = sch.split(loop = j, factors = [None, jfactor])
        sch.reorder(i, j0, k, j1)
        sch.decompose_reduction(block_C, k)
        return sch

## print(sch.trace)

    # from tvm import tir
    def apply_trace(sch: tir.Schedule) -> None:
      b0 = sch.get_block(name="C", func_name="main")
      l1, l2, l3 = sch.get_loops(block=b0)
      l4, l5 = sch.split(loop=l2, factors=[None, 4], preserve_unit_iters=True, disable_predication=False)
      sch.reorder(l1, l4, l3, l5)
      b6 = sch.decompose_reduction(block=b0, loop=l3)

### 

# 随机变换采样

    def stochastic_schedule(sch : tvm.tir.Schedule):
        block_C = sch.get_block(name="C", func_name="main")
        i, j, k = sch.get_loops(block_C)
        j_factors = sch.sample_perfect_tile(loop = j, n = 2)
        j_0, j_1 = sch.split(loop = j, factors=j_factors)
        sch.reorder(i, j_0, k, j_1)
        sch.decompose_reduction(block_C, k)
        return sch

### print(sch.trace)

    # from tvm import tir
    def apply_trace(sch: tir.Schedule) -> None:
      b0 = sch.get_block(name="C", func_name="main")
      l1, l2, l3 = sch.get_loops(block=b0)
      v4, v5 = sch.sample_perfect_tile(loop=l2, n=2, max_innermost_factor=16, decision=[64, 2])
      l6, l7 = sch.split(loop=l2, factors=[v4, v5], preserve_unit_iters=True, disable_predication=False)
      sch.reorder(l1, l6, l3, l7)
      b8 = sch.decompose_reduction(block=b0, loop=l3)

### n: 分割数

### decision: 本次采样数值

### max_innermost_factor: 最大内层循环因子

### tpye(j_factors[0]): tvm.tir.expr.Var 符号变量而不是整数

# 随机采样实例

    def random_search(mod: tvm.ir.module.IRModule, num_trials = 5):
        best_result = None
        best_sch = None
    
        for i in range(num_trials):
            sch = stochastic_schedule(tvm.tir.Schedule(mod))
            lib = tvm.build(sch.mod, target="llvm")
            f_timer = lib.time_evaluator("main", tvm.cpu())
            result = f_timer(a_nd, b_nd, c_nd).mean
    
            print(f"Attempt {i}, time cost {result*1000: .3f}")
            print(sch.trace, '\n')
            if best_result is None or best_result > result:
                best_result = result
                best_sch = sch
        return best_sch
    
    best_sch = random_search(MYModule)

# 实际搜索优化 meta_schedule

## 提取程序特征 + cost model

### 指定搜索空间(这里使用随机采样)

    from tvm import meta_schedule as ms
    
    database = ms.tune_tir(
        mod = MYModule,
        target = "llvm --num-cores=1",
        max_trials_global = 64,
        num_trials_per_iter = 64,
        space = ms.space_generator.ScheduleFn(stochastic_schedule),
        work_dir = "./tune_tmp",
    )
    
    sch_tuned = ms.tir_integration.compile_tir(database, MYModule, "llvm --num-cores=1")

### 遗传算法,使用xgboost完成

    print(sch_tuned.trace)
    
    # from tvm import tir
    def apply_trace(sch: tir.Schedule) -> None:
      b0 = sch.get_block(name="C", func_name="main")
      l1, l2, l3 = sch.get_loops(block=b0)
      v4, v5 = sch.sample_perfect_tile(loop=l2, n=2, max_innermost_factor=16, decision=[8, 16])
      l6, l7 = sch.split(loop=l2, factors=[v4, v5], preserve_unit_iters=True, disable_predication=False)
      sch.reorder(l1, l6, l3, l7)
      b8 = sch.decompose_reduction(block=b0, loop=l3)
      sch.enter_postproc()

### 不指定搜索空间,删去space参数

    database = ms.tune_tir(
    mod = MYModule,
    target = "llvm --num-cores=1",
    max_trials_global = 64,
    num_trials_per_iter = 64,
    space = ms.space_generator.ScheduleFn(stochastic_schedule),
    work_dir = "./tune_tmp"
    )
    
    # from tvm import tir
    def apply_trace(sch: tir.Schedule) -> None:
      b0 = sch.get_block(name="C", func_name="main")
      b1 = sch.get_block(name="root", func_name="main")
      sch.annotate(block_or_loop=b0, ann_key="meta_schedule.tiling_structure", ann_val="SSRSRS")
    
    多重拆分循环
      l2, l3, l4 = sch.get_loops(block=b0)
      v5, v6, v7, v8 = sch.sample_perfect_tile(loop=l2, n=4, max_innermost_factor=64, decision=[4, 32, 1, 1])
      l9, l10, l11, l12 = sch.split(loop=l2, factors=[v5, v6, v7, v8], preserve_unit_iters=True, disable_predication=False)
      v13, v14, v15, v16 = sch.sample_perfect_tile(loop=l3, n=4, max_innermost_factor=64, decision=[1, 4, 1, 32])
      l17, l18, l19, l20 = sch.split(loop=l3, factors=[v13, v14, v15, v16], preserve_unit_iters=True, disable_predication=False)
      v21, v22 = sch.sample_perfect_tile(loop=l4, n=2, max_innermost_factor=64, decision=[32, 4])
      l23, l24 = sch.split(loop=l4, factors=[v21, v22], preserve_unit_iters=True, disable_predication=False)
      sch.reorder(l9, l17, l10, l18, l23, l11, l19, l24, l12, l20)
      sch.annotate(block_or_loop=b1, ann_key="meta_schedule.parallel", ann_val=16)
      sch.annotate(block_or_loop=b1, ann_key="meta_schedule.vectorize", ann_val=64)
      v25 = sch.sample_categorical(candidates=[0, 16, 64, 512], probs=[0.25, 0.25, 0.25, 0.25], decision=2)
      sch.annotate(block_or_loop=b1, ann_key="meta_schedule.unroll_explicit", ann_val=v25)
      sch.enter_postproc()
      b26 = sch.get_block(name="root", func_name="main")
    并行, 向量化, 循环展开
      sch.unannotate(block_or_loop=b26, ann_key="meta_schedule.parallel")
      sch.unannotate(block_or_loop=b26, ann_key="meta_schedule.vectorize")
      sch.unannotate(block_or_loop=b26, ann_key="meta_schedule.unroll_explicit")
      b27, = sch.get_child_blocks(b26)
      l28, l29, l30, l31, l32, l33, l34, l35, l36, l37 = sch.get_loops(block=b27)
      l38 = sch.fuse(l28, l29, l30, preserve_unit_iters=True)
      sch.parallel(loop=l38)
      l39 = sch.fuse(l37, preserve_unit_iters=True)
    
      sch.vectorize(loop=l39)
      sch.annotate(block_or_loop=l38, ann_key="pragma_auto_unroll_max_step", ann_val=64)
      sch.annotate(block_or_loop=l38, ann_key="pragma_unroll_explicit", ann_val=1)
      b40 = sch.get_block(name="C", func_name="main")
      l41, l42, l43, l44, l45, l46, l47, l48 = sch.get_loops(block=b40)
      b49 = sch.decompose_reduction(block=b40, loop=l43)

### scipt()

### annotations: 用于后续代码生成

### pragma_auto_unroll_max_step: 自动展开循环的最大步数, pragma_unroll_explicit: 显式展开循环

    # from tvm.script import ir as I
    # from tvm.script import tir as T
    @I.ir_module
    class Module:
        @T.prim_func
        def main(A: T.Buffer((128, 128), "float32"), B: T.Buffer((128, 128), "float32"), C: T.Buffer((128, 128), "float32")):
            T.func_attr({"globle_symbol": "main", "tir.noalias": T.bool(True)})
            # with T.block("root"):
            for i_0_j_0_i_1_fused in T.parallel(128, annotations={"pragma_auto_unroll_max_step": 64, "pragma_unroll_explicit": 1}):
                for j_1 in range(4):
                    for i_2_init, j_2_init, i_3_init in T.grid(1, 1, 1):
                        for j_3_fused_init in T.vectorized(32):
                            with T.block("C_init"):
                                vi = T.axis.spatial(128, i_0_j_0_i_1_fused + i_2_init + i_3_init)
                                vj = T.axis.spatial(128, j_1 * 32 + j_2_init * 32 + j_3_fused_init)
                                T.reads()
                                T.writes(C[vi, vj])
                                T.block_attr({"meta_schedule.tiling_structure": "SSRSRS"})
                                C[vi, vj] = T.float32(0.0)
                    for k_0, i_2, j_2, k_1, i_3 in T.grid(32, 1, 1, 4, 1):
                        for j_3_fused in T.vectorized(32):
                            with T.block("C_update"):
                                vi = T.axis.spatial(128, i_0_j_0_i_1_fused + i_2 + i_3)
                                vj = T.axis.spatial(128, j_1 * 32 + j_2 * 32 + j_3_fused)
                                vk = T.axis.reduce(128, k_0 * 4 + k_1)
                                T.reads(C[vi, vj], A[vi, vk], B[vk, vj])
                                T.writes(C[vi, vj])
                                T.block_attr({"meta_schedule.tiling_structure": "SSRSRS"})
                                C[vi, vj] = C[vi, vj] + A[vi, vk] * B[vk, vj]

### 端到端搜索

    with R.dataflow():
        lv0 = R.call_tir(cls.linear0, (x, w0, b0), R.Tensor((1, 128), "float32"))
        lv1 = R.call_dps_packed("env.relu", (lv0, ), R.Tensor((1, n), "float32"))
        out = R.call_tir(cls.linear1, (lv1, w1, b1), R.Tensor((1, 10), "float32"))
        R.output(out)

### 分别对linear0, linear1优化

    database = ms.tune_tir(
        mod=MyModuleWithParams,
        target="llvm --num-cores=1",
        max_trials_global=64,
        num_trials_per_iter=32,
        work_dir="./tune_tmp")
    
    sch_linear0 = ms.tir_integration.compile_tir(database, MyModuleWithParams["linear0"], "llvm --num-cores=1")
    sch_linear1 = ms.tir_integration.compile_tir(database, MyModuleWithParams["linear1"], "llvm --num-cores=1")
    
    MyModuleWithParams_opt = relax.transform.BindParams("main", nd_params)(MyModule)
    new_linear0 = sch_linear0.mod["main"].with_attr("global_symbol", "linear0")
    gv = MyModuleWithParams_opt.get_global_var("linear0")
    MyModuleWithParams_opt.update_func(gv, new_linear0)
    
    new_linear1 = sch_linear1.mod["main"].with_attr("global_symbol", "linear1")
    gv = MyModuleWithParams_opt.get_global_var("linear1")
    MyModuleWithParams_opt.update_func(gv, new_linear1)

# 6_ml_frame_integration

## tensor expresstion: 帮助构建tir

### te.placeholder, 描述张量

    A = te.placeholder((128, 128), name="A", dtype="float32")
    type: tvm.te.tensor.Tensor
    shape: [128, 128]

### te.compute, 描述算子

    def te_matmul(A: te.Tensor, B: te.Tensor) -> te.Tensor:
        n = A.shape[0]
        m = B.shape[1]
        k = te.reduce_axis((0, A.shape[1]), name="k")
        return te.compute((n, m), lambda i, j: te.sum(A[i, k] * B[k, j], axis=k), name="matmul")
    
    def te_relu(A: te.Tensor) -> te.Tensor:
        return te.compute(A.shape, lambda *i: te.max(A(*i), 0), name="relu")
    # *i表示任意维度的索引, 适用于多维张量

### 根据te构造tir

    C = te_matmul(A, B)
    mm = te.create_prim_func([A, B, C])

### 融合算子

    C = te_matmul(A, B)
    D = te_relu(C)
    mm_relu = te.create_prim_func([A, B, D])

## blockbuild: 构建计算图

### relax.Var, 定义张量

    A = relax.Var("A", relax.TensorStructInfo((128, 128), "float32"))

### bb.emit_te, 定义算子(通过调用te.placeholder, te.compute, te.create_prim_func, call_tir实现)

### bb.emit_output, 定义输出, 区分内部节点和外部节点

### bb.emit_func_output, 定义函数输出, 绑定参数(或者使用 with bb.function("main", params=[A, B]):)

    bb = relax.BlockBuilder()
    
    with bb.function("main"):
        with bb.dataflow():
            C = bb.emit_te(te_matmul, A, B)
            D = bb.emit_te(te_relu, C)
            R = bb.emit_output(D)
        bb.emit_func_output(R, params=[A, B])
    
    MyModule = bb.get()

## 框架转换(以torch.fx为例)

    def from_fx(fx_mod, input_shapes, call_function_map, call_module_map):
        input_index = 0
        node_map = {}
        named_modules = dict(fx_mod.named_modules())
    
        bb = relax.BlockBuilder()
    
        fn_inputs = []
        fn_output = None
        with bb.function("main"):
            with bb.dataflow():
                for node in fx_mod.graph.nodes:
                    if node.op == "placeholder":
                        # create input placeholder
                        shape = input_shapes[input_index]
                        input_index += 1
                        input_var = relax.Var(
                            node.target, relax.TensorStructInfo(shape, "float32")
                        )
                        fn_inputs.append(input_var)
                        node_map[node] = input_var
                    elif node.op == "get_attr":
                        node_map[node] = map_param(fetch_attr(fx_mod, node.target))
                    elif node.op == "call_function":
                        node_map[node] = call_function_map[node.target](bb, node_map, node)
                    elif node.op == "call_module":
                        named_module = named_modules[node.target]
                        node_map[node] = call_module_map[type(named_module)](bb, node_map, node, named_module)
                    elif node.op == "output":
                        output = node_map[node.args[0]]
                        assert fn_output is None
                        fn_output = bb.emit_output(output)
            # output and finalize the function
            bb.emit_func_output(output, fn_inputs)
        return bb.get()

### 需要自定义call_module和call_function的转换规则, 并将attr转换为常数

    def map_param(param: nn.Parameter):
        ndim = len(param.data.shape)
        return relax.const(param.data.cpu().numpy(), relax.DynTensorType(ndim, "float32"))
    
    def map_matmul(bb, node_map, node: fx.Node):
        A = node_map[node.args[0]]
        B = node_map[node.args[1]]
        return bb.emit_te(te_matmul, A, B)

### 使用预定义的topi库中的算子做替代

    def map_nn_linear(bb, node_map, node, nn_mod):
        x = node_map[node.args[0]]
        w = map_param(nn_mod.weight)
        if nn_mod.bias is not None:
            b = map_param(nn_mod.bias)
        y = bb.emit_te(topi.nn.dense, x, w)
        return bb.emit_te(topi.add, y, b)
    
    def map_relu(bb, node_map, node: fx.Node, nn_mod):
        A = node_map[node.args[0]]
        return bb.emit_te(te_relu, A)
    
    MyModule = from_fx(
        fx_module,
        input_shapes = [(1, 784)],
        call_function_map = {
          torch.matmul: map_nn_linear,
          torch.relu: map_relu,
        },
        call_module_map={})

### 使用relax.op.nn中的高阶算子做替代(生成的计算图不包含低阶tir)

    def map_nn_relu_op(bb, node_map, node, nn_mod):
    A = node_map[node.args[0]]
    return bb.emit(relax.op.nn.relu(A))
    
    def map_nn_linear_op(bb, node_map, node, nn_mod):
        x = node_map[node.args[0]]
        w = map_param(nn_mod.weight)
        b = map_param(nn_mod.bias)
    
    MyModule = from_fx(...)

### 实际中可将多种转换方式混合使用

# 7_gpu_accelerate

# 绑定block, thread

    sch = tvm.tir.Schedule(VecAdd)
    block_C = sch.get_block("C")
    i, = sch.get_loops(block_C)
    i0, i1 = sch.split(i, [None, 128])
    
    sch_cuda.bind(i0, "blockIdx.x")
    sch_cuda.bind(i1, "threadIdx.x")

# 分配使用共享内存

    sch = tvm.tir.Schedule(WindowSum)
    n_threads = 128
    block_B = sch.get_block("B")
    i,  = sch.get_loops(block_B)
    i0, i1 = sch.split(i, [None, n_threads])
    sch.bind(i0, "blockIdx.x")
    sch.bind(i1, "threadIdx.x")
    
    A_shared = sch.cache_read(block_B, read_buffer_index=0, storage_scope="shared")
    sch.compute_at(A_shared, i1)

### 分配线程读取数据到共享内存

    ax  = sch.get_loops("A_shared")[-1]
    ax0, ax1 = sch.split(ax, [None, n_threads])
    sch.bind(ax1, "threadIdx.x")

# 查看生成cuda源码

    rt_mod = tvm.build(sch.mod, target = "cuda")
    print(rt_mod.imported_modules[0].get_source())

### 其他平台(如"metal)

    rt_mod = tvm.build(sch.mod, target = "metal")
    print(rt_mod.imported_modules[0].get_source())

# 8_DSA support

    @tvm.script.ir_module
    class MatmulBlockModule:
        @T.prim_func
        def main(
            A: T.Buffer((1024, 1024), "float32"),
            B: T.Buffer((1024, 1024), "float32"),
            C: T.Buffer((1024, 1024), "float32"),
        ) -> None:
            T.func_attr({"global_symbol": "main", "tir.noalias": True})
            for i0, j0, k0 in T.grid(64, 64, 64):
                with T.block("tmm-16x16"):
                    vi0, vj0, vk0 = T.axis.remap("SSR", [i0, j0, k0])
                    with T.init():
                        for i1, j1 in T.grid(16, 16):
                            with T.block("tmm_init"):
                                vi1, vj1 = T.axis.remap("SS", [i1, j1])
                                C[vi0 * 16 + vi1, vj0 * 16 + vj1] = T.float32(0)
    
                    for i1, j1, k1 in T.grid(16, 16, 16):
                        with T.block("tmm"):
                            vi1, vj1, vk1 = T.axis.remap("SSR", [i1, j1, k1])
                            C[vi0 *16 + vi1, vj0 * 16 + vj1] += \
                                A[vi0 * 16 + vi1, vk0 * 16 + vk1] * B[vj0 * 16 + vj1, vk0 * 16 + vk1]

## T.block作用： 将操作独立出来并解耦，从而使block内容可以看作被一条指令替代，且不影响block外的优化

## 从算子基本定义开始创建特殊block

    @tvm.script.ir_module
    class MatmulModule:
        @T.prim_func
        def main(
            A: T.Buffer((1024, 1024), "float32"),
            B: T.Buffer((1024, 1024), "float32"),
            C: T.Buffer((1024, 1024), "float32"),
        ) -> None:
            T.func_attr({"global_symbol": "main", "tir.noalias": True})
            for i, j, k in T.grid(1024, 1024, 1024):
                with T.block("matmul"):
                    vi, vj, vk = T.axis.remap("SSR", [i, j, k])
                    with T.init():
                        C[vi, vj] = T.float32(0)
                    C[vi, vj] += A[vi, vk] * B[vj, vk]
    
    sch = tvm.tir.Schedule(MatmulModule)
    i, j, k = sch.get_loops("matmul")
    i, ii = sch.split(i, factors=[None, 16])
    j, ji = sch.split(j, factors=[None, 16])
    k, ki = sch.split(k, factors=[None, 16])
    sch.reorder(i, j, k, ii, ji, ki)
    
    block_mm = sch.blockize(ii)

## 特殊内存

    A_reg = sch.cache_read(block_mm, 0, storage_scope="global.A_reg")
    B_reg = sch.cache_read(block_mm, 1, storage_scope="global.B_reg")
    sch.compute_at(A_reg, k)
    sch.compute_at(B_reg, k)
    
    write_back_block = sch.cache_write(block_mm, 0, storage_scope="global.accumulator")
    sch.reverse_compute_at(write_back_block, j)

### scope： global表示所有线程可访问

### compute_at(维度必须要比block_mm大, 否则会报错): 维度比block_mm大1时等效于block_mm的尺寸

### 

## 张量化

### 描述部分, 描述张量化对象的功能

    @T.prim_func
    def tmm16_description(a: T.handle, b: T.handle, c: T.handle) -> None:
        A = T.match_buffer(a, (16, 16), "float32", offset_factor=16, scope="global.A_reg")
        B = T.match_buffer(b, (16, 16), "float32", offset_factor=16, scope="global.B_reg")
        C = T.match_buffer(c, (16, 16), "float32", offset_factor=16,  scope="global.accumulator")
    
        with T.block("root"):
            T.reads(C[0:16, 0:16], A[0:16, 0:16], B[0:16, 0:16])
            T.writes(C[0:16, 0:16])
            for i, j, k in T.grid(16, 16, 16):
                with T.block(""):
                    vii, vjj, vkk = T.axis.remap("SSR", [i, j, k])
                    C[vii, vjj] = C[vii, vjj] + A[vii, vkk] * B[vjj, vkk]

### 实现部分,满足张量化对象功能时,如何替换实现

### stride: 用于读取或写入内存不连续情况,如这里sa应为1024

    @T.prim_func
    def tmm16_implementation(a: T.handle, b: T.handle, c: T.handle) -> None:
        sa = T.int32()
        sb = T.int32()
        sc = T.int32()
        A = T.match_buffer(a, (16, 16), "float32", offset_factor=16, strides=[sa, 1], scope="global.A_reg")
        B = T.match_buffer(b, (16, 16), "float32", offset_factor=16, strides=[sb, 1], scope="global.B_reg")
        C = T.match_buffer(c, (16, 16), "float32", offset_factor=16, strides=[sc, 1], scope="global.accumulator")
    
        with T.block("root"):
            T.reads(C[0:16, 0:16], A[0:16, 0:16], B[0:16, 0:16])
            T.writes(C[0:16, 0:16])
            T.evaluate(
                T.call_extern(
                    "tmm16",
                    C.access_ptr("w"),
                    A.access_ptr("r"),
                    B.access_ptr("r"),
                    sa,
                    sb,
                    sc,
                    dtype="int32",
                )
            )

### 注册张量化算子

    tvm.tir.TensorIntrin.register("tmm16", tmm16_desc, tmm16_impl)

### 调用张量化算子

    # 分离初始化
    sch.decompose_reduction(block_mm, k)
    # 调用
    sch.tensorize(block_mm, "tmm16")

### 调用外部张量化算子

    def tmm_kernel():
        cc_code = """
          extern "C" int tmm16(float *cc, float *aa, float *bb, int stride_a, int stride_b, int stride_c) {
            for (int i = 0; i < 16; ++i) {
                for (int j = 0; j < 16; ++j) {
                    for (int k = 0; k < 16; ++k) {
                        cc[i * stride_c + j] += aa[i * stride_a + k] * bb[j * stride_b + k];
                    }
                }
            }
            return 0;
          }
        """
        from tvm.contrib import clang, utils
    
        temp = utils.tempdir()
        ll_path = temp.relpath("temp.ll")
        # Create LLVM ir from c source code
        ll_code = clang.create_llvm(cc_code, output=ll_path)
        return ll_code
    
    sch.annotate(i, "pragma_import_llvm", tmm_kernel())
    sch.mod.show()

### clang.create_llvm: 调用clang进行编译

### sch.annotate(i, "pragma_import_llvm", tmm_kernel()), 编译到i以后的添加注释,使i以后的所有tmm16替换为tmm_kernel

## T.match_buffer

    align: 整块数据基地址对齐(对于GPU为128字节,保证访存合并且L1 cache为128字节)
    offset_factor: 数据间偏移量

## T.tvm_load_matrix_sync

    专属内存空间:
        element_offset:对应16*16块起始地址
        根据起始地址计算块号
        C.elem_offset // 256 + T.floordiv(T.floormod(C.elem_offset, 256), 16),
    全局内存/共享内存(按指针访问)
        buffer_ptr: 存/读哪里
        s1: 行步长,每行偏移量,用于生成每行的地址并读取,怎么存/读

## cache/buffer 对齐

    根据原始数据对齐，在最初matmal module中设置align=128(T.buffer默认64)

## T.evaluate: 调用生成后指令

