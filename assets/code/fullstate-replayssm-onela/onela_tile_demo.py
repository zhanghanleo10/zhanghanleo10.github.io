"""OneLA 的单请求、单头 NumPy 演示，依赖 NumPy，运行 python3 onela_tile_demo.py。

按论文式 3、4 和图 5 复现数据依赖，并验证分块、重排、剪枝和一父多子。
这里的 FP64 只用于校验数值。脚本没有测量 GPU、缓存命中率或作者实现的指令数。
原文见 https://arxiv.org/html/2609.12399v1#S3.SS4
"""
import argparse

import numpy as np


def dot_columns(a, b):
    return np.einsum("kw,kw->w", a, b)


def tiled_step(ctx, records, history, K, Q, V, alpha, beta, bv=32, group=32, tile=8):
    """历史表为 [W, t]，每步记录 (alpha[W], delta[V,W], K[K,W])。"""
    dv, width = V.shape
    assert len(records) == history.shape[1] and len(history) == width
    out, delta = np.empty_like(V), np.empty_like(V)
    state_elements = 0
    # 两个外循环对应独立线程块。内循环演示同一块连续服务多个 Beam tile。
    for start in range(0, dv, bv):
        rows = slice(start, min(start + bv, dv))
        for left in range(0, width, group):
            right = min(left + group, width)
            base = ctx[rows, :].copy()
            state_elements += base.size
            for offset in range(left, right, tile):
                cols = slice(offset, min(offset + tile, right))
                k, q = K[:, cols], Q[:, cols]
                kq = np.concatenate([k, q], axis=1)
                uv = np.einsum("vk,kw->vw", base, kq)
                uk, uq = np.split(uv, 2, axis=1)
                # 顺序遍历祖先，每列都用自己的祖先槽号。
                for j, slots in enumerate(history[cols].T):
                    aj, dj, kj = records[j]
                    a, d, key = aj[slots], dj[rows, slots], kj[:, slots]
                    uk = a * uk + d * dot_columns(key, k)
                    uq = a * uq + d * dot_columns(key, q)
                d = beta[cols] * (V[rows, cols] - alpha[cols] * uk)
                delta[rows, cols] = d
                out[rows, cols] = alpha[cols] * uq + d * dot_columns(k, q)
    # alpha 和 K 不随 Value 行变化，逻辑上只存一份。
    records.append((alpha.copy(), delta, K.copy()))
    return out, state_elements


def run(width, group, tile, bv, seed=11):
    """与独立维护每个 Beam 完整矩阵的递推对照。"""
    rng = np.random.default_rng(seed)
    dv = dk = 128
    ctx = rng.normal(size=(dv, dk))
    states = np.broadcast_to(ctx, (width, dv, dk)).copy()
    history = np.empty((width, 0), dtype=int)
    records = []
    worst = 0.
    for t in range(4):
        K, Q = rng.normal(size=(2, dk, width))
        K /= np.linalg.norm(K, axis=0)
        Q /= np.linalg.norm(Q, axis=0) * np.sqrt(dk)
        V = rng.normal(size=(dv, width))
        alpha, beta = rng.uniform(.1, 1., size=(2, width))
        y, count = tiled_step(ctx, records, history, K, Q, V, alpha, beta, bv, group, tile)
        assert count == dv * dk * ((width + group - 1) // group)
        # FullState 参考值先衰减，再查旧值、纠偏、做外积并读取输出。
        states *= alpha[:, None, None]
        delta = beta * (V - np.einsum("wvk,kw->vw", states, K))
        states += np.einsum("vw,kw->wvk", delta, K)
        expected = np.einsum("wvk,kw->vw", states, Q)
        np.testing.assert_allclose(y, expected, atol=1e-11, rtol=1e-11)
        np.testing.assert_allclose(records[-1][1], delta, atol=1e-11, rtol=1e-11)
        worst = max(worst, float(np.max(np.abs(y - expected))))
        if width == 3 and t < 2:
            # A B C → AX AY CT → AYM AXN AYP
            parents = np.array([[0, 0, 2], [1, 0, 1]][t])
        else:
            parents = rng.integers(0, width, size=width)
        history = np.column_stack((history[parents], parents))
        states = states[parents].copy()
        if width == 3 and t == 1:
            assert history.tolist() == [[0, 1], [0, 0], [0, 1]]
    print(f"W={width}, G={group}, tile={tile}, BV={bv}   最大输出差 {worst:.2e}"
          f"   单头单步 FP32 状态逻辑读取 {count * 4 / 1024:g} KiB")


def accounting():
    # 按实数代数最简运算计数，不包含分片重复、精度转换和指令补齐。
    k = v = 128
    n, steps = 4 * 512 * 16, 2
    current = 2*v*(2*k-1) + 6*v + (2*k-1)
    ancestor = 2*(2*k-1 + 3*v)
    f = n * (steps*current + steps*(steps-1)//2 * ancestor)
    dram = 161 * 2**20
    print(f"两步有效运算 {f:,} FLOP，除以图 8 的 161 MiB 得 {f/dram:.3f} FLOP/B")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg, default in [("width", 64), ("group", 32), ("tile", 8), ("bv", 32)]:
        p.add_argument("--"+arg, type=int, default=default)
    args = p.parse_args()
    if min(vars(args).values()) < 1:
        p.error("所有参数均须为正整数")
    run(3, 2, 1, 32)
    run(**vars(args))
    accounting()
