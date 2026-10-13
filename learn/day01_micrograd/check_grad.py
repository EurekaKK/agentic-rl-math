"""用 PyTorch 检查你写的 micrograd 是否正确。

用法（在仓库根目录）：
    .venv/bin/python learn/day01_micrograd/check_grad.py

要求：同目录下的 engine.py 里有一个 Value 类，支持
    Value(data)、.data、.grad、.backward()
以及下面测试用到的运算。还没实现的运算会被标记为「跳过」，不算失败。
"""

import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
try:
    from engine import Value
except ImportError as e:
    sys.exit(f"导入失败：{e}\n请在 {Path(__file__).parent / 'engine.py'} 中实现 Value 类。")


# 每个测试是 (名称, 输入值列表, 表达式)。表达式只用 Value 和 torch.Tensor 共有的写法，
# 所以同一个函数可以分别在两边各算一遍。
TESTS = [
    ("加法和乘法  a*b + c", [2.0, -3.0, 10.0], lambda a, b, c: a * b + c),
    ("同一节点用两次  a + a", [3.0], lambda a: a + a),
    ("同一节点多处使用  a*a + a*b + b", [-2.0, 4.0], lambda a, b: a * a + a * b + b),
    ("和常数运算  2*a + 1 + a*3", [1.5], lambda a: 2 * a + 1 + a * 3),
    ("减法和取负  a - b - (-a)", [5.0, 2.0], lambda a, b: a - b - (-a)),
    ("幂  a**3", [1.7], lambda a: a**3),
    ("同一节点多次求幂  a**2 + a**3", [1.7], lambda a: a**2 + a**3),
    ("除法  a / b", [3.0, -4.0], lambda a, b: a / b),
    ("常数除以变量  1 / a", [0.5], lambda a: 1 / a),
    ("tanh", [0.6], lambda a: a.tanh()),
    ("exp", [0.6], lambda a: a.exp()),
    ("relu（正）", [0.8], lambda a: a.relu()),
    ("relu（负）", [-0.8], lambda a: a.relu()),
    ("relu（零点，约定和 PyTorch 一致：梯度取 0）", [0.0], lambda a: a.relu()),
    (
        "一个神经元  tanh(x1*w1 + x2*w2 + b)",
        [2.0, 0.0, -3.0, 1.0, 6.8813735870195432],
        lambda x1, x2, w1, w2, b: (x1 * w1 + x2 * w2 + b).tanh(),
    ),
    (
        "综合表达式",
        [-3.0, 2.0],
        lambda a, b: ((a * b + b**3).relu() + (a - b).tanh() * a + (b / a).exp() * 2) ** 2 / 10,
    ),
]

TOL = 1e-6


def run(name, xs, f):
    try:
        vs = [Value(x) for x in xs]
        out = f(*vs)
        out.backward()
    except (TypeError, AttributeError, NotImplementedError) as e:
        return "skip", f"未实现：{type(e).__name__}: {e}"

    ts = [torch.tensor(x, dtype=torch.float64, requires_grad=True) for x in xs]
    tout = f(*ts)
    tout.backward()

    problems = []
    if not math.isclose(out.data, tout.item(), rel_tol=TOL, abs_tol=TOL):
        problems.append(f"前向结果：你的 {out.data:.6f}，PyTorch {tout.item():.6f}")
    for i, (v, t) in enumerate(zip(vs, ts)):
        tg = t.grad.item()
        if not math.isclose(v.grad, tg, rel_tol=TOL, abs_tol=TOL):
            problems.append(f"第 {i + 1} 个输入的梯度：你的 {v.grad:.6f}，PyTorch {tg:.6f}")
    return ("ok", "") if not problems else ("fail", "\n      ".join(problems))


def main():
    counts = {"ok": 0, "fail": 0, "skip": 0}
    marks = {"ok": "通过", "fail": "失败", "skip": "跳过"}
    for name, xs, f in TESTS:
        status, msg = run(name, xs, f)
        counts[status] += 1
        print(f"[{marks[status]}] {name}")
        if msg:
            print(f"      {msg}")
    print(f"\n通过 {counts['ok']}，失败 {counts['fail']}，跳过 {counts['skip']}（共 {len(TESTS)} 项）")
    sys.exit(1 if counts["fail"] else 0)


if __name__ == "__main__":
    main()
