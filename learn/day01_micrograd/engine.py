import math


class Value:
    """计算图中的一个标量节点：保存数值、梯度，以及它是由哪些节点通过什么运算得到的。"""

    def __init__(self, data, _children=(), _op=""):
        self.data = data
        self.grad = 0.0  # dL/d(self)，在 backward() 之前一直是 0
        # 把梯度从本节点传给子节点（_prev）的函数。叶子节点没有子节点，所以默认什么都不做。
        # 每个运算在创建输出节点时，要给输出节点设置自己的 _backward。
        self._backward = lambda: None
        self._prev = set(_children)  # 由哪些节点计算得到
        self._op = _op  # 由什么运算得到，只用于调试和画图

    def __repr__(self):
        return f"Value(data={self.data}, grad={self.grad})"

    # ------------------------------------------------------------------
    # 基础运算：每个都要写前向计算和对应的 _backward
    # ------------------------------------------------------------------

    def __add__(self, other):
        # 1. other 可能是普通数字（比如 a + 1），先把它包装成 Value
        other = other if isinstance(other, Value) else Value(other)
        # 2. 计算前向结果，创建输出节点 out（记得传入 _children 和 _op）
        out = Value(self.data + other.data, (self, other), '+')
        # 3. 定义 _backward：out 对 self 和 other 的局部导数分别是多少？
        #    提示：想一想如果 self 和 other 是同一个节点（a + a），梯度应该怎样
        def _backward():
            self.grad += out.grad
            other.grad += out.grad
        # 4. 把 _backward 挂到 out 上，返回 out
        out._backward = _backward
        return out

    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * other.data, (self, other), '*')
        def _backward():
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad
        out._backward = _backward
        return out

    def __pow__(self, other):
        # 只需要支持指数是普通数字（int 或 float）的情况，比如 a**3、a**-1
        assert isinstance(other, (int, float))
        # 局部导数用幂函数的求导公式
        out = Value(self.data ** other, (self, ), '**')
        def _backward():
            self.grad += other * self.data ** (other - 1) * out.grad
        out._backward = _backward
        return out
        

    def tanh(self):
        t = math.tanh(self.data)
        out = Value(t, (self, ), 'tanh')
        def _backward():
            self.grad += (1 - t ** 2) * out.grad
        out._backward = _backward
        return out

    def exp(self):
        e = math.exp(self.data)
        out = Value(e, (self, ), 'exp')
        def _backward():
            self.grad += e * out.grad
        out._backward = _backward
        return out

    def relu(self):
        r = max(0.0, self.data)
        out = Value(r, (self, ), 'relu')
        def _backward():
            if self.data > 0:
                self.grad += out.grad
        out._backward = _backward
        return out

    # ------------------------------------------------------------------
    # 派生运算：用上面已实现的运算组合出来，不需要单独写 _backward
    # ------------------------------------------------------------------

    def __neg__(self):  # -self
        return self * -1

    def __sub__(self, other):  # self - other
        return self + -other

    def __truediv__(self, other):  # self / other
        return self * other ** -1

    # 下面三个处理「数字在左边」的情况，比如 2 * a、1 + a、1 / a。
    # Python 计算 2 * a 时，int 不知道怎么乘 Value，就会改为调用 a.__rmul__(2)。

    def __radd__(self, other):  # other + self
        return self + other

    def __rmul__(self, other):  # other * self
        return self * other

    def __rtruediv__(self, other):  # other / self
        return Value(other) / self

    # ------------------------------------------------------------------
    # 反向传播
    # ------------------------------------------------------------------

    def backward(self):
        # 1. 从 self 出发，对计算图做拓扑排序，保证每个节点都排在它的所有子节点之后
        #    （用 _prev 递归 + 一个 visited 集合）
        # 2. self 对自己的梯度是多少？设置好 self.grad
        # 3. 按拓扑序的逆序，依次调用每个节点的 _backward
        
        topo = []
        visited = set()

        def dfs(value: Value):
            if value in visited:
                return

            visited.add(value)
            for c in value._prev:
                dfs(c)
            topo.append(value)

        dfs(self)
        self.grad = 1.0
        for v in reversed(topo):
            v._backward()

