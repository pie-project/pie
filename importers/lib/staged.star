# An importer's reads, staged: `reads(b)` is a handle whose methods read as
# `b`'s own do where weights are read, and only note each weight's tensors
# where the reads are probed (`b.reads_weights` False), as the readers of
# `./codec.star` do. A reader written against an older package's `reads`
# (its `read`, `read_expr`, `read_over`, `push`, `extend`) keeps its shape;
# a call whose tensors its arguments do not name names them (`names = ...`),
# and `w`, the weight they land, where it is no `tensor`'s. `note(w, names)`
# notes a weight's tensors where the reads are probed, and tells whether they
# are: a reader that reads nothing then returns.
def reads(b):
    probing = not b.reads_weights

    def note(w, names):
        if probing and w != None and names != None:
            b.reads_leaf(w, names)
        return probing

    def read(w, name):
        if not note(w, name):
            b.read(w, name)

    def read_expr(w, expr, names = None):
        if not note(w, names):
            b.read_expr(w, expr)

    def read_over(w, name, over):
        if not note(w, name):
            b.read_over(w, name, over)

    def push(t, w = None, names = None):
        if not note(w, names):
            b.push(t)

    def extend(ts, w = None, names = None):
        if not note(w, names):
            b.extend(ts)

    return struct(
        probing = probing,
        note = note,
        read = read,
        read_expr = read_expr,
        read_over = read_over,
        push = push,
        extend = extend,
    )

def via(read):
    """A checkpoint's `extra`, `read(reads, s)` given the staged reads."""
    return lambda b, s: read(reads(b), s)
