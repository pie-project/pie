#pragma once

// The one place a launch's window is read. An entry takes it as a
// `FireWindow`, which nothing here gives a reader, and calls its body through
// `windowed`, saying of each pointer how its rows lie. The body is handed
// pointers already cut and the live counts: it never sees a first row.
//
//   template <class T>
//   __global__ void scale(T* y, const T* x, usize n, int width, FireWindow win) {
//       windowed<&scale_rows<T>>(win, by_rows(y, width), by_rows(x, width), n, width);
//   }
//
// The same text for CUDA and ROCm, and for a host compiler, which tests it:
// integer arithmetic alone, no intrinsic, nothing included.

namespace pie {

/// The rows and the lanes a launch is live over. A recorded launch's grid
/// covers its bucket; a body returns past these.
class Live {
    bool staged;
    unsigned int rows_;
    unsigned int lanes_;

public:
    __device__ __forceinline__ Live(bool staged, unsigned int rows, unsigned int lanes)
        : staged(staged), rows_(rows), lanes_(lanes) {}

    /// Whether item `at` lies past the live rows, `per` items a row.
    template <class I>
    __device__ __forceinline__ bool past(I at, I per = I(1)) const {
        return staged && at >= static_cast<I>(rows_) * per;
    }
    /// Whether lane `at` lies past the live lanes.
    __device__ __forceinline__ bool past_lane(unsigned int at) const {
        return staged && at >= lanes_;
    }
    /// The live rows of a launch over `stated`, `fan` of them a token.
    __device__ __forceinline__ unsigned int rows(unsigned int stated, unsigned int fan = 1u) const {
        const unsigned int live = rows_ * fan;
        return staged && live < stated ? live : stated;
    }
    /// The live rows whatever is stated, `stated` itself where none are staged
    /// (a scalar kept as it was when the launch was recorded).
    __device__ __forceinline__ unsigned int rows_or(unsigned int stated) const {
        return staged ? rows_ : stated;
    }
    /// The live lanes of a launch over `stated`.
    __device__ __forceinline__ unsigned int lanes(unsigned int stated) const {
        return staged && lanes_ < stated ? lanes_ : stated;
    }
};

/// A pointer whose items lie `each` a row, or a lane. An absent one stays
/// absent: a body may ask after any plane.
template <class T>
struct ByRows {
    T* at;
    unsigned int each;
};
template <class T>
struct ByLanes {
    T* at;
    unsigned int each;
};

template <class T>
__device__ __forceinline__ ByRows<T> by_rows(T* at, unsigned int each) {
    return {at, each};
}
template <class T>
__device__ __forceinline__ ByLanes<T> by_lanes(T* at, unsigned int each = 1u) {
    return {at, each};
}

/// The live count and the first of an axis: read as one, so aligned as one.
struct alignas(8) Span {
    unsigned int live;
    unsigned int first;
};

/// What cuts at a window's first row and lane: a pointer said to lie by rows or
/// lanes, and, handed to a struct's own `cut`, its fields.
class Cut {
    unsigned int row;
    unsigned int lane;

    __device__ __forceinline__ Cut(unsigned int row, unsigned int lane) : row(row), lane(lane) {}
    friend class FireWindow;

public:
    template <class T>
    __device__ __forceinline__ T* operator()(ByRows<T> rows) const {
        return rows.at ? rows.at + static_cast<unsigned long long>(row) * rows.each : nullptr;
    }
    template <class T>
    __device__ __forceinline__ T* operator()(ByLanes<T> lanes) const {
        return lanes.at ? lanes.at + static_cast<unsigned long long>(lane) * lanes.each : nullptr;
    }
    /// The first row as a number, for what takes no pointer to it: a tensor
    /// map's coordinate.
    __device__ __forceinline__ unsigned int first_row() const { return row; }
};

/// A struct that holds no plane of rows or lanes, or whose body steps through
/// it itself: handed on as it is.
template <class A>
struct Whole {
    A of;
};
template <class A>
__device__ __forceinline__ Whole<A> whole(const A& of) {
    return {of};
}

/// The rows' span and then the lanes', in the device's memory, written before
/// the launch or its replay; null where the host cut the launch's pointers
/// itself.
class FireWindow {
    const Span* spans;

    __device__ __forceinline__ static Cut cutter(Span rows, Span lanes) {
        return Cut(rows.first, lanes.first);
    }
    template <class T>
    __device__ __forceinline__ static T* cut(Cut at, ByRows<T> rows, int) {
        return at(rows);
    }
    template <class T>
    __device__ __forceinline__ static T* cut(Cut at, ByLanes<T> lanes, int) {
        return at(lanes);
    }
    template <class A>
    __device__ __forceinline__ static A cut(Cut, Whole<A> plain, int) {
        return plain.of;
    }
    // A struct cuts its own fields: `auto cut(const Cut& at) const`.
    template <class A>
    __device__ __forceinline__ static auto cut(Cut at, const A& planes, int)
        -> decltype(planes.cut(at)) {
        return planes.cut(at);
    }
    template <class A>
    __device__ __forceinline__ static A cut(Cut, A plain, long) {
        static_assert(!__is_class(A), "a struct says how it is cut, or that it is `whole`");
        return plain;
    }

    template <auto Body, class... A>
    friend __device__ __forceinline__ void windowed(FireWindow win, A... args);
};

static_assert(sizeof(FireWindow) == 8, "a launch passes it as the pointer it is");

/// `Body(live, args...)`, each argument said to lie by rows or lanes, and each
/// struct that cuts itself, cut at the window's first.
template <auto Body, class... A>
__device__ __forceinline__ void windowed(FireWindow win, A... args) {
    const Span* __restrict__ spans = win.spans;
    const Span rows = spans ? spans[0] : Span{0u, 0u};
    const Span lanes = spans ? spans[1] : Span{0u, 0u};
    const Cut at = FireWindow::cutter(rows, lanes);
    Body(Live(spans != nullptr, rows.live, lanes.live), FireWindow::cut(at, args, 0)...);
}

}  // namespace pie
