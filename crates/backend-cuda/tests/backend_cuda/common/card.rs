//! What a test that launches a kernel itself lays on the card.

use backend_cuda::device::Buffer;
use backend_cuda::kernels_cuda::Tensor;
use poem::Dtype;

pub fn upload(bytes: &[u8]) -> Buffer {
    let mut buffer = Buffer::zeroed(bytes.len().max(16)).expect("a device buffer");
    buffer.write(0, bytes).expect("the bytes land");
    buffer
}

/// `buffer`'s first `bytes`.
pub fn read(buffer: &Buffer, bytes: usize) -> Vec<u8> {
    let mut out = vec![0u8; bytes];
    buffer.read(0, &mut out).expect("the buffer reads");
    out
}

pub fn read_f32(buffer: &Buffer, n: usize) -> Vec<f32> {
    super::f32s(&read(buffer, 4 * n))
}

pub fn tensor(buffer: &Buffer, rows: usize, width: usize, dtype: Dtype) -> Tensor {
    let [rows, width] = [rows, width].map(|n| u32::try_from(n).expect("a tensor's side"));
    Tensor::new(buffer.ptr(), rows, width, dtype)
}
