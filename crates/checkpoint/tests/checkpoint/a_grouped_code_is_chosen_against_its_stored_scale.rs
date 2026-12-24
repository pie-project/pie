//! A group's scale and bias round to bf16 before its codes are chosen.

use checkpoint::codec::mlx::mlx_affine_group_params_bits;
use half::bf16;

#[test]
fn a_grouped_code_is_chosen_against_its_stored_scale() {
    let group: Vec<f64> = (0..64).map(|i| f64::from(i) * 0.017_3 - 0.403_7).collect();
    for bits in [2, 4, 8] {
        let (scale, bias) = mlx_affine_group_params_bits(&group, bits);
        assert_eq!(scale, bf16::from_f32(scale).to_f32(), "{bits} bits");
        assert_eq!(bias, bf16::from_f32(bias).to_f32(), "{bits} bits");
    }
}
