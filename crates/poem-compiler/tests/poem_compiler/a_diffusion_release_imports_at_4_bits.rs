//! Each diffusion release stores bf16, and imports to a deployment of 4-bit
//! codes, the older one's (from its package, or its pins) and the program's, each weight laid as the compiler
//! lays it: a projection's codes tiled, which no read states row-major.

use crate::equivalence::diffusion::{
    Tensors, flux_release, flux2_release, flux3_release, hunyuan_video_release,
    kandinsky_sr_release, krea2_release, ltx2_release, p_image_release, qwen_image_release,
    sd35_release, sd35_release_with_projection, wan_release, z_image_release,
};
use crate::equivalence::{Scratch, imported, loads, retired};
use crate::the_sdxl_family_serves_every_older_deployment::sdxl_release;

/// A 4-bit deployment, the program serving it, the deployment storing the
/// release's bf16, and the release's tensors.
type Release = (
    &'static str,
    &'static str,
    &'static str,
    fn(&str) -> Tensors,
);

const RELEASES: [Release; 13] = [
    (
        "flux1-dev-u4g64-kv-bf16",
        "flux1_dev.poem",
        "flux1-dev-bf16-kv-bf16",
        flux_release,
    ),
    (
        "flux2-klein-4b-u4g64-kv-bf16",
        "flux2_klein_4b.poem",
        "flux2-klein-4b-bf16-kv-bf16",
        flux2_release,
    ),
    (
        "flux3-klein-u4g64-kv-bf16",
        "flux3_klein.poem",
        "flux3-klein-bf16-kv-bf16",
        flux3_release,
    ),
    (
        "hunyuan-video-u4g64-kv-bf16",
        "hunyuan_video_13b.poem",
        "hunyuan-video-bf16-kv-bf16",
        hunyuan_video_release,
    ),
    (
        "krea-2-u4g64-kv-bf16",
        "krea_2.poem",
        "krea-2-bf16-kv-bf16",
        krea2_release,
    ),
    (
        "kandinsky-imagesr-2.0-u4g64-kv-bf16",
        "kandinsky_imagesr_2p0.poem",
        "kandinsky-imagesr-2.0-bf16-kv-bf16",
        kandinsky_sr_release,
    ),
    (
        "qwen-image-2.1-u4g64-kv-bf16",
        "qwen_image_2p1.poem",
        "qwen-image-2.1-bf16-kv-bf16",
        qwen_image_release,
    ),
    (
        "ltx25-u4g64-kv-bf16",
        "ltx25.poem",
        "ltx25-bf16-kv-bf16",
        ltx2_release,
    ),
    (
        "z-image-turbo-u4g64-kv-bf16",
        "z_image_turbo.poem",
        "z-image-turbo-bf16-kv-bf16",
        z_image_release,
    ),
    (
        "sdxl-base-1.0-u4g64-kv-bf16",
        "sdxl_base_1p0.poem",
        "sdxl-base-1.0-bf16-kv-bf16",
        sdxl_release,
    ),
    (
        "p-image-oss-u4g64-kv-bf16",
        "p_image_oss.poem",
        "p-image-oss-bf16-kv-bf16",
        p_image_release,
    ),
    (
        "wan21-t2v-1.3b-u4g64-kv-bf16",
        "wan21_t2v_1p3b.poem",
        "wan21-t2v-1.3b-bf16-kv-bf16",
        wan_release,
    ),
    (
        "sd3.5-medium-u4g64-kv-bf16",
        "sd35_medium.poem",
        "sd3.5-medium-bf16-kv-bf16",
        sd35_release,
    ),
];

/// The programs reading a release the older deployment's checkpoint does
/// not hold all of, and the release they read.
const READS_MORE: &[(&str, Spelled)] = &[("sd35_medium.poem", sd35_release_with_projection)];

/// A release's tensors, by the deployment whose weights spell them.
type Spelled = fn(&str) -> Tensors;

#[test]
fn a_diffusion_release_imports_at_4_bits() {
    let mut refused = Vec::new();
    for (u4, entry, bf16, release) in RELEASES {
        let dir = Scratch::new("diffusion-u4");
        let src = release(bf16).write(dir.path());
        let old = retired::older(u4).unwrap_or_else(|why| panic!("{why}"));
        if let Err(why) = old.loads(&src) {
            refused.push(format!("{u4} {why}"));
        }
        let more = READS_MORE.iter().find(|(e, _)| *e == entry);
        let dir = Scratch::new("diffusion-u4-program");
        let src = more.map_or(src, |(_, release)| release(bf16).write(dir.path()));
        let new = imported(entry, old.deploy.weights[0], &[], None);
        if let Err(why) = new
            .map_err(|e| e.to_string())
            .and_then(|d| loads(&d, &src).map(drop))
        {
            refused.push(format!("{entry} {why}"));
        }
    }
    assert!(refused.is_empty(), "{}", refused.join("\n"));
}
