fn main() {
    println!("cargo:rerun-if-changed=src/tb_rdma/macos_verbs_shim.c");
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("macos") {
        #[cfg(target_os = "macos")]
        {
            cc::Build::new()
                .file("src/tb_rdma/macos_verbs_shim.c")
                .warnings(true)
                .compile("pie_tb_rdma_macos");
        }
    }
}
