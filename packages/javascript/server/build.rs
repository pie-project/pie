fn main() {
    napi_build::setup();
    // A dylib's own name is the path it was built at unless one is stated.
    if std::env::var("CARGO_CFG_TARGET_VENDOR").as_deref() == Ok("apple") {
        println!("cargo::rustc-cdylib-link-arg=-Wl,-install_name,@rpath/pie-server.node");
    }
}
