//! An app's executable has no `share/pie` beside it: its package ships one and
//! states where (`Settings::share_dir`), and the boot's policy is read there.

use anyhow::Result;
use checkpoint::{file::write::Writer, serving::Stamp};
use server::{Server, Settings};

#[test]
fn an_embedded_server_boots_from_its_packages_share() -> Result<()> {
    let home = tempfile::tempdir()?;
    let artifact = home.path().join("model.zt");
    let package = runtime::catalog::package("vit").unwrap();
    let mut writer = Writer::create_serving(
        &artifact,
        &Default::default(),
        Stamp::of("metal", "vit-mini-bf16-kv-bf16").with_package(package.name(), &package.digest()),
    )?;
    writer.add_meta(server::weights::CONFIG_OBJECT, b"{}")?;
    writer.finish()?;

    let share = home.path().join("share/pie");
    std::fs::create_dir_all(share.join("policies"))?;
    let settings = Settings::parse(&format!(
        r#"{{"engine": false, "cache_dir": {:?}, "share_dir": {share:?}}}"#,
        home.path().join("cache")
    ))?;

    // The stated directory alone is looked in, though this checkout's holds one.
    let Err(why) = Server::embed(&artifact, &settings) else {
        panic!("a share with no policy booted");
    };
    let why = format!("{why:#}");
    let missing = share.join("policies").join("default.wasm");
    assert!(why.contains(&missing.display().to_string()), "{why}");

    let policy = builtins::policy("default").unwrap();
    std::fs::write(&missing, policy.component)?;
    let server = Server::embed(&artifact, &settings)?;
    server.open_session()?;
    server.shutdown();
    Ok(())
}
