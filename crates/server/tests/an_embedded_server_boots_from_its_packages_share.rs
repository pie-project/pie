//! An app's executable has no `share/pie` beside it: its package ships one and
//! states where (`Settings::share_dir`), and the boot's policy, the model's
//! package and the driver the settings name are read there.

use anyhow::Result;
use checkpoint::{file::write::Writer, serving::Stamp};
use server::{Server, Settings};

#[test]
fn an_embedded_server_boots_from_its_packages_share() -> Result<()> {
    let home = tempfile::tempdir()?;
    let artifact = home.path().join("model.zt");
    let package = runtime::catalog::package("vit").unwrap();
    let tree = runtime::catalog::shipped_tree();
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

    // The stated directory alone is looked in, though this checkout's holds
    // one; and the binary holds no model: the boot names the place.
    let Err(why) = Server::embed(&artifact, &settings) else {
        panic!("a share with no models booted");
    };
    let why = format!("{why:#}");
    let models = share.join("models");
    assert!(why.contains(&models.display().to_string()), "{why}");

    std::fs::create_dir(&models)?;
    let (_, vit) = tree
        .packages
        .iter()
        .find(|(name, _)| name == "vit")
        .unwrap();
    for (file, text) in vit.iter().chain(&tree.library) {
        let path = models.join(file.trim_start_matches("//"));
        std::fs::create_dir_all(path.parent().unwrap())?;
        std::fs::write(path, text)?;
    }
    // Nor a policy.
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

    // A driver the settings name is the share's too, refused where it is not
    // there and served once it is.
    let settings = Settings::parse(&format!(
        r#"{{"engine": false, "cache_dir": {:?}, "share_dir": {share:?},
            "driver": "chatml", "driver_args": {{"thinks": false}}}}"#,
        home.path().join("cache")
    ))?;
    let Err(why) = Server::embed(&artifact, &settings) else {
        panic!("a share with no drivers booted naming one");
    };
    let why = format!("{why:#}");
    assert!(why.contains("chatml"), "{why}");
    assert!(
        why.contains(&share.join("drivers").display().to_string()),
        "{why}"
    );

    let built = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../drivers/target/wasm32-wasip3/release/chatml.wasm"
    );
    std::fs::create_dir(share.join("drivers"))?;
    std::fs::copy(built, share.join("drivers").join("chatml.wasm"))?;
    let server = Server::embed(&artifact, &settings)?;
    server.open_session()?;
    server.shutdown();
    Ok(())
}
